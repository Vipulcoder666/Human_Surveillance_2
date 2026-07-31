import os, json
# Force FFMPEG to use TCP transport and set connection timeouts globally on startup
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000|timeout;5000000"

import cv2
import time
import threading
import numpy as np
import onnxruntime as ort

# ============================================================
# CONFIGURATION  ← Edit only here
# ============================================================
# MODEL_PATH       = "best.onnx"  
MODEL_PATH = "yolo11s.onnx"    # Custom trained YOLO11n model
# ↓ Camera URL loaded from camera_config.json — just edit that file and restart!
_cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_config.json")
with open(_cfg_path) as _f:
    CAMERA_URL = json.load(_f)["camera_url"]
print(f"[Config] Using camera: {CAMERA_URL}")
CONF_THRESH_PERSON = 0.40
PER_MAX_GONE     = 9
MAX_DIST         = 300
INPUT_SIZE       = 640
HEADLESS         = True    # Set to True to run on Raspberry Pi without a monitor

# ============================================================
# Centroid Tracker
# ============================================================
class CentroidTracker:
    def __init__(self, max_gone=60, max_dist=300):
        self.nxt = 1
        self.pos  = {}   # id → (cx,cy)
        self.box  = {}   # id → (x1,y1,x2,y2)
        self.gone = {}   # id → frames absent
        self.mg   = max_gone
        self.md   = max_dist

    def _add(self, b):
        cx = (b[0]+b[2])//2; cy = (b[1]+b[3])//2
        i  = self.nxt; self.nxt += 1
        self.pos[i]  = (cx, cy)
        self.box[i]  = tuple(b)
        self.gone[i] = 0

    def _rm(self, i):
        self.pos.pop(i, None)
        self.box.pop(i, None)
        self.gone.pop(i, None)

    def _iou(self, a, b):
        ix = max(0, min(a[2],b[2]) - max(a[0],b[0]))
        iy = max(0, min(a[3],b[3]) - max(a[1],b[1]))
        u  = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - ix*iy
        return ix*iy / max(u, 1e-6)

    def update(self, bboxes):
        for i in list(self.pos):
            self.gone[i] += 1
            if self.gone[i] > self.mg:
                self._rm(i)
        if not bboxes:
            return
        dets = [((b[0]+b[2])//2, (b[1]+b[3])//2) for b in bboxes]
        ids  = list(self.pos.keys())
        if not ids:
            for b in bboxes: self._add(b)
            return
        D = np.array([[np.linalg.norm(np.subtract(self.pos[i], d)) for d in dets] for i in ids])
        ur, uc = set(), set()
        for r in D.min(1).argsort():
            c = int(D[r].argmin())
            if r in ur or c in uc or D[r,c] > self.md: continue
            i = ids[r]
            self.pos[i]  = dets[c]
            self.box[i]  = tuple(bboxes[c])
            self.gone[i] = 0
            ur.add(r); uc.add(c)
        for c, b in enumerate(bboxes):
            if c not in uc:
                if not any(self._iou(self.box[i], b) > 0.45
                           for i in self.pos if self.gone[i] == 0):
                    self._add(b)

    def visible(self):
        return {i: self.box[i] for i in self.pos if self.gone[i] == 0}


# ============================================================
# ONNX helpers & Human Detection
# ============================================================
def _lb(img, sz=640):
    h, w = img.shape[:2]; s = min(sz/h, sz/w)
    nh, nw = int(h*s), int(w*s)
    c = np.full((sz, sz, 3), 114, np.uint8)
    pl, pt = (sz-nw)//2, (sz-nh)//2
    c[pt:pt+nh, pl:pl+nw] = cv2.resize(img, (nw, nh))
    return c, s, pl, pt

def detect_people(sess, input_name, frame):
    oh, ow = frame.shape[:2]
    canvas, sc, pl, pt = _lb(frame)
    blob = canvas[:, :, ::-1].astype(np.float32) / 255.
    blob = blob.transpose(2, 0, 1)[np.newaxis]
    raw  = sess.run(None, {input_name: blob})[0][0]   # shape (84, 8400)

    person_scores = raw[4] # class 0 (person)
    mask   = person_scores >= CONF_THRESH_PERSON
    if not mask.any(): return []
    
    # Argmax check to filter out boxes where another class has higher confidence
    # (e.g. backpack, handbag, chair, laptop)
    valid_indices = []
    for idx in np.where(mask)[0]:
        class_scores = raw[4:84, idx]
        if np.argmax(class_scores) == 0:  # 0 is the index for Person in class_scores
            valid_indices.append(idx)
            
    if not valid_indices: return []
    
    cx = raw[0][valid_indices]
    cy = raw[1][valid_indices]
    bw = raw[2][valid_indices]
    bh = raw[3][valid_indices]
    conf_vals = person_scores[valid_indices].tolist()
    
    pre = []
    pre_scores = []
    for (a, b, c_, d), s in zip(zip(
        np.clip(((cx-bw/2)-pl)/sc, 0, ow).astype(int),
        np.clip(((cy-bh/2)-pt)/sc, 0, oh).astype(int),
        np.clip(((cx+bw/2)-pl)/sc, 0, ow).astype(int),
        np.clip(((cy+bh/2)-pt)/sc, 0, oh).astype(int)), conf_vals):
        if (d-b) > 0 and (c_-a)/(d-b) < 0.25: continue
        
        # Wall Hook Exclusion Zone (only applies to camera 192.168.1.216 view)
        if "192.168.1.216" in CAMERA_URL:
            box_cx = (a + c_) / 2
            box_cy = (b + d) / 2
            if 535 <= box_cx <= 585 and 90 <= box_cy <= 180:
                continue
            
        pre.append([a, b, c_, d])
        pre_scores.append(float(s))
    if not pre: return []
    xywh = [[b[0], b[1], b[2]-b[0], b[3]-b[1]] for b in pre]
    idxs = cv2.dnn.NMSBoxes(xywh, pre_scores, CONF_THRESH_PERSON, 0.20)
    if len(idxs) == 0: return []
    idxs = idxs.flatten() if hasattr(idxs, 'flatten') else [i[0] for i in idxs]
    return [pre[i] for i in idxs]

# ============================================================
# Shared state — written by threads, read by display
# ============================================================
# Separate locks so camera never waits for AI and vice versa
_frame_lock   = threading.Lock()
_results_lock = threading.Lock()
_latest_frame  = None
_latest_boxes  = {}
_latest_count  = 0

# Performance & Thread Sync Metrics
_frame_id = 0               # Incremented whenever camera thread gets a new frame
_processed_frame_id = 0     # Last processed frame_id by AI
_camera_fps = 0.0           # Actual FPS of the camera stream
_inference_fps = 0.0        # Actual FPS of the AI inference

# ============================================================
# Thread 1 — Camera: grab at full camera speed, expose latest raw frame
# ============================================================
def camera_thread():
    global _latest_frame, _frame_id, _camera_fps

    def _open():
        if isinstance(CAMERA_URL, str) and CAMERA_URL.startswith("rtsp://"):
            print("[Camera] Connecting to RTSP stream (TCP)...")
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000|timeout;5000000"
            cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15_000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10_000)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            print(f"[Camera] Opening camera source: {CAMERA_URL}...")
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
            cap = cv2.VideoCapture(CAMERA_URL)
        return cap

    cap = _open()
    consecutive_failures = 0
    fps_timer = time.time()
    frames_counted = 0

    while True:
        ret = cap.grab()
        if not ret:
            consecutive_failures += 1
            if consecutive_failures >= 100:  # Allow 10 seconds before reconnecting
                print(f"[Camera] Stream lost after {consecutive_failures} failures — reconnecting...")
                cap.release()
                time.sleep(5)
                cap = _open()
                consecutive_failures = 0
            time.sleep(0.1)   # brief pause before retry
            continue
        

        consecutive_failures = 0
        ret, frame = cap.retrieve()
        if ret and frame is not None:
            # Downscale immediately to save CPU and memory bandwidth on Pi 5
            oh, ow = frame.shape[:2]
            if ow > 800:
                scale = 800.0 / ow
                frame = cv2.resize(frame, (800, int(oh * scale)))

            with _frame_lock:
                _latest_frame = frame
                _frame_id += 1

            # Measure camera FPS
            frames_counted += 1
            now = time.time()
            if now - fps_timer >= 2.0:
                _camera_fps = frames_counted / (now - fps_timer)
                frames_counted = 0
                fps_timer = now
        else:
            time.sleep(0.01)
            
    cap.release()


# ============================================================
# Thread 2 — AI: inference as fast as CPU allows
# ============================================================
def inference_thread():
    global _latest_boxes, _latest_count, _processed_frame_id, _inference_fps
    from collections import deque
    print("[AI] Loading ONNX model...")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2  # Limit ONNX CPU threads to 2 (leaves cores free for camera/GUI on Pi 5)
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(MODEL_PATH, opts, providers=["CPUExecutionProvider"])
    inp_name   = sess.get_inputs()[0].name
    tracker    = CentroidTracker(max_gone=PER_MAX_GONE, max_dist=MAX_DIST)

    # Sliding window: last 5 AI frames (reduces counting lag from 5s to 1s)
    count_history = deque(maxlen=5)

    # Target AI FPS to prevent CPU overheating and thermal throttling
    MAX_AI_FPS = 3.0
    MIN_INFERENCE_INTERVAL = 1.0 / MAX_AI_FPS
    last_inference_time = 0.0

    last_processed_id = -1
    fps_timer = time.time()
    frames_processed = 0

    while True:
        now = time.time()
        # Throttle AI loop if running faster than target FPS
        elapsed = now - last_inference_time
        if elapsed < MIN_INFERENCE_INTERVAL:
            time.sleep(MIN_INFERENCE_INTERVAL - elapsed)
            continue

        with _frame_lock:
            frame = _latest_frame
            curr_frame_id = _frame_id

        # Skip inference if frame is None or if we already processed this frame
        if frame is None or curr_frame_id == last_processed_id:
            time.sleep(0.01)
            continue

        last_inference_time = time.time()
        bboxes = detect_people(sess, inp_name, frame)
        tracker.update(bboxes)

        visible_people = tracker.visible()
        raw_count = len(visible_people)
        count_history.append(raw_count)

        # Mode of recent history = most stable count
        stable = max(set(count_history), key=count_history.count)

        with _results_lock:
            _latest_boxes = visible_people
            _latest_count = stable
            _processed_frame_id = curr_frame_id

        last_processed_id = curr_frame_id

        # Measure inference FPS
        frames_processed += 1
        now = time.time()
        if now - fps_timer >= 2.0:
            _inference_fps = frames_processed / (now - fps_timer)
            frames_processed = 0
            fps_timer = now


# ============================================================
# Main — Display: draw only when new frames or AI updates arrive
# ============================================================
import signal
def graceful_shutdown(sig, frame):
    print("\n[Server] Shutting down gracefully... Releasing camera to prevent lockout!")
    if '_cap' in globals() and _cap is not None:
        _cap.release()
    import sys
    sys.exit(0)
signal.signal(signal.SIGINT, graceful_shutdown)

if __name__ == "__main__":
    threading.Thread(target=camera_thread,   daemon=True).start()
    threading.Thread(target=inference_thread, daemon=True).start()

    print("Press Q to quit.")
    fps_timer = time.time()
    fps_display = 0.0

    last_rendered_frame_id = -1
    last_rendered_processed_id = -1
    last_render_time = time.time()

    while True:
        # Check if there is anything new to display
        with _frame_lock:
            curr_frame_id = _frame_id
        with _results_lock:
            curr_processed_id = _processed_frame_id

        # Throttle loop: only redraw if camera frame or AI results updated
        if curr_frame_id == last_rendered_frame_id and curr_processed_id == last_rendered_processed_id:
            time.sleep(0.01)
            continue

        # Cap display rendering at max 15 FPS to prevent thread/GIL starvation
        now = time.time()
        if now - last_render_time < 0.066:
            time.sleep(0.01)
            continue
        last_render_time = now

        # Grab latest raw frame + AI results atomically
        with _frame_lock:
            frame = _latest_frame
        with _results_lock:
            boxes = dict(_latest_boxes)
            count = _latest_count
            inf_fps = _inference_fps
            cam_fps = _camera_fps

        if frame is None:
            time.sleep(0.01)
            continue

        # Scale down display if resolution is very high (saves CPU copying & window render lag)
        oh, ow = frame.shape[:2]
        if ow > 1024:
            scale = 1024.0 / ow
            display = cv2.resize(frame, (1024, int(oh * scale)))
            # Scale boxes
            boxes_resized = {}
            for tid, (x1, y1, x2, y2) in boxes.items():
                boxes_resized[tid] = (int(x1 * scale), int(y1 * scale), int(x2 * scale), int(y2 * scale))
            boxes = boxes_resized
        else:
            display = frame.copy()

        # Draw bounding boxes
        for tid, (x1, y1, x2, y2) in boxes.items():
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"ID:{tid}"
            cv2.putText(display, label,
                        (max(x1, 0), max(y1 - 8, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

        # Display FPS metrics (Display, Camera, and Inference)
        now = time.time()
        fps_display = 0.9 * fps_display + 0.1 * (1.0 / max(now - fps_timer, 1e-6))
        fps_timer = now

        cv2.putText(display, f"Cam FPS: {cam_fps:.1f}",       (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 60, 0), 2)
        cv2.putText(display, f"AI FPS:  {inf_fps:.1f}",       (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 165, 0), 2)
        cv2.putText(display, f"UI FPS:  {fps_display:.1f}",    (20, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        cv2.putText(display, f"Persons: {count}",              (20, 175),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 200), 2)

        last_rendered_frame_id = curr_frame_id
        last_rendered_processed_id = curr_processed_id
        if not HEADLESS:
            cv2.imshow("Surveillance", display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cv2.destroyAllWindows()