import os
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000|timeout;5000000"

import cv2
import time
import threading
import numpy as np
import onnxruntime as ort
import signal
import sys
import requests
from collections import deque

# ============================================================
# CONFIGURATION FOR LOCAL TERMINAL / DISPLAY
# ============================================================
MODEL_PATH         = "yolo11s.onnx"

# Use 0 for local USB webcam, or use your RTSP IP camera URL:
# CAMERA_URL       = 0
# CAMERA_URL         = "rtsp://admin:cctv%40321@192.168.1.218:554/cam/realmonitor?channel=1&subtype=0&unicast=true&proto=Onvif"
CAMERA_URL         = "rtsp://admin:0803@192.168.0.138:554/ch01_sub.264?dev=1"

CONF_THRESH_PERSON = 0.40
PER_MAX_GONE       = 9
MAX_DIST           = 300
INPUT_SIZE         = 640

# Load .env file if available
if os.path.exists(".env"):
    try:
        with open(".env", "r") as f:
            for line in f:
                if line.strip() and not line.startswith("#") and "=" in line:
                    k, v = line.strip().split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
    except Exception:
        pass

# ============================================================
# SMARDEN API CONFIGURATION
# ============================================================
SMARDEN_API_KEY      = os.getenv("SMARDEN_API_KEY", "305e6644626443febb88e70a0a2c46f6")
SMARDEN_TOKEN_URL    = "https://api.smarden.tech/core/v1/third-party/token"
SMARDEN_API_URL      = "https://api.smarden.tech/core/v1/third-party/devices/4690/node/29934/command"
SMARDEN_BEARER_TOKEN = os.getenv("SMARDEN_BEARER_TOKEN", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ0eXBlIjoidGhpcmQtcGFydHkiLCJvcmdJZCI6IjEiLCJjbGllbnRJZCI6IjE4MjUiLCJwYXJ0bmVySWQiOjEsInBhcnRuZXJOYW1lIjoiT2ZmaWNlIEZhbWlseSIsInBlcm1pc3Npb25zIjp7ImVuZXJneSI6dHJ1ZSwiZXZlbnRzIjpmYWxzZSwiZGV2aWNlcyI6WyJyZWFkIl0sImNvbW1hbmRzIjp0cnVlLCJ3b3JrZmxvd3MiOmZhbHNlfSwiaWF0IjoxNzg5NTQ2NDI2LCJleHAiOjE3ODk2MzI4MjZ9.xeUg4kIWsGaGjb5fWSYPj6KulX4UHRjqtd4T1XAJop8")

API_COOLDOWN_SECONDS = 15.0
_last_api_call_time  = 0.0
_current_api_state   = None

def refresh_smarden_token():
    """Fetches a new JWT token using POST request with x-api-key header from SMARDEN_TOKEN_URL."""
    global SMARDEN_BEARER_TOKEN
    headers = {"x-api-key": SMARDEN_API_KEY}
    try:
        resp = requests.post(SMARDEN_TOKEN_URL, headers=headers, timeout=5)

        if resp.status_code in (200, 201):
            token = None
            try:
                data = resp.json()
                if isinstance(data, dict):
                    token = data.get("token") or data.get("jwt") or data.get("accessToken") or data.get("data", {}).get("token")
            except Exception:
                token = resp.text.strip().strip('"')

            if not token and resp.text:
                token = resp.text.strip().strip('"')

            if token:
                SMARDEN_BEARER_TOKEN = token
                print(f"\n[API Refresh] Successfully fetched new JWT token.")
                return token
        print(f"\n[API Refresh Error] Failed to refresh token. Status: {resp.status_code} | Response: {resp.text}")
    except Exception as e:
        print(f"\n[API Refresh Exception] Error refreshing token: {e}")
    return None

def trigger_smarden_api(action):
    """Sends action ('on' or 'off') to Smarden API. If 401 Unauthorized occurs, refreshes token via x-api-key and retries."""
    def _worker():
        global SMARDEN_BEARER_TOKEN
        headers = {
            "Authorization": f"Bearer {SMARDEN_BEARER_TOKEN}",
            "Content-Type": "application/json"
        }
        payload = {"action": action}
        try:
            resp = requests.post(SMARDEN_API_URL, json=payload, headers=headers, timeout=5)

            # If 401/403 Unauthorized, refresh token using x-api-key and retry call
            if resp.status_code in (401, 403):
                print(f"\n[API Trigger] Received status {resp.status_code} Unauthorized. Refreshing token via x-api-key...")
                new_token = refresh_smarden_token()
                if new_token:
                    headers["Authorization"] = f"Bearer {new_token}"
                    retry_resp = requests.post(SMARDEN_API_URL, json=payload, headers=headers, timeout=5)
                    print(f"[API Trigger Retry] Command '{action}' sent with new token | Status Code: {retry_resp.status_code}")
                    return

            print(f"\n[API Trigger] Command '{action}' sent to device 4690 / node 29934 | Status Code: {resp.status_code}")
        except Exception as e:
            print(f"\n[API Trigger Error] Failed to send command '{action}': {e}")

    threading.Thread(target=_worker, daemon=True).start()



# ============================================================
# Centroid Tracker
# ============================================================
class CentroidTracker:
    def __init__(self, max_gone=60, max_dist=300):
        self.nxt = 1
        self.pos  = {}   
        self.box  = {}   
        self.gone = {}   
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
    raw  = sess.run(None, {input_name: blob})[0][0]  

    person_scores = raw[4] 
    mask   = person_scores >= CONF_THRESH_PERSON
    if not mask.any(): return []
    
    valid_indices = []
    for idx in np.where(mask)[0]:
        class_scores = raw[4:84, idx]
        if np.argmax(class_scores) == 0:  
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
        
        if isinstance(CAMERA_URL, str) and "192.168.1.216" in CAMERA_URL:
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
# Shared state
# ============================================================
_frame_lock   = threading.Lock()
_results_lock = threading.Lock()
_latest_frame  = None
_latest_boxes  = {}
_latest_count  = 0
_running       = True

_frame_id = 0
_processed_frame_id = 0
_camera_fps = 0.0
_inference_fps = 0.0
_inference_ms  = 0.0

# ============================================================
# Thread 1 — Camera Capture
# ============================================================
def camera_thread():
    global _latest_frame, _frame_id, _camera_fps, _running

    def _open():
        if isinstance(CAMERA_URL, str) and CAMERA_URL.startswith("rtsp://"):
            print(f"[Camera] Connecting to RTSP stream: {CAMERA_URL}")
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000|timeout;5000000"
            cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15_000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10_000)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            print(f"[Camera] Opening local camera source: {CAMERA_URL}...")
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
            cap = cv2.VideoCapture(CAMERA_URL)
        return cap

    cap = _open()
    consecutive_failures = 0
    fps_timer = time.time()
    frames_counted = 0

    while _running:
        ret = cap.grab()
        if not ret:
            consecutive_failures += 1
            if consecutive_failures >= 100:
                print(f"[Camera] Connection lost. Reconnecting in 5s...")
                cap.release()
                time.sleep(5)
                if not _running: break
                cap = _open()
                consecutive_failures = 0
            time.sleep(0.1)
            continue

        consecutive_failures = 0
        ret, frame = cap.retrieve()
        if ret and frame is not None:
            oh, ow = frame.shape[:2]
            if ow > 800:
                scale = 800.0 / ow
                frame = cv2.resize(frame, (800, int(oh * scale)))

            with _frame_lock:
                _latest_frame = frame
                _frame_id += 1

            # Camera FPS metrics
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
# Thread 2 — AI Inference
# ============================================================
def inference_thread():
    global _latest_boxes, _latest_count, _processed_frame_id, _inference_fps, _inference_ms, _running, _current_api_state, _last_api_call_time
    
    print(f"[AI] Loading ONNX model from {MODEL_PATH}...")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2 
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(MODEL_PATH, opts, providers=["CPUExecutionProvider"])
    inp_name   = sess.get_inputs()[0].name
    tracker    = CentroidTracker(max_gone=PER_MAX_GONE, max_dist=MAX_DIST)

    count_history = deque(maxlen=5)
    
    MAX_AI_FPS = 3.0
    MIN_INFERENCE_INTERVAL = 1.0 / MAX_AI_FPS
    last_inference_time = 0.0

    last_processed_id = -1
    fps_timer = time.time()
    frames_processed = 0

    while _running:
        now = time.time()
        elapsed = now - last_inference_time
        if elapsed < MIN_INFERENCE_INTERVAL:
            time.sleep(MIN_INFERENCE_INTERVAL - elapsed)
            continue

        with _frame_lock:
            frame = _latest_frame
            curr_frame_id = _frame_id

        if frame is None or curr_frame_id == last_processed_id:
            time.sleep(0.01)
            continue

        last_inference_time = time.time()
        t_inf_start = time.perf_counter()
        bboxes = detect_people(sess, inp_name, frame)
        inf_ms = (time.perf_counter() - t_inf_start) * 1000.0
        tracker.update(bboxes)

        visible_people = tracker.visible()
        raw_count = len(visible_people)
        count_history.append(raw_count)

        stable = max(set(count_history), key=count_history.count)

        with _results_lock:
            _latest_boxes = visible_people
            _latest_count = stable
            _processed_frame_id = curr_frame_id
            _inference_ms = inf_ms

        # Smarden API Trigger logic (count >= 5 sends 'on', count < 5 sends 'off') with 15s cooldown
        desired_action = "on" if stable >= 5 else "off"
        if _current_api_state != desired_action:
            if (now - _last_api_call_time) >= API_COOLDOWN_SECONDS:
                _current_api_state = desired_action
                _last_api_call_time = now
                trigger_smarden_api(desired_action)

        last_processed_id = curr_frame_id

        frames_processed += 1
        now = time.time()
        if now - fps_timer >= 2.0:
            _inference_fps = frames_processed / (now - fps_timer)
            frames_processed = 0
            fps_timer = now

def graceful_shutdown(sig, frame):
    global _running
    print("\n[Surveillance] Shutting down...")
    _running = False
    cv2.destroyAllWindows()
    sys.exit(0)

signal.signal(signal.SIGINT, graceful_shutdown)

# ============================================================
# MAIN LOCAL TERMINAL + OPENCV WINDOW EXECUTION
# ============================================================
if __name__ == "__main__":
    t_cam = threading.Thread(target=camera_thread, daemon=True)
    t_ai  = threading.Thread(target=inference_thread, daemon=True)
    t_cam.start()
    t_ai.start()
    
    print("[Surveillance] Starting Local Terminal & Window Application...")
    print("[Surveillance] Press 'q' or 'Esc' on the window or Ctrl+C in terminal to exit.\n")
    
    last_rendered_id = -1
    last_print_time = 0

    while _running:
        with _frame_lock:
            frame = _latest_frame
            curr_id = _frame_id
            cam_fps = _camera_fps

        if frame is None:
            time.sleep(0.01)
            continue

        with _results_lock:
            boxes = list(_latest_boxes.values())
            count = _latest_count
            inf_fps = _inference_fps
            inf_ms = _inference_ms

        display = frame.copy()

        # Draw bounding boxes
        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw status text overlay
        cv2.putText(display, f"Persons Detected: {count}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 4)
        cv2.putText(display, f"Persons Detected: {count}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display, f"Cam FPS: {cam_fps:.1f} | AI FPS: {inf_fps:.1f} | Inf: {inf_ms:.0f}ms", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # Show desktop window directly
        cv2.imshow("Human Surveillance - Local Feed", display)

        # Real-time Terminal Print
        now = time.time()
        if now - last_print_time >= 0.5:
            print(f"\r[Surveillance] Persons Count: {count} | Cam FPS: {cam_fps:.1f} | AI FPS: {inf_fps:.1f} | Inf: {inf_ms:.0f}ms", end="", flush=True)
            last_print_time = now

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n[Surveillance] Exit requested by user.")
            _running = False
            break

    cv2.destroyAllWindows()
