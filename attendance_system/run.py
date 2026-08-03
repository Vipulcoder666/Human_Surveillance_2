"""
run.py — Attendance System Entry Point
=======================================
Usage:
    cd attendance_system
    python run.py
"""
import sys
import os

# Ensure imports resolve from this folders
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Optimize OpenCV FFMPEG for lag-free, smooth RTSP camera streaming
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;2000000|timeout;2000000"

import cv2
import time
import threading
from face_detect   import FaceDetector
from face_recognize import FaceRecognizer
from attendance    import log_attendance
DISPLAY_W, DISPLAY_H = 640, 360
DETECT_W,  DETECT_H  = 320, 180
RECOG_INTERVAL        = 0.2   # seconds between recognition passes (nearly instant)
AUTO_CLOSE            = False # Set to True to auto-close camera window after logging attendance
# ── Threaded camera reader — always keeps LATEST frame ──────────
class CameraReader:
    def __init__(self, src):
        self.cap     = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame   = None
        self.lock    = threading.Lock()
        self.running = True
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while self.running:
            try:
                ret, frame = self.cap.read()
                if ret:
                    # Downsize immediately to 640x360 to save CPU and bandwidth
                    small_frame = cv2.resize(frame, (640, 360))
                    with self.lock:
                        self.frame = small_frame
                else:
                    time.sleep(0.01)
            except Exception:
                break

    def read(self):
        with self.lock:
            return (True, self.frame.copy()) if self.frame is not None else (False, None)

    def release(self):
        self.running = False
        self.cap.release()


def main():
    print("Initializing Attendance System...")
    detector   = FaceDetector()
    recognizer = FaceRecognizer()

    src = input("\nEnter Camera Source (ENTER=webcam, or IP URL): ").strip().strip('\'"')
    camera_source = int(src) if src.isdigit() else (src if src else 0)

    print(f"Opening camera: {camera_source}...")
    cam = CameraReader(camera_source)
    time.sleep(1.0)

    ret, test_frame = cam.read()
    if not ret:
        print("Error: Could not open camera.")
        cam.release()
        return

    print("\n" + "="*40)
    print("  Attendance System Started!")
    print("  'q' = Quit   |   'r' = Reload DB")
    print("="*40 + "\n")

    lock          = threading.Lock()
    latest_proc   = [None]
    worker_busy   = [False]
    det_boxes     = []
    recog_results = {}
    status_msgs   = []
    last_logged   = {}
    should_quit   = [False]
    last_recog_t  = [0.0]

    # ── Worker thread: detection + recognition ────────────────────
    def worker():
        while True:
            with lock:
                if latest_proc[0] is None:
                    worker_busy[0] = False
                    time.sleep(0.01)
                    continue
                frame    = latest_proc[0].copy()
                latest_proc[0] = None
                do_recog = (time.time() - last_recog_t[0]) >= RECOG_INTERVAL

            worker_busy[0] = True

            # Detect on small frame (fast)
            small  = cv2.resize(frame, (DETECT_W, DETECT_H))
            sboxes = detector.detect_faces(small)
            sx     = frame.shape[1] / DETECT_W
            sy     = frame.shape[0] / DETECT_H
            boxes  = [(int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy))
                      for x1, y1, x2, y2 in sboxes]

            # Recognize (at most every RECOG_INTERVAL seconds)
            new_recog = {}
            if do_recog and boxes:
                for box in boxes:
                    emp_id, name, score = recognizer.recognize_face(frame, box)
                    new_recog[box] = (emp_id, name, score)

                    if emp_id is not None:
                        now = time.time()
                        if now - last_logged.get(emp_id, 0) > 10:
                            logged = log_attendance(emp_id, camera_location="IP Webcam")
                            if logged:
                                last_logged[emp_id] = now
                                msg = f"Logged: {name} (ID: {emp_id})"
                                print("\n" + "="*40)
                                print(f"  ✅ ATTENDANCE MARKED")
                                print(f"  👤 Name  : {name}")
                                print(f"  🆔 ID    : {emp_id}")
                                print(f"  🕐 Time  : {time.strftime('%H:%M:%S')}")
                                print("="*40 + "\n")
                                with lock:
                                    status_msgs.append({
                                        "text": msg, "color": (0, 220, 0),
                                        "expiry": time.time() + 3.0
                                    })
                                    should_quit[0] = True

                last_recog_t[0] = time.time()

            with lock:
                det_boxes[:] = boxes
                if do_recog:
                    recog_results.clear()
                    recog_results.update(new_recog)

            worker_busy[0] = False

    threading.Thread(target=worker, daemon=True).start()

    frame_idx = 0
    close_at  = None

    while True:
        ret, frame = cam.read()
        if not ret or frame is None:
            time.sleep(0.005)
            continue

        frame_idx    += 1
        current_time  = time.time()

        if frame_idx % 6 == 0 and not worker_busy[0]:
            with lock:
                latest_proc[0] = frame.copy()

        # ── Render display ────────────────────────────────────────
        display = frame
        sx_d    = 1.0
        sy_d    = 1.0

        with lock:
            boxes_snap = list(det_boxes)
            recog_snap = dict(recog_results)
            msgs_snap  = [m for m in status_msgs if m["expiry"] > current_time]
            status_msgs[:] = msgs_snap

        for box in boxes_snap:
            x1, y1, x2, y2 = box
            dx1, dy1 = int(x1*sx_d), int(y1*sy_d)
            dx2, dy2 = int(x2*sx_d), int(y2*sy_d)
            info = recog_snap.get(box)
            if info and info[1] != "Unknown":
                color, label = (0, 220, 0), f"{info[1]}  {info[2]:.2f}"
            elif info:
                color, label = (0, 0, 220), f"Unknown ({info[2]:.2f})"
            else:
                color, label = (200, 200, 0), "Detecting..."

            cv2.rectangle(display, (dx1, dy1), (dx2, dy2), color, 2)
            cv2.rectangle(display, (dx1, dy1-22), (dx2, dy1), color, -1)
            cv2.putText(display, label, (dx1+4, dy1-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        for i, md in enumerate(msgs_snap):
            y = 28 + i * 24
            cv2.putText(display, md["text"], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 3)
            cv2.putText(display, md["text"], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, md["color"], 2)

        # Auto-close check (keeps display updating smoothly)
        if AUTO_CLOSE:
            with lock:
                quit_now = should_quit[0]
            if quit_now and close_at is None:
                close_at = current_time + 2.0

            if close_at is not None:
                remaining = max(0.0, close_at - current_time)
                cv2.putText(display, f"Attendance marked! Closing in {remaining:.1f}s...", 
                            (10, DISPLAY_H - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                if current_time >= close_at:
                    break

        cv2.putText(display, "Attendance System  |  'r'=Reload  'q'=Quit",
                    (10, DISPLAY_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)
        cv2.imshow("Live Attendance System", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            recognizer.load_known_faces()
            with lock:
                status_msgs.append({"text": "DB Reloaded!", "color": (255, 200, 0),
                                    "expiry": current_time + 2.0})

    cam.release()
    cv2.destroyAllWindows()
    print("Camera closed. Goodbye!")


if __name__ == '__main__':
    main()
