import cv2
import sqlite3
import pickle
import os
# Optimize OpenCV FFMPEG for lag-free, smooth RTSP camera streaming
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;2000000|timeout;2000000"

import numpy as np
from attendance import init_db

_HERE       = os.path.dirname(os.path.abspath(__file__))
DB_FILE     = os.path.join(_HERE, "attendance.db")
YUNET_MODEL = os.path.join(_HERE, "yunet.onnx")
SFACE_MODEL = os.path.join(_HERE, "sface.onnx")

init_db()

# OpenCV 5 DNN models
_detector   = cv2.FaceDetectorYN_create(YUNET_MODEL, "", (320, 320),
                                         score_threshold=0.6, nms_threshold=0.3)
_recognizer = cv2.FaceRecognizerSF_create(SFACE_MODEL, "")


def _extract_feature(bgr_frame):
    h, w = bgr_frame.shape[:2]
    _detector.setInputSize((w, h))
    _, dets = _detector.detect(bgr_frame)
    if dets is None or len(dets) == 0:
        return None
    best    = dets[np.argmax(dets[:, -1])]
    aligned = _recognizer.alignCrop(bgr_frame, best)
    return _recognizer.feature(aligned)


def save_employee(emp_id, name, features):
    conn   = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    blob   = pickle.dumps(features)
    try:
        cursor.execute(
            "INSERT OR REPLACE INTO employees (id, name, face_embedding) VALUES (?, ?, ?)",
            (emp_id, name, blob)
        )
        conn.commit()
        print(f"✅ Registered/updated: {name} (ID: {emp_id})")
    except Exception as e:
        print(f"Error saving: {e}")
    finally:
        conn.close()


def capture_from_webcam(camera_source=0, num_images=20):
    if isinstance(camera_source, str) and camera_source.isdigit():
        camera_source = int(camera_source)

    print(f"Initializing camera: {camera_source}...")
    cap = cv2.VideoCapture(camera_source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print("Error: Could not access the camera.")
        return []

    print("\nLook directly at the camera.")
    print("Press SPACE to capture | ENTER to finish (min 5) | Q to quit\n")

    features  = []
    count     = 0
    frame_idx = 0
    last_dets = None

    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            continue

        frame_idx += 1
        preview    = cv2.resize(frame, (640, 360))

        if frame_idx % 5 == 0:
            h, w = preview.shape[:2]
            _detector.setInputSize((w, h))
            _, last_dets = _detector.detect(preview)

        if last_dets is not None:
            for det in last_dets:
                x1, y1, bw, bh = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                cv2.rectangle(preview, (x1, y1), (x1+bw, y1+bh), (0, 255, 0), 2)

        # Dynamic overlay text showing status
        if count < 5:
            status_text = f"Mandatory: {count}/5 | SPACE to capture"
        else:
            status_text = f"Optional: {count}/{num_images} | ENTER to save | SPACE to capture"

        cv2.putText(preview, status_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow("Enrollment", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            feat = _extract_feature(frame)
            if feat is None:
                print("  ⚠ No face detected — move closer.")
            else:
                features.append(feat)
                count += 1
                print(f"  ✓ Captured sample {count}/{num_images}")
        elif key == 13:  # ENTER key
            if count >= 5:
                print(f"Finishing capture with {count} samples...")
                break
            else:
                print(f"  ⚠ Capture at least 5 mandatory photos first (Current: {count}/5)")
        elif key == ord('q'):
            print("Cancelled.")
            break

    cap.release()
    cv2.destroyAllWindows()
    return features


def process_images_from_dir(folder):
    """Extracts features from images in a folder."""
    features = []
    exts     = ('.png', '.jpg', '.jpeg', '.bmp')
    paths    = [os.path.join(folder, f) for f in os.listdir(folder)
                if f.lower().endswith(exts)]
    for path in paths:
        frame = cv2.imread(path)
        if frame is None:
            continue
        feat = _extract_feature(frame)
        if feat is None:
            print(f"  ⚠ No face: {os.path.basename(path)}")
        else:
            features.append(feat)
            print(f"  ✓ {os.path.basename(path)}")
    return features


def main():
    print("=== Face Enrollment ===")
    emp_id = input("Employee ID   : ").strip()
    name   = input("Employee Name : ").strip()
    if not emp_id or not name:
        print("Error: ID and Name cannot be empty.")
        return

    choice = input("Enroll via [1] Camera  [2] Image Folder : ").strip()

    if choice == '1':
        src      = input("Camera URL (ENTER=CCTV Camera, or IP URL): ").strip().strip('\'"')
        default_url = "rtsp://admin:Smarden%4012@192.168.1.43:554/video/live?channel=1&subtype=1&unicast=true&proto=Onvif"
        features = capture_from_webcam(camera_source=src if src else default_url)
    elif choice == '2':
        folder = input("Folder path: ").strip().strip('\'"')
        if not os.path.exists(folder):
            # Try to resolve relative to attendance_system folder as fallback
            fallback = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder)
            if os.path.exists(fallback):
                folder = fallback
            else:
                print("Error: Folder not found.")
                return
        features = process_images_from_dir(folder)
    else:
        print("Invalid choice.")
        return

    if len(features) < 5:
        print("Error: Need at least 5 valid captures. Try again.")
        return

    save_employee(emp_id, name, features)


if __name__ == '__main__':
    main()
