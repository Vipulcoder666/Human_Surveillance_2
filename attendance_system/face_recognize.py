import cv2
import sqlite3
import pickle
import numpy as np
import os

_HERE         = os.path.dirname(os.path.abspath(__file__))
DB_FILE       = os.path.join(_HERE, "attendance.db")
YUNET_MODEL   = os.path.join(_HERE, "yunet.onnx")
SFACE_MODEL   = os.path.join(_HERE, "sface.onnx")
COSINE_THRESH = 0.42    # Increased to 0.42 to prevent false positives in crowded rooms (default 0.363)


class FaceRecognizer:
    """
    Face recognizer using OpenCV 5 FaceRecognizerSF (SFace).
    No dlib. Pure OpenCV. Works on Raspberry Pi.
    """

    def __init__(self):
        if not os.path.exists(SFACE_MODEL):
            raise FileNotFoundError(f"SFace model not found: {SFACE_MODEL}")
        if not os.path.exists(YUNET_MODEL):
            raise FileNotFoundError(f"YuNet model not found: {YUNET_MODEL}")
        self.sf          = cv2.FaceRecognizerSF_create(SFACE_MODEL, "")
        self.detector    = cv2.FaceDetectorYN_create(YUNET_MODEL, "", (112, 112),
                                                     score_threshold=0.5, nms_threshold=0.3)
        self.known_feats = []
        self.known_ids   = []
        self.known_names = []
        self.load_known_faces()

    def _get_feature(self, bgr_img, box=None):
        """Crop face region, align it using landmarks, and extract 128-d SFace feature."""
        if box is not None:
            x1, y1, x2, y2 = box
            h, w = bgr_img.shape[:2]
            pad  = 15
            crop = bgr_img[max(0, y1-pad):min(h, y2+pad),
                           max(0, x1-pad):min(w, x2+pad)]
        else:
            crop = bgr_img

        if crop.size == 0 or crop.shape[0] < 15 or crop.shape[1] < 15:
            return None

        # SFace needs aligned face. Run YuNet on the crop to find landmarks for alignment.
        ch, cw = crop.shape[:2]
        self.detector.setInputSize((cw, ch))
        _, dets = self.detector.detect(crop)
        if dets is None or len(dets) == 0:
            return None

        # Align face crop using landmarks
        best_face = dets[np.argmax(dets[:, -1])]
        aligned   = self.sf.alignCrop(crop, best_face)
        return self.sf.feature(aligned)

    def load_known_faces(self):
        """Loads stored face features from DB and builds gallery."""
        self.known_feats.clear()
        self.known_ids.clear()
        self.known_names.clear()

        conn   = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute("SELECT id, name, face_embedding FROM employees")
        rows = cursor.fetchall()
        conn.close()

        if not rows:
            print("[FaceRecognizer] No enrolled employees found.")
            return

        for emp_id, name, blob in rows:
            data = pickle.loads(blob)
            if isinstance(data, list) and len(data) > 0:
                sample = data[0]
                if isinstance(sample, np.ndarray) and sample.ndim in (1, 2):
                    feats = [f.flatten() for f in data]
                else:
                    print(f"  ⚠ {name}: old format — please re-enroll.")
                    continue
            else:
                print(f"  ⚠ {name}: unrecognised format — please re-enroll.")
                continue

            for f in feats:
                self.known_feats.append(f)
                self.known_ids.append(emp_id)
                self.known_names.append(name)

        print(f"[FaceRecognizer] Loaded {len(set(self.known_ids))} employee(s), "
              f"{len(self.known_feats)} sample(s).")

    def recognize_face(self, bgr_frame, box):
        """
        Returns (employee_id, name, score) or (None, 'Unknown', None).
        """
        if not self.known_feats:
            return None, "Unknown", None

        query = self._get_feature(bgr_frame, box)
        if query is None:
            return None, "Unknown", None

        q          = query.flatten()
        best_score = -1
        best_idx   = -1
        for i, feat in enumerate(self.known_feats):
            k     = feat.flatten()
            denom = np.linalg.norm(q) * np.linalg.norm(k)
            score = float(np.dot(q, k) / denom) if denom > 0 else 0.0
            if score > best_score:
                best_score = score
                best_idx   = i

        if best_score >= COSINE_THRESH:
            return (self.known_ids[best_idx],
                    self.known_names[best_idx],
                    best_score)
        return None, "Unknown", best_score
