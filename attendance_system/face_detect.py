import cv2
import os

# Model is stored alongside this file
YUNET_MODEL    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yunet.onnx")
CONF_THRESHOLD = 0.6


class FaceDetector:
    """
    Fast face detector using OpenCV 5 FaceDetectorYN (YuNet).
    CPU-friendly. Compatible with Raspberry Pi.
    """

    def __init__(self):
        if not os.path.exists(YUNET_MODEL):
            raise FileNotFoundError(f"YuNet model not found: {YUNET_MODEL}")
        self.detector = cv2.FaceDetectorYN_create(
            YUNET_MODEL, "", (320, 320),
            score_threshold=CONF_THRESHOLD,
            nms_threshold=0.3,
            top_k=10
        )

    def detect_faces(self, bgr_frame):
        """
        Returns list of bounding boxes: [(x1, y1, x2, y2), ...]
        """
        h, w = bgr_frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, detections = self.detector.detect(bgr_frame)

        boxes = []
        if detections is not None:
            for det in detections:
                x1 = max(0, int(det[0]))
                y1 = max(0, int(det[1]))
                x2 = min(w, int(det[0] + det[2]))
                y2 = min(h, int(det[1] + det[3]))
                boxes.append((x1, y1, x2, y2))
        return boxes
