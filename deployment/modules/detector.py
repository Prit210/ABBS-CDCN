import os
import cv2
import numpy as np

class FaceDetector:
    """
    Hybrid Face Detector combining deep-learning MTCNN with Haar feature cascades.
    - Primary detector: MTCNN (accurate multi-task CNN for robust face localization,
      handling varied poses, lighting, and expressions with minimal false positives).
    - Complement & Fallback: OpenCV Haar Cascade (rapid feature-based detection that
      serves as a high-speed fallback or secondary verification for edge cases).
    """
    def __init__(self, weights_dir=None, device="cpu", prefer_mtcnn=True):
        self.device = device
        self.prefer_mtcnn = prefer_mtcnn
        self.mtcnn = None
        self.face_cascade = None

        # 1. Initialize Haar Cascade (Always available as reliable fallback)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if os.path.exists(cascade_path):
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            print(f"[Detector] Loaded OpenCV Haar Cascade Face Detector from {cascade_path}")
        else:
            print(f"[Detector] Warning: Haar cascade XML not found at {cascade_path}")

        # 2. Initialize MTCNN
        if self.prefer_mtcnn:
            try:
                from modules.mtcnn import MTCNN
                self.mtcnn = MTCNN(
                    min_face_size=20,
                    thresholds=[0.6, 0.7, 0.7],
                    factor=0.709,
                    device=self.device,
                    weights_dir=weights_dir
                )
                print("[Detector] Loaded PyTorch MTCNN Face Detector successfully.")
            except Exception as e:
                print(f"[Detector] Warning: Could not initialize MTCNN ({e}). Falling back to Haar Cascade only.")
                self.mtcnn = None

    def _detect_haar(self, img_bgr):
        """Detect faces using OpenCV Haar Cascade."""
        if self.face_cascade is None:
            return []
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        detected = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return [[int(x), int(y), int(w), int(h)] for (x, y, w, h) in detected]

    def _detect_mtcnn(self, img_bgr):
        """Detect faces using MTCNN, returning list of [x, y, w, h]."""
        if self.mtcnn is None:
            return []
        try:
            boxes, probs = self.mtcnn.detect(img_bgr)
            if boxes is None or len(boxes) == 0:
                return []

            h_img, w_img = img_bgr.shape[:2]
            mtcnn_boxes = []
            for box in boxes:
                x1, y1, x2, y2 = box[:4]
                x1 = max(0, int(round(x1)))
                y1 = max(0, int(round(y1)))
                x2 = min(w_img, int(round(x2)))
                y2 = min(h_img, int(round(y2)))

                w = max(0, x2 - x1)
                h = max(0, y2 - y1)
                if w >= 20 and h >= 20:
                    mtcnn_boxes.append([x1, y1, w, h])
            return mtcnn_boxes
        except Exception as e:
            print(f"[Detector] MTCNN inference error: {e}. Falling back to Haar.")
            return []

    @staticmethod
    def _compute_iou(boxA, boxB):
        """Compute Intersection over Union between two [x, y, w, h] boxes."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
        yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = boxA[2] * boxA[3]
        boxBArea = boxB[2] * boxB[3]

        denom = float(boxAArea + boxBArea - interArea)
        return interArea / denom if denom > 0 else 0.0

    def detect_faces(self, img_bgr):
        """
        Detects faces in BGR image using MTCNN with Haar features fallback/complement.
        Returns: list of [x, y, w, h] boxes.
        """
        if img_bgr is None or img_bgr.size == 0:
            return []

        # 1. Run MTCNN as primary detector
        mtcnn_boxes = []
        if self.mtcnn is not None:
            mtcnn_boxes = self._detect_mtcnn(img_bgr)

        # 2. Run Haar cascade if MTCNN is unavailable or detected 0 faces (fallback)
        if len(mtcnn_boxes) == 0:
            return self._detect_haar(img_bgr)

        # 3. Hybrid complement: if MTCNN found faces, check if Haar detects any
        # additional non-overlapping face (e.g. small background faces)
        haar_boxes = self._detect_haar(img_bgr)
        merged_boxes = list(mtcnn_boxes)

        for h_box in haar_boxes:
            # Check overlap with any MTCNN detection
            overlaps = any(self._compute_iou(h_box, m_box) > 0.25 for m_box in mtcnn_boxes)
            if not overlaps:
                merged_boxes.append(h_box)

        return merged_boxes
