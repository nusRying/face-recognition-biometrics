"""
Face Detection using OpenCV DNN (SSD with ResNet-10 backbone).
Downloads the model automatically if not present.
"""
import os
import urllib.request

import cv2
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')
PROTOTXT_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
CAFFEMODEL_URL = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

PROTOTXT_PATH = os.path.join(MODEL_DIR, "deploy.prototxt")
CAFFEMODEL_PATH = os.path.join(MODEL_DIR, "res10_300x300_ssd_iter_140000.caffemodel")


def _download_if_missing(url: str, path: str):
    """Download a file if it doesn't exist locally."""
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"Downloading {os.path.basename(path)}...")
        urllib.request.urlretrieve(url, path)
        print(f"  -> Saved to {path}")


class FaceDetector:
    """OpenCV DNN-based face detector."""

    def __init__(self, confidence_threshold: float = 0.5):
        self.confidence_threshold = confidence_threshold
        _download_if_missing(PROTOTXT_URL, PROTOTXT_PATH)
        _download_if_missing(CAFFEMODEL_URL, CAFFEMODEL_PATH)
        self.net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFEMODEL_PATH)
        # Force CPU to avoid CUDA errors on standard OpenCV pip/conda builds
        print("[INFO] Using CPU for Face Detection (CUDA not supported in standard build)")
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(self, frame: np.ndarray) -> list:
        """
        Detect faces in a frame.
        
        Returns:
            List of tuples: (x1, y1, x2, y2, confidence)
        """
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0)
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype("int")
                # Clamp to frame boundaries
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)
                faces.append((x1, y1, x2, y2, float(confidence)))
        return faces

    def draw_detections(self, frame: np.ndarray, faces: list, 
                        names: list = None, color=(0, 255, 0)) -> np.ndarray:
        """Draw bounding boxes and optional names on frame."""
        for i, (x1, y1, x2, y2, conf) in enumerate(faces):
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{conf:.0%}"
            if names and i < len(names):
                label = f"{names[i]} ({conf:.0%})"
            
            # Background for text
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        return frame
