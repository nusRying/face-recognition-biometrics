"""
Face Encoder: computes 128D face encodings and matches against known faces.
Uses the `face_recognition` library (dlib-based).
"""
import os
import pickle

import numpy as np

try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False
    print("[WARN] face_recognition not installed. Encoder will not function.")


KNOWN_FACES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'known_faces')


class FaceEncoder:
    """Encode and match faces using 128D embeddings."""

    def __init__(self, tolerance: float = 0.5):
        """
        Args:
            tolerance: Distance threshold for a match. Lower = stricter.
        """
        self.tolerance = tolerance
        self.known_encodings = []
        self.known_names = []
        self._load_known_faces()

    def _load_known_faces(self):
        """Load all enrolled face encodings from disk."""
        self.known_encodings = []
        self.known_names = []
        os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
        for fname in os.listdir(KNOWN_FACES_DIR):
            if fname.endswith('.pkl'):
                fpath = os.path.join(KNOWN_FACES_DIR, fname)
                with open(fpath, 'rb') as f:
                    data = pickle.load(f)
                self.known_encodings.append(data['encoding'])
                self.known_names.append(data['name'])
        print(f"Loaded {len(self.known_names)} enrolled face(s).")

    def encode_face(self, rgb_frame: np.ndarray, face_location: tuple) -> np.ndarray:
        """
        Compute 128D encoding for a detected face region.
        
        Args:
            rgb_frame: RGB image (not BGR!)
            face_location: (top, right, bottom, left) in face_recognition format
            
        Returns:
            128D numpy array, or None if encoding fails.
        """
        if not FACE_RECOGNITION_AVAILABLE:
            return None
        encodings = face_recognition.face_encodings(rgb_frame, [face_location])
        if encodings:
            return encodings[0]
        return None

    def match(self, encoding: np.ndarray) -> tuple:
        """
        Match an encoding against known faces.
        
        Returns:
            (name, distance) if matched, ("Unknown", distance) otherwise.
        """
        if encoding is None or len(self.known_encodings) == 0:
            return "Unknown", 1.0

        distances = face_recognition.face_distance(self.known_encodings, encoding)
        best_idx = np.argmin(distances)
        best_distance = distances[best_idx]

        if best_distance <= self.tolerance:
            return self.known_names[best_idx], best_distance
        return "Unknown", best_distance

    def enroll(self, name: str, encoding: np.ndarray) -> str:
        """
        Save a face encoding to disk.
        
        Returns:
            Path to the saved file.
        """
        os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
        # Use a unique filename
        safe_name = name.replace(' ', '_').lower()
        existing = [f for f in os.listdir(KNOWN_FACES_DIR) if f.startswith(safe_name)]
        idx = len(existing)
        fname = f"{safe_name}_{idx}.pkl"
        fpath = os.path.join(KNOWN_FACES_DIR, fname)

        with open(fpath, 'wb') as f:
            pickle.dump({'name': name, 'encoding': encoding}, f)

        # Update in-memory database
        self.known_encodings.append(encoding)
        self.known_names.append(name)
        print(f"Enrolled '{name}' -> {fpath}")
        return fpath

    @staticmethod
    def bbox_to_face_location(x1: int, y1: int, x2: int, y2: int) -> tuple:
        """Convert (x1,y1,x2,y2) bounding box to face_recognition (top,right,bottom,left) format."""
        return (y1, x2, y2, x1)
