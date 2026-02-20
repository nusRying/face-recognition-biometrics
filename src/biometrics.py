"""
Biometrics Module: Eye Blink Detection, Liveness Check, and Head Pose Estimation.
Uses MediaPipe FaceMesh for landmark extraction.
"""
import time

import cv2
import numpy as np
import mediapipe as mp


class BiometricsAnalyzer:
    """Biometric analysis using MediaPipe FaceMesh."""

    # MediaPipe FaceMesh landmark indices for eyes
    # Left eye
    LEFT_EYE = [362, 385, 387, 263, 373, 380]
    # Right eye
    RIGHT_EYE = [33, 160, 158, 133, 153, 144]

    # 3D model points for head pose estimation (nose, chin, eyes, mouth corners)
    MODEL_POINTS = np.array([
        (0.0, 0.0, 0.0),           # Nose tip (1)
        (0.0, -330.0, -65.0),      # Chin (152)
        (-225.0, 170.0, -135.0),   # Left eye left corner (263)
        (225.0, 170.0, -135.0),    # Right eye right corner (33)
        (-150.0, -150.0, -125.0),  # Left mouth corner (287)
        (150.0, -150.0, -125.0),   # Right mouth corner (57)
    ], dtype=np.float64)

    # FaceMesh landmark indices for the 3D model points
    POSE_LANDMARKS = [1, 152, 263, 33, 287, 57]

    def __init__(self, blink_threshold: float = 0.22, liveness_blinks: int = 3,
                 liveness_timeout: float = 10.0):
        """
        Args:
            blink_threshold: EAR threshold below which an eye is considered closed.
            liveness_blinks: Number of blinks required for liveness confirmation.
            liveness_timeout: Time window (seconds) for the liveness blink challenge.
        """
        self.blink_threshold = blink_threshold
        self.liveness_blinks = liveness_blinks
        self.liveness_timeout = liveness_timeout

        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Blink state
        self.blink_count = 0
        self._eye_was_closed = False

        # Liveness state
        self._liveness_start_time = None
        self._liveness_blinks_counted = 0
        self.liveness_confirmed = False
        self.liveness_active = False

    def _eye_aspect_ratio(self, landmarks, eye_indices, h, w):
        """Compute Eye Aspect Ratio (EAR) for a set of landmarks."""
        pts = []
        for idx in eye_indices:
            lm = landmarks[idx]
            pts.append((lm.x * w, lm.y * h))
        pts = np.array(pts, dtype=np.float64)

        # Vertical distances
        v1 = np.linalg.norm(pts[1] - pts[5])
        v2 = np.linalg.norm(pts[2] - pts[4])
        # Horizontal distance
        h_dist = np.linalg.norm(pts[0] - pts[3])

        if h_dist == 0:
            return 0.3  # Default open
        ear = (v1 + v2) / (2.0 * h_dist)
        return ear

    def _estimate_head_pose(self, landmarks, h, w):
        """Estimate head pose (yaw, pitch, roll) from FaceMesh landmarks."""
        image_points = np.array([
            (landmarks[idx].x * w, landmarks[idx].y * h)
            for idx in self.POSE_LANDMARKS
        ], dtype=np.float64)

        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            return None, None, None

        rmat, _ = cv2.Rodrigues(rotation_vector)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        pitch, yaw, roll = angles[0], angles[1], angles[2]
        return pitch, yaw, roll

    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Process a single frame for biometric features.
        
        Returns:
            dict with keys: ear_left, ear_right, blink_count, liveness, 
                           pitch, yaw, roll, landmarks_found
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        h, w = frame.shape[:2]

        output = {
            'ear_left': 0.0,
            'ear_right': 0.0,
            'blink_count': self.blink_count,
            'liveness': self.liveness_confirmed,
            'liveness_active': self.liveness_active,
            'pitch': 0.0,
            'yaw': 0.0,
            'roll': 0.0,
            'landmarks_found': False,
        }

        if not results.multi_face_landmarks:
            return output

        landmarks = results.multi_face_landmarks[0].landmark
        output['landmarks_found'] = True

        # Eye Aspect Ratios
        ear_left = self._eye_aspect_ratio(landmarks, self.LEFT_EYE, h, w)
        ear_right = self._eye_aspect_ratio(landmarks, self.RIGHT_EYE, h, w)
        output['ear_left'] = ear_left
        output['ear_right'] = ear_right

        avg_ear = (ear_left + ear_right) / 2.0

        # Blink detection
        if avg_ear < self.blink_threshold:
            if not self._eye_was_closed:
                self._eye_was_closed = True
        else:
            if self._eye_was_closed:
                self.blink_count += 1
                self._eye_was_closed = False
                # Count for liveness challenge
                if self.liveness_active:
                    self._liveness_blinks_counted += 1

        output['blink_count'] = self.blink_count

        # Liveness check
        if self.liveness_active and not self.liveness_confirmed:
            elapsed = time.time() - self._liveness_start_time
            if self._liveness_blinks_counted >= self.liveness_blinks:
                self.liveness_confirmed = True
                self.liveness_active = False
            elif elapsed > self.liveness_timeout:
                # Timeout — reset
                self.liveness_active = False
                self._liveness_blinks_counted = 0
        output['liveness'] = self.liveness_confirmed

        # Head pose
        pitch, yaw, roll = self._estimate_head_pose(landmarks, h, w)
        if pitch is not None:
            output['pitch'] = pitch
            output['yaw'] = yaw
            output['roll'] = roll

        return output

    def start_liveness_challenge(self):
        """Start a liveness blink challenge."""
        self._liveness_start_time = time.time()
        self._liveness_blinks_counted = 0
        self.liveness_confirmed = False
        self.liveness_active = True
        print(f"Liveness challenge started: blink {self.liveness_blinks} times within {self.liveness_timeout}s")

    def reset_blinks(self):
        """Reset blink counter."""
        self.blink_count = 0

    def draw_overlay(self, frame: np.ndarray, bio_data: dict) -> np.ndarray:
        """Draw biometric info overlay on frame."""
        h, w = frame.shape[:2]
        y_offset = 30

        # Panel background
        cv2.rectangle(frame, (w - 280, 0), (w, 160), (0, 0, 0), -1)
        cv2.rectangle(frame, (w - 280, 0), (w, 160), (0, 200, 255), 1)

        color = (0, 255, 0) if bio_data.get('landmarks_found') else (0, 0, 255)
        texts = [
            f"EAR L: {bio_data['ear_left']:.2f}  R: {bio_data['ear_right']:.2f}",
            f"Blinks: {bio_data['blink_count']}",
            f"Pitch: {bio_data['pitch']:.1f}  Yaw: {bio_data['yaw']:.1f}",
            f"Roll: {bio_data['roll']:.1f}",
        ]

        for text in texts:
            cv2.putText(frame, text, (w - 270, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_offset += 25

        # Liveness status
        if bio_data.get('liveness'):
            cv2.putText(frame, "LIVE", (w - 270, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        elif bio_data.get('liveness_active'):
            cv2.putText(frame, f"Blink challenge: {self._liveness_blinks_counted}/{self.liveness_blinks}",
                        (w - 270, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        return frame
