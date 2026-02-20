"""
Real-time Face Recognition with Biometric Overlay.
Usage: python recognize.py
"""
import argparse
import sys
import os
import time

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import cv2
import numpy as np
from src.face_detector import FaceDetector
from src.face_encoder import FaceEncoder, FACE_RECOGNITION_AVAILABLE
from src.biometrics import BiometricsAnalyzer


def main():
    parser = argparse.ArgumentParser(description="Real-time face recognition with biometrics.")
    parser.add_argument('--camera', type=int, default=0, help="Camera index. Use 0 for default webcam.")
    parser.add_argument('--tolerance', type=float, default=0.5, help="Recognition tolerance (lower=stricter).")
    parser.add_argument('--skip_frames', type=int, default=2,
                        help="Process every Nth frame for recognition (performance).")
    args = parser.parse_args()

    detector = FaceDetector(confidence_threshold=0.5)
    encoder = FaceEncoder(tolerance=args.tolerance)
    biometrics = BiometricsAnalyzer()

    # Use DirectShow on Windows to avoid MSMF errors
    backend = cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("\n=== Real-Time Face Recognition ===")
    print(f"Enrolled faces: {len(encoder.known_names)}")
    print("Controls:")
    print("  L = Start liveness challenge")
    print("  R = Reset blink counter")
    print("  Q = Quit\n")

    frame_count = 0
    cached_names = []
    cached_faces = []
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        display = frame.copy()

        # Face detection + recognition (skip frames for performance)
        if frame_count % args.skip_frames == 0 or frame_count == 1:
            faces = detector.detect(frame)
            cached_faces = faces
            names = []

            if FACE_RECOGNITION_AVAILABLE and len(faces) > 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                for (x1, y1, x2, y2, conf) in faces:
                    face_loc = FaceEncoder.bbox_to_face_location(x1, y1, x2, y2)
                    encoding = encoder.encode_face(rgb, face_loc)
                    name, dist = encoder.match(encoding)
                    if name != "Unknown":
                        names.append(f"{name} ({dist:.2f})")
                    else:
                        names.append("Unknown")
            else:
                names = [""] * len(faces)

            cached_names = names

        # Draw detections with names
        if cached_faces:
            for i, (x1, y1, x2, y2, conf) in enumerate(cached_faces):
                name_label = cached_names[i] if i < len(cached_names) else ""
                is_known = name_label and "Unknown" not in name_label
                color = (0, 255, 0) if is_known else (0, 0, 255)

                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                label = name_label if name_label else f"{conf:.0%}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(display, (x1, y1 - th - 10), (x1 + tw + 4, y1), color, -1)
                cv2.putText(display, label, (x1 + 2, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # Biometrics processing (every frame for responsiveness)
        bio_data = biometrics.process_frame(frame)
        display = biometrics.draw_overlay(display, bio_data)

        # FPS counter
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time
        cv2.putText(display, f"FPS: {fps:.0f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Face Recognition & Biometrics", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('l'):
            biometrics.start_liveness_challenge()
        elif key == ord('r'):
            biometrics.reset_blinks()
            print("Blink counter reset.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
