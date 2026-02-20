"""
Enroll a face into the recognition database.
Usage: python enroll.py --name "Person Name"
"""
import argparse
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import cv2
from src.face_detector import FaceDetector
from src.face_encoder import FaceEncoder


def main():
    parser = argparse.ArgumentParser(description="Enroll a face for recognition.")
    parser.add_argument('--name', type=str, required=True, help="Name of the person to enroll.")
    parser.add_argument('--camera', type=int, default=0, help="Camera index. Use 0 for default webcam.")
    parser.add_argument('--num_samples', type=int, default=5,
                        help="Number of encoding samples to average for better accuracy.")
    args = parser.parse_args()

    detector = FaceDetector(confidence_threshold=0.6)
    encoder = FaceEncoder()

    # Use DirectShow on Windows to avoid MSMF errors
    backend = cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print(f"\n=== Enrolling: {args.name} ===")
    print(f"Look at the camera. Press SPACE to capture ({args.num_samples} samples needed).")
    print("Press Q to cancel.\n")

    encodings_collected = []

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # print(f"Frame captured: {frame.shape}") # Uncomment for verbose debugging
        display = frame.copy()
        faces = detector.detect(frame)

        # Draw detections
        for (x1, y1, x2, y2, conf) in faces:
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Status text
        status = f"Samples: {len(encodings_collected)}/{args.num_samples} | SPACE=capture | Q=quit"
        cv2.putText(display, status, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow(f"Enroll - {args.name}", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("Enrollment cancelled.")
            break
        elif key == ord(' '):
            if len(faces) == 0:
                print("  No face detected. Try again.")
                continue
            if len(faces) > 1:
                print("  Multiple faces detected. Ensure only one face is visible.")
                continue

            x1, y1, x2, y2, conf = faces[0]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_loc = FaceEncoder.bbox_to_face_location(x1, y1, x2, y2)
            encoding = encoder.encode_face(rgb_frame, face_loc)

            if encoding is not None:
                encodings_collected.append(encoding)
                print(f"  Sample {len(encodings_collected)}/{args.num_samples} captured!")
            else:
                print("  Could not encode face. Try again.")

            if len(encodings_collected) >= args.num_samples:
                break

    cap.release()
    cv2.destroyAllWindows()

    if len(encodings_collected) > 0:
        import numpy as np
        avg_encoding = np.mean(encodings_collected, axis=0)
        path = encoder.enroll(args.name, avg_encoding)
        print(f"\n✓ Successfully enrolled '{args.name}' with {len(encodings_collected)} samples -> {path}")
    else:
        print("\nNo samples collected. Enrollment failed.")


if __name__ == '__main__':
    main()
