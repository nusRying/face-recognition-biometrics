# 🎭 Face Recognition & Biometrics

A real-time face recognition system with **liveness detection**, **eye blink tracking**, and **head pose estimation** — built with Python, OpenCV DNN, `dlib`, and MediaPipe.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.5%2B-green?logo=opencv)
![dlib](https://img.shields.io/badge/dlib-face_recognition-orange)
![MediaPipe](https://img.shields.io/badge/MediaPipe-FaceMesh-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## ✨ Features

| Feature                     | Description                                              |
| --------------------------- | -------------------------------------------------------- |
| 🔍 **Face Detection**       | OpenCV DNN (ResNet-10 SSD) — fast, accurate, runs on CPU |
| 🧬 **Face Recognition**     | 128D face encoding via `face_recognition` (dlib)         |
| 👁️ **Eye Blink Detection**  | Eye Aspect Ratio (EAR) using MediaPipe FaceMesh          |
| 🔐 **Liveness Check**       | Blink challenge to verify a live person (anti-spoofing)  |
| 🧭 **Head Pose Estimation** | Yaw, Pitch, Roll from 3D face landmarks                  |

---

## 📦 Installation

> **Windows users**: `dlib` is best installed via conda for a painless experience.

```bash
# Recommended (Windows): create and activate a conda environment
conda create -n face_recog python=3.10 -y
conda activate face_recog
conda install -c conda-forge dlib face_recognition -y
pip install opencv-python mediapipe numpy
```

Alternatively, using pip (requires CMake + C++ build tools on Windows):

```bash
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### Step 1 — Enroll your face

```bash
python enroll.py --name "Your Name"
```

- Look at the camera and press **`SPACE`** to capture face samples (5 by default)
- Press **`Q`** to cancel
- Your face encoding is saved to `data/known_faces/`

### Step 2 — Run real-time recognition

```bash
python recognize.py
```

**Controls:**

| Key | Action                                          |
| --- | ----------------------------------------------- |
| `L` | Start liveness challenge (blink 3 times in 10s) |
| `R` | Reset blink counter                             |
| `Q` | Quit                                            |

---

## 📁 Project Structure

```
Face_Recognition_Biometrics/
├── src/
│   ├── face_detector.py    # OpenCV DNN face detection (ResNet-10 SSD)
│   ├── face_encoder.py     # 128D face encoding & matching
│   └── biometrics.py       # Blink EAR, liveness check, head pose
├── data/
│   └── known_faces/        # Enrolled face encodings (.pkl) — gitignored
├── models/                 # Auto-downloaded DNN model weights — gitignored
├── enroll.py               # Face enrollment CLI script
├── recognize.py            # Real-time recognition & biometrics
├── requirements.txt
└── README.md
```

---

## ⚙️ Options

### `enroll.py`

```
--name          Name for the enrolled face (required)
--camera        Camera index (default: 0)
--num_samples   Number of samples to capture for averaging (default: 5)
```

### `recognize.py`

```
--camera        Camera index (default: 0)
--tolerance     Match distance threshold — lower = stricter (default: 0.5)
--skip_frames   Process every Nth frame for speed (default: 2)
```

---

## 🛠️ How It Works

1. **Detection** — Each frame is passed through a ResNet-10 SSD network to find face bounding boxes.
2. **Encoding** — Detected faces are encoded to a 128-dimensional vector using dlib's HOG + deep metric learning.
3. **Matching** — The encoding is compared against all enrolled faces using Euclidean distance.
4. **Biometrics** — MediaPipe FaceMesh landmarks are used to compute EAR (Eye Aspect Ratio) for blink detection, and PnP pose solving for head pose.
5. **Liveness** — The system triggers a blink challenge and verifies 3 distinct blinks before marking a face as "live".

---

## 📋 Requirements

- Python 3.8+
- OpenCV ≥ 4.5
- dlib (with face_recognition)
- MediaPipe
- NumPy

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
