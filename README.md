# Real-Time Violence Detection

A two-stream deep learning system for real-time violence detection in video.
Combines **RGB appearance** (S3D) and **motion** (ResNet18 + TSM) streams with score-level fusion,
temporal smoothing, and hysteresis-based alerting.

---

## Architecture

```
Camera / Video
      │
      ├─── RGB Clip (16 frames) ──────► S3D (3D CNN) ──────────────┐
      │                                                              ▼
      └─── Motion Clip (frame diffs) ──► ResNet18 + TSM ──► ScoreFusion (0.7×RGB + 0.3×Motion)
                                                                     │
                                                         TemporalSmoother (window=8)
                                                                     │
                                                         HysteresisDecision (ON=0.5, OFF=0.3)
                                                                     │
                                                         Overlay / Alert
```

---

## Dataset

**RWF-2000** — 2000 real-world surveillance video clips (Fight / NonFight).

Download: https://www.kaggle.com/datasets/vulamnguyen/rwf2000

After downloading, place it as:
```
data/
  RWF-2000/
    train/
      Fight/
      NonFight/
    val/
      Fight/
      NonFight/
    test/
      Fight/
      NonFight/
```

---

## Setup

### 1. Clone

```bash
git clone git@github.com:ejaj/real-time-violence-detection.git
cd real-time-violence-detection
```

### 2. Create environment

**Linux / macOS**
```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Training

Train each stream independently (in order):

```bash
# 1. RGB stream — S3D pretrained on Kinetics-400
python scripts/train_rgb.py

# 2. Motion stream — ResNet18 + TSM
python scripts/train_motion.py
```

Checkpoints are saved to:
```
results/checkpoints/rgb/best_rgb.pth
results/checkpoints/motion/best_motion.pth
```

Monitor training live:
```bash
mlflow ui --port 5000
# open http://localhost:5000
```

---

## Evaluation

```bash
# Evaluate RGB stream only
python scripts/eval_rgb.py                      # val split
python scripts/eval_rgb.py --split test

# Evaluate Motion stream only
python scripts/eval_motion.py                   # val split
python scripts/eval_motion.py --split test

# Evaluate fusion (both streams combined)
python scripts/eval_fusion.py                   # val split
python scripts/eval_fusion.py --split test

# Auto-find best fusion weights via grid search
python scripts/eval_fusion.py --grid_search
```

Results saved to:
```
results/logs/rgb/
results/logs/motion/
results/logs/fusion/
```

Each folder contains: `.log`, confusion matrix `.png`, metrics `.csv`.

---

## Current Results (val split)

| Stream | Accuracy | F1-macro | ROC-AUC |
|--------|----------|----------|---------|
| RGB only (S3D, epoch 22)             | 87.75%     | 87.70%   | 0.9451  |
| Motion only (ResNet18+TSM, epoch 10) | 84.00%     | 84.00%   | 0.9155  |
| **Fusion (RGB=0.7, Motion=0.3)**     | **87.75%** | **87.71%** | **0.9519** |

---

## Real-Time Inference

Run on a video file or live webcam:

```bash
# Webcam (camera index 0)
python realtime/realtime_infer.py --source 0

# Video file
python realtime/realtime_infer.py --source data/RWF-2000/test/Fight/video.avi

# Save annotated output
python realtime/realtime_infer.py \
  --source data/RWF-2000/test/Fight/video.avi \
  --save results/output.mp4

# Use best fusion weights from grid search
python realtime/realtime_infer.py \
  --source 0 \
  --rgb_weight 0.7 --motion_weight 0.3

# Headless (no display window, save only)
python realtime/realtime_infer.py \
  --source video.mp4 \
  --save results/output.mp4 \
  --no_show
```

**Controls while running:**
| Key | Action |
|-----|--------|
| `q` | Quit |
| `r` | Reset smoother and hysteresis alarm |

**All CLI options:**
```
--source          Camera index or video path (default: 0)
--rgb_ckpt        Path to RGB checkpoint (default: results/checkpoints/rgb/best_rgb.pth)
--motion_ckpt     Path to Motion checkpoint (default: results/checkpoints/motion/best_motion.pth)
--rgb_weight      RGB stream weight (default: 0.7)
--motion_weight   Motion stream weight (default: 0.3)
--smooth_window   Temporal smoother window size (default: 8)
--high_thresh     Hysteresis alarm ON threshold (default: 0.5)
--low_thresh      Hysteresis alarm OFF threshold (default: 0.3)
--stride          Run inference every N frames (default: 8)
--save            Save output video path
--no_show         Disable display window
```

---

## ONNX Export

Export both stream models to ONNX for edge deployment:

```bash
python scripts/export_onnx.py \
  --rgb_ckpt    results/checkpoints/rgb/best_rgb.pth \
  --motion_ckpt results/checkpoints/motion/best_motion.pth \
  --out_dir     results/onnx/

# Verify exported models with onnxruntime
python scripts/export_onnx.py \
  --rgb_ckpt    results/checkpoints/rgb/best_rgb.pth \
  --motion_ckpt results/checkpoints/motion/best_motion.pth \
  --out_dir     results/onnx/ \
  --verify
```

Exported files:
```
results/onnx/
  rgb_s3d.onnx          # Input: [1, 3, 16, 224, 224]
  motion_resnet.onnx    # Input: [16, 1, 224, 224]
```

---

## Web App (Streamlit)

```bash
streamlit run app.py
# open http://localhost:8501
```

**Demo tab:**
- Upload any `.mp4 / .avi / .mkv` video
- Adjust fusion weights, thresholds, stride from sidebar
- View annotated output video with score overlay
- Download annotated video
- Interactive score timeline chart

**Metrics tab:**
- Side-by-side confusion matrices (RGB / Motion / Fusion)
- Per-class metrics tables
- Training loss and accuracy curves

---

## Project Structure

```
real-time-violence-detection/
├── app.py                          # Streamlit web app
├── requirements.txt                # Python dependencies
├── configs/
│   ├── train_rgb.yaml              # RGB training config
│   └── train_motion.yaml           # Motion training config
├── data/
│   └── RWF-2000/                   # Dataset (not included)
├── realtime/
│   └── realtime_infer.py           # Live inference pipeline
├── results/
│   ├── checkpoints/
│   │   ├── rgb/                    # best_rgb.pth, last_rgb.pth
│   │   └── motion/                 # best_motion.pth, last_motion.pth
│   ├── figures/                    # generated plots and diagrams
│   ├── logs/
│   │   ├── rgb/                    # eval logs, confusion matrix, CSV
│   │   ├── motion/
│   │   └── fusion/
│   └── onnx/                       # exported ONNX models
├── scripts/
│   ├── train_rgb.py                # Train S3D RGB stream
│   ├── train_motion.py             # Train ResNet18+TSM motion stream
│   ├── eval_rgb.py                 # Evaluate RGB stream
│   ├── eval_motion.py              # Evaluate motion stream
│   ├── eval_fusion.py              # Evaluate two-stream fusion
│   └── export_onnx.py              # Export to ONNX
└── src/
    ├── dataset.py                  # RWFVideoDataset
    ├── fusion.py                   # ScoreFusion, TemporalSmoother, HysteresisDecision
    ├── transforms.py               # Video transforms
    └── utils.py                    # Helpers: seed, get_videos, uniform_sample_indices
```

---

## License

Research and educational use only.
Please comply with the RWF-2000 dataset license before any commercial use.
