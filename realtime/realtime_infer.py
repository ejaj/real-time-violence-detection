"""
realtime_infer.py
-----------------
Real-time two-stream violence detection on live camera or video file.

Pipeline (matches arch.png):
  Camera/Video → sliding 16-frame window
      ↓                    ↓
  RGB clip             Motion clip (frame diffs)
      ↓                    ↓
  S3D (RGB model)    ResNet18+TSM (Motion model)
      ↓                    ↓
      └──── ScoreFusion (0.4×RGB + 0.6×Motion) ────┘
                          ↓
              TemporalSmoother (window=8)
                          ↓
            HysteresisDecision (high=0.7, low=0.4)
                          ↓
            Overlay: score bar + ALERT + FPS

Usage:
    python realtime/realtime_infer.py                          # webcam
    python realtime/realtime_infer.py --source video.mp4       # video file
    python realtime/realtime_infer.py --source 0 --save out.mp4
    python realtime/realtime_infer.py --stride 4               # run inference every 4 frames
"""

import os
import sys
import time
import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

sys.path.append(str(Path(__file__).resolve().parent.parent))
from torchvision.models.video import s3d, S3D_Weights
from torchvision.models import resnet18
from src.fusion import ScoreFusion, TemporalSmoother, HysteresisDecision


# ─────────────────────────────────────────────
# TSM (same as train_motion.py)
# ─────────────────────────────────────────────

class TemporalShift(nn.Module):
    def __init__(self, num_segments: int = 16, fold_div: int = 8):
        super().__init__()
        self.num_segments = num_segments
        self.fold_div     = fold_div

    def forward(self, x):
        bt, c, h, w = x.shape
        fold = c // self.fold_div
        x    = x.view(-1, self.num_segments, c, h, w)
        out  = torch.zeros_like(x)
        out[:, 1:,  :fold]       = x[:, :-1, :fold]
        out[:, :-1, fold:fold*2] = x[:, 1:,  fold:fold*2]
        out[:, :,   fold*2:]     = x[:, :,   fold*2:]
        return out.view(bt, c, h, w)


class TSMBlock(nn.Module):
    def __init__(self, block, num_segments):
        super().__init__()
        self.block          = block
        self.temporal_shift = TemporalShift(num_segments=num_segments)

    def forward(self, x):
        return self.block(self.temporal_shift(x))


# ─────────────────────────────────────────────
# Model builders
# ─────────────────────────────────────────────

def build_rgb_model(cfg: dict, device: torch.device) -> nn.Module:
    model = s3d(weights=S3D_Weights.KINETICS400_V1)
    in_ch = model.classifier[1].in_channels
    model.classifier[1] = nn.Conv3d(in_ch, cfg["model"]["num_classes"], kernel_size=(1,1,1))
    return model.to(device).eval()


def build_motion_model(cfg: dict, device: torch.device) -> nn.Module:
    num_segments  = cfg["model"]["segments"]
    model         = resnet18(pretrained=False)  # weights loaded from checkpoint
    original_conv = model.conv1
    model.conv1   = nn.Conv2d(1, original_conv.out_channels,
                              original_conv.kernel_size,
                              original_conv.stride,
                              original_conv.padding, bias=False)
    model.layer1  = nn.Sequential(*[TSMBlock(b, num_segments) for b in model.layer1])
    model.layer2  = nn.Sequential(*[TSMBlock(b, num_segments) for b in model.layer2])
    model.fc      = nn.Linear(512, cfg["model"]["num_classes"])
    return model.to(device).eval()


def load_checkpoint(model: nn.Module, ckpt_path: str, device: torch.device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print(f"[OK] Loaded {ckpt_path}  (epoch={ckpt.get('epoch','?')})")


# ─────────────────────────────────────────────
# Clip builders — match dataset.py preprocessing exactly
# ─────────────────────────────────────────────

def build_rgb_clip(frames: list, size: int = 224) -> torch.Tensor:
    """
    frames: list of T RGB np.ndarray [H, W, 3]
    Returns: torch.Tensor [1, 3, T, H, W]  (ready for S3D)
    """
    clip = []
    for img in frames:
        img = cv2.resize(img, (size, size))
        t   = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  # [3, H, W]
        clip.append(t)
    clip = torch.stack(clip, dim=0)          # [T, 3, H, W]
    clip = clip.unsqueeze(0)                 # [1, T, 3, H, W]
    clip = clip.permute(0, 2, 1, 3, 4)      # [1, 3, T, H, W]  ← S3D input format
    return clip


def build_motion_clip(frames: list, size: int = 224) -> torch.Tensor:
    """
    frames: list of T RGB np.ndarray [H, W, 3]
    Returns: torch.Tensor [1, T, 1, H, W]  (ready for ResNet18+TSM)

    Mirrors dataset._build_motion_clip:
      - grayscale each frame
      - abs diff between consecutive frames
      - amplify × 5, clip to [0, 255]
      - pad last diff to reach T frames
    """
    gray_frames = []
    for img in frames:
        img  = cv2.resize(img, (size, size))
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)  # [H, W]
        gray_frames.append(gray)

    diffs = []
    for t in range(1, len(gray_frames)):
        diff = cv2.absdiff(gray_frames[t], gray_frames[t - 1])
        diff = np.clip(diff * 5, 0, 255).astype(np.uint8)
        diffs.append(diff)

    T = len(frames)
    if len(diffs) == 0:
        return torch.zeros(1, T, 1, size, size)

    while len(diffs) < T:
        diffs.append(diffs[-1])

    motion = []
    for diff in diffs[:T]:
        t = torch.from_numpy(diff).unsqueeze(0).float() / 255.0  # [1, H, W]
        motion.append(t)
    motion = torch.stack(motion, dim=0)   # [T, 1, H, W]
    motion = motion.unsqueeze(0)          # [1, T, 1, H, W]
    return motion


# ─────────────────────────────────────────────
# Inference — both streams
# ─────────────────────────────────────────────

@torch.no_grad()
def infer(rgb_model, motion_model, frames: list, device: torch.device,
          clip_size: int = 224):
    """
    Run both streams on a list of 16 RGB frames.
    Returns: rgb_probs [2], motion_probs [2]  (numpy arrays)
    """
    rgb_clip    = build_rgb_clip(frames, clip_size).to(device)
    motion_clip = build_motion_clip(frames, clip_size).to(device)

    # ── RGB (S3D) ──
    rgb_out   = rgb_model(rgb_clip)                               # [1, 2, 1, 1, 1]
    rgb_out   = rgb_out.squeeze(-1).squeeze(-1).squeeze(-1)       # [1, 2]
    rgb_probs = torch.softmax(rgb_out, dim=1).squeeze(0)          # [2]

    # ── Motion (ResNet18+TSM) ──
    B, T, C, H, W = motion_clip.shape
    mot_in  = motion_clip.view(B * T, C, H, W)                   # [T, 1, H, W]
    mot_out = motion_model(mot_in)                                # [T, 2]
    mot_out = mot_out.view(B, T, -1).mean(dim=1).squeeze(0)       # [2]
    mot_probs = torch.softmax(mot_out, dim=0)                     # [2]

    return rgb_probs.cpu().numpy(), mot_probs.cpu().numpy()


# ─────────────────────────────────────────────
# Overlay drawing
# ─────────────────────────────────────────────

def draw_overlay(frame: np.ndarray,
                 fused_score: float,
                 rgb_score: float,
                 motion_score: float,
                 alarm: bool,
                 fps: float) -> np.ndarray:
    """
    Draw violence detection overlay on BGR frame.
    Drawn elements:
      - Score bar (green → red gradient)
      - Fused / RGB / Motion scores text
      - FPS counter
      - Red border + ALERT banner when alarm active
    """
    h, w = frame.shape[:2]
    out  = frame.copy()

    # ── score bar background ──
    bar_x, bar_y   = 10, 10
    bar_w, bar_h   = 260, 22
    bar_fill       = int(bar_w * fused_score)

    cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)

    # gradient: green(0) → yellow(0.5) → red(1)
    r = int(min(fused_score * 2, 1.0) * 255)
    g = int(min((1 - fused_score) * 2, 1.0) * 255)
    bar_color = (0, g, r)  # BGR
    if bar_fill > 0:
        cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_fill, bar_y + bar_h), bar_color, -1)

    cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
    cv2.putText(out, f"Violence: {fused_score:.2f}",
                (bar_x + bar_w + 8, bar_y + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # ── per-stream scores ──
    cv2.putText(out, f"RGB: {rgb_score:.2f}",
                (bar_x, bar_y + bar_h + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"Motion: {motion_score:.2f}",
                (bar_x + 100, bar_y + bar_h + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 255, 220), 1, cv2.LINE_AA)

    # ── FPS ──
    cv2.putText(out, f"FPS: {fps:.1f}",
                (w - 100, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    # ── ALERT ──
    if alarm:
        # red border
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)

        # alert banner
        banner_h = 42
        overlay  = out.copy()
        cv2.rectangle(overlay, (0, h - banner_h), (w, h), (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.6, out, 0.4, 0, out)

        text      = "VIOLENCE DETECTED"
        font      = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.9
        thickness  = 2
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
        tx = (w - tw) // 2
        ty = h - banner_h + th + 8
        cv2.putText(out, text, (tx, ty), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return out


# ─────────────────────────────────────────────
# Main inference loop
# ─────────────────────────────────────────────

def run(args):
    # ── load configs ──
    with open(args.config_rgb,    "r") as f: cfg_rgb    = yaml.safe_load(f)
    with open(args.config_motion, "r") as f: cfg_motion = yaml.safe_load(f)

    clip_len  = cfg_rgb["data"]["clip_len"]   # 16
    clip_size = cfg_rgb["data"]["resize"][0]  # 224

    # ── device ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU:    {torch.cuda.get_device_name(0)}")

    # ── models ──
    print("Loading models...")
    rgb_model    = build_rgb_model(cfg_rgb, device)
    motion_model = build_motion_model(cfg_motion, device)
    load_checkpoint(rgb_model,    args.rgb_ckpt,    device)
    load_checkpoint(motion_model, args.motion_ckpt, device)

    # ── fusion pipeline ──
    fusion    = ScoreFusion(rgb_weight=args.rgb_weight, motion_weight=args.motion_weight)
    smoother  = TemporalSmoother(window=args.smooth_window)
    hysteresis = HysteresisDecision(high_thresh=args.high_thresh, low_thresh=args.low_thresh)

    print(f"Fusion: {fusion}")
    print(f"Smoother window: {args.smooth_window}  |  Hysteresis: high={args.high_thresh} low={args.low_thresh}")

    # ── video source ──
    if args.source.isdigit():
        source = int(args.source)
    else:
        # resolve to absolute path so it works regardless of cwd
        source = str(Path(args.source).resolve())
        if not os.path.exists(source):
            print(f"\n[ERROR] Video file not found: {source}")
            print(f"  Check the path and try again.")
            print(f"  Available videos in data/:")
            for ext in ("*.mp4", "*.avi", "*.mkv", "*.mov"):
                for p in Path(ROOT / "data").rglob(ext):
                    print(f"    {p.relative_to(ROOT)}")
            sys.exit(1)

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"Source: {args.source}  ({src_w}×{src_h} @ {src_fps:.1f}fps)")

    # ── optional video writer ──
    writer = None
    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, src_fps, (src_w, src_h))
        print(f"Saving output → {args.save}")

    # ── state ──
    frame_buffer  = deque(maxlen=clip_len)
    frame_count   = 0
    fused_score   = 0.0
    rgb_score     = 0.0
    motion_score  = 0.0
    alarm         = False

    fps_timer     = time.time()
    fps_display   = 0.0
    fps_counter   = 0

    print("Running... Press 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        fps_counter += 1

        # BGR → RGB for processing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_buffer.append(rgb_frame)

        # ── run inference every `stride` frames once buffer is full ──
        if len(frame_buffer) == clip_len and frame_count % args.stride == 0:
            rgb_probs, mot_probs = infer(
                rgb_model, motion_model,
                list(frame_buffer), device, clip_size
            )

            fused_probs  = fusion.fuse(
                rgb_probs.reshape(1, 2),
                mot_probs.reshape(1, 2)
            )[0]                                       # [2]

            fight_score  = float(fused_probs[1])
            smoothed     = smoother.update(fight_score)
            alarm        = hysteresis.decide(smoothed)

            fused_score  = smoothed
            rgb_score    = float(rgb_probs[1])
            motion_score = float(mot_probs[1])

        # ── FPS ──
        elapsed = time.time() - fps_timer
        if elapsed >= 1.0:
            fps_display = fps_counter / elapsed
            fps_counter = 0
            fps_timer   = time.time()

        # ── draw overlay ──
        display = draw_overlay(frame, fused_score, rgb_score, motion_score, alarm, fps_display)

        if writer:
            writer.write(display)

        if args.show:
            cv2.imshow("Violence Detection", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("Quit.")
                break
            elif key == ord("r"):
                # manual reset of smoother + hysteresis
                smoother.reset()
                hysteresis.reset()
                fused_score = rgb_score = motion_score = 0.0
                alarm = False
                print("Reset.")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("Done.")


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Real-time violence detection")

    # source
    parser.add_argument("--source",       type=str, default="0",
                        help="Camera index (0) or path to video file")

    # checkpoints
    parser.add_argument("--rgb_ckpt",     type=str,
                        default=str(ROOT / "results/checkpoints/rgb/best_rgb.pth"))
    parser.add_argument("--motion_ckpt",  type=str,
                        default=str(ROOT / "results/checkpoints/motion/best_motion.pth"))

    # configs
    parser.add_argument("--config_rgb",   type=str,
                        default=str(ROOT / "configs/train_rgb.yaml"))
    parser.add_argument("--config_motion",type=str,
                        default=str(ROOT / "configs/train_motion.yaml"))

    # fusion
    parser.add_argument("--rgb_weight",   type=float, default=0.4,
                        help="RGB stream weight (default: 0.4)")
    parser.add_argument("--motion_weight",type=float, default=0.6,
                        help="Motion stream weight (default: 0.6)")

    # smoothing + hysteresis
    parser.add_argument("--smooth_window",type=int,   default=8,
                        help="Temporal smoother window size (default: 8)")
    parser.add_argument("--high_thresh",  type=float, default=0.7,
                        help="Hysteresis: alarm ON threshold (default: 0.7)")
    parser.add_argument("--low_thresh",   type=float, default=0.4,
                        help="Hysteresis: alarm OFF threshold (default: 0.4)")

    # inference
    parser.add_argument("--stride",       type=int,   default=8,
                        help="Run inference every N frames (default: 8)")

    # output
    parser.add_argument("--save",         type=str,   default=None,
                        help="Save output video to this path (e.g. out.mp4)")
    parser.add_argument("--no_show",      action="store_true",
                        help="Disable display window (useful when saving only)")

    args = parser.parse_args()
    args.show = not args.no_show

    run(args)
