"""
app.py
------
Streamlit web app for Real-Time Violence Detection.

Tabs:
  Demo    — upload a video, run two-stream inference, view annotated output + score chart
  Metrics — confusion matrices, per-class metrics, training loss curves

Run:
    streamlit run app.py
"""

import os
import sys
import tempfile
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

from realtime.realtime_infer import (
    build_rgb_model,
    build_motion_model,
    load_checkpoint,
    build_rgb_clip,
    build_motion_clip,
    draw_overlay,
)
from src.fusion import ScoreFusion, TemporalSmoother, HysteresisDecision


# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Violence Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .alert-box {
        background-color: #ff4b4b22;
        border: 2px solid #ff4b4b;
        border-radius: 8px;
        padding: 12px 20px;
        color: #ff4b4b;
        font-size: 1.2rem;
        font-weight: bold;
        text-align: center;
    }
    .safe-box {
        background-color: #21c35422;
        border: 2px solid #21c354;
        border-radius: 8px;
        padding: 12px 20px;
        color: #21c354;
        font-size: 1.2rem;
        font-weight: bold;
        text-align: center;
    }
    .metric-card {
        background-color: #1e1e2e;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Config loading
# ─────────────────────────────────────────────

@st.cache_resource
def load_configs():
    with open(ROOT / "configs/train_rgb.yaml")    as f: cfg_rgb    = yaml.safe_load(f)
    with open(ROOT / "configs/train_motion.yaml") as f: cfg_motion = yaml.safe_load(f)
    return cfg_rgb, cfg_motion


# ─────────────────────────────────────────────
# Model loading — cached so models load only once
# ─────────────────────────────────────────────

@st.cache_resource
def load_models():
    cfg_rgb, cfg_motion = load_configs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rgb_ckpt    = str(ROOT / cfg_rgb["checkpoint"]["save_dir"]    / cfg_rgb["checkpoint"]["best_model"])
    motion_ckpt = str(ROOT / cfg_motion["checkpoint"]["save_dir"] / cfg_motion["checkpoint"]["best_model"])

    rgb_model    = build_rgb_model(cfg_rgb, device)
    motion_model = build_motion_model(cfg_motion, device)

    load_checkpoint(rgb_model,    rgb_ckpt,    device)
    load_checkpoint(motion_model, motion_ckpt, device)

    return rgb_model, motion_model, device, cfg_rgb, cfg_motion


# ─────────────────────────────────────────────
# Video processing
# ─────────────────────────────────────────────

def process_video(video_path: str,
                  rgb_weight: float, motion_weight: float,
                  smooth_window: int,
                  high_thresh: float, low_thresh: float,
                  stride: int,
                  progress_bar, status_text) -> tuple:
    """
    Process video through both streams.
    Returns:
        output_path : str — path to annotated output video
        timeline    : dict — frame-by-frame scores for chart
        stats       : dict — summary statistics
    """
    rgb_model, motion_model, device, cfg_rgb, _ = load_models()

    clip_len  = cfg_rgb["data"]["clip_len"]
    clip_size = cfg_rgb["data"]["resize"][0]

    fusion     = ScoreFusion(rgb_weight=rgb_weight, motion_weight=motion_weight)
    smoother   = TemporalSmoother(window=smooth_window)
    hysteresis = HysteresisDecision(high_thresh=high_thresh, low_thresh=low_thresh)

    cap     = cv2.VideoCapture(video_path)
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # output temp file
    tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_out.close()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_out.name, fourcc, src_fps, (src_w, src_h))

    frame_buffer = deque(maxlen=clip_len)
    frame_count  = 0
    fused_score  = 0.0
    rgb_score    = 0.0
    motion_score = 0.0
    alarm        = False

    timeline = {"frame": [], "fused": [], "rgb": [], "motion": [], "alarm": []}
    alert_frame_count = 0
    max_score = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_buffer.append(rgb_frame)

        if len(frame_buffer) == clip_len and frame_count % stride == 0:
            with torch.no_grad():
                rgb_probs, mot_probs = _infer(
                    rgb_model, motion_model,
                    list(frame_buffer), device, clip_size
                )

            fused_probs  = fusion.fuse(rgb_probs.reshape(1, 2), mot_probs.reshape(1, 2))[0]
            fight_score  = float(fused_probs[1])
            smoothed     = smoother.update(fight_score)
            alarm        = hysteresis.decide(smoothed)

            fused_score  = smoothed
            rgb_score    = float(rgb_probs[1])
            motion_score = float(mot_probs[1])

        if alarm:
            alert_frame_count += 1
        max_score = max(max_score, fused_score)

        timeline["frame"].append(frame_count)
        timeline["fused"].append(round(fused_score, 4))
        timeline["rgb"].append(round(rgb_score, 4))
        timeline["motion"].append(round(motion_score, 4))
        timeline["alarm"].append(int(alarm))

        display = draw_overlay(frame, fused_score, rgb_score, motion_score, alarm, fps=0.0)
        writer.write(display)

        # update progress every 10 frames
        if frame_count % 10 == 0:
            progress_bar.progress(min(frame_count / total, 1.0))
            status_text.text(f"Processing frame {frame_count}/{total}  |  score: {fused_score:.2f}")

    cap.release()
    writer.release()
    progress_bar.progress(1.0)
    status_text.text("Done!")

    stats = {
        "total_frames":      frame_count,
        "alert_frames":      alert_frame_count,
        "alert_pct":         round(alert_frame_count / max(frame_count, 1) * 100, 1),
        "max_score":         round(max_score, 4),
        "avg_score":         round(float(np.mean(timeline["fused"])), 4),
        "duration_sec":      round(frame_count / src_fps, 1),
        "fps":               round(src_fps, 1),
        "resolution":        f"{src_w}×{src_h}",
    }

    return tmp_out.name, timeline, stats


@torch.no_grad()
def _infer(rgb_model, motion_model, frames, device, clip_size):
    rgb_clip    = build_rgb_clip(frames, clip_size).to(device)
    motion_clip = build_motion_clip(frames, clip_size).to(device)

    rgb_out   = rgb_model(rgb_clip)
    rgb_out   = rgb_out.squeeze(-1).squeeze(-1).squeeze(-1)
    rgb_probs = torch.softmax(rgb_out, dim=1).squeeze(0).cpu().numpy()

    B, T, C, H, W = motion_clip.shape
    mot_in    = motion_clip.view(B * T, C, H, W)
    mot_out   = motion_model(mot_in)
    mot_out   = mot_out.view(B, T, -1).mean(dim=1).squeeze(0)
    mot_probs = torch.softmax(mot_out, dim=0).cpu().numpy()

    return rgb_probs, mot_probs


# ─────────────────────────────────────────────
# Score timeline chart
# ─────────────────────────────────────────────

def make_score_chart(timeline: dict, high_thresh: float, low_thresh: float) -> go.Figure:
    frames  = timeline["frame"]
    fused   = timeline["fused"]
    rgb     = timeline["rgb"]
    motion  = timeline["motion"]
    alarms  = timeline["alarm"]

    # shade alert regions
    alert_shapes = []
    in_alert = False
    start = 0
    for i, a in enumerate(alarms):
        if a and not in_alert:
            in_alert = True
            start = frames[i]
        elif not a and in_alert:
            in_alert = False
            alert_shapes.append(dict(
                type="rect", xref="x", yref="paper",
                x0=start, x1=frames[i], y0=0, y1=1,
                fillcolor="rgba(255,75,75,0.15)", line_width=0
            ))
    if in_alert:
        alert_shapes.append(dict(
            type="rect", xref="x", yref="paper",
            x0=start, x1=frames[-1], y0=0, y1=1,
            fillcolor="rgba(255,75,75,0.15)", line_width=0
        ))

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=frames, y=fused, name="Fused Score",
        line=dict(color="#ff4b4b", width=2.5),
        fill="tozeroy", fillcolor="rgba(255,75,75,0.08)"
    ))
    fig.add_trace(go.Scatter(
        x=frames, y=rgb, name="RGB Score",
        line=dict(color="#4b9fff", width=1.5, dash="dot")
    ))
    fig.add_trace(go.Scatter(
        x=frames, y=motion, name="Motion Score",
        line=dict(color="#4bff9f", width=1.5, dash="dot")
    ))

    # threshold lines
    fig.add_hline(y=high_thresh, line_dash="dash", line_color="red",
                  annotation_text=f"Alert ON ({high_thresh})", annotation_position="right")
    fig.add_hline(y=low_thresh, line_dash="dash", line_color="orange",
                  annotation_text=f"Alert OFF ({low_thresh})", annotation_position="right")

    fig.update_layout(
        shapes=alert_shapes,
        title="Violence Score Timeline",
        xaxis_title="Frame",
        yaxis_title="Fight Probability",
        yaxis=dict(range=[0, 1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=350,
        margin=dict(l=40, r=120, t=50, b=40),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font=dict(color="#fafafa"),
    )

    return fig


# ─────────────────────────────────────────────
# Metrics tab helpers
# ─────────────────────────────────────────────

def load_csv_metrics(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path, header=0)
    df.columns = ["Metric", "Value"]
    return df


def loss_chart(csv_path: str, title: str) -> go.Figure:
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path)

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Loss", "Accuracy"))
    fig.add_trace(go.Scatter(x=df["epoch"], y=df["train_loss"],
                             name="Train Loss", line=dict(color="#4b9fff")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["epoch"], y=df["val_loss"],
                             name="Val Loss", line=dict(color="#ff4b4b")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["epoch"], y=df["train_acc"],
                             name="Train Acc", line=dict(color="#4b9fff")), row=1, col=2)
    fig.add_trace(go.Scatter(x=df["epoch"], y=df["val_acc"],
                             name="Val Acc", line=dict(color="#ff4b4b")), row=1, col=2)

    fig.update_layout(
        title=title, height=320,
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        font=dict(color="#fafafa"),
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

def sidebar():
    st.sidebar.title("⚙️ Settings")

    st.sidebar.subheader("Fusion Weights")
    rgb_w = st.sidebar.slider("RGB weight",    0.1, 0.9, 0.7, 0.1)
    mot_w = round(1.0 - rgb_w, 1)
    st.sidebar.caption(f"Motion weight: **{mot_w}**  (auto = 1 − RGB)")

    st.sidebar.subheader("Hysteresis Thresholds")
    high_thresh = st.sidebar.slider("Alert ON threshold",  0.3, 0.9, 0.5, 0.05)
    low_thresh  = st.sidebar.slider("Alert OFF threshold", 0.1, 0.6, 0.3, 0.05)
    if low_thresh >= high_thresh:
        st.sidebar.error("Alert OFF must be less than Alert ON")
        low_thresh = high_thresh - 0.1

    st.sidebar.subheader("Inference")
    smooth_window = st.sidebar.slider("Smoothing window (frames)", 1, 16, 4)
    stride        = st.sidebar.slider("Inference stride (frames)", 1, 16, 4,
                                      help="Run inference every N frames. Lower = more accurate but slower.")

    st.sidebar.divider()

    # model status
    rgb_ckpt    = ROOT / "results/checkpoints/rgb/best_rgb.pth"
    motion_ckpt = ROOT / "results/checkpoints/motion/best_motion.pth"
    st.sidebar.subheader("Model Status")
    st.sidebar.markdown(
        f"{'✅' if rgb_ckpt.exists() else '❌'} RGB checkpoint  \n"
        f"{'✅' if motion_ckpt.exists() else '❌'} Motion checkpoint  \n"
        f"{'🟢 CUDA' if torch.cuda.is_available() else '🟡 CPU'} "
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}"
    )

    return rgb_w, mot_w, high_thresh, low_thresh, smooth_window, stride


# ─────────────────────────────────────────────
# Tab: Demo
# ─────────────────────────────────────────────

def tab_demo(rgb_w, mot_w, high_thresh, low_thresh, smooth_window, stride):
    st.header("Violence Detection — Demo")
    st.caption("Upload a video clip. The system will analyse it using RGB + Motion streams and show the annotated output.")

    uploaded = st.file_uploader(
        "Upload video", type=["mp4", "avi", "mkv", "mov"],
        help="Short clips (< 2 min) are recommended for faster processing."
    )

    if uploaded is None:
        st.info("Upload a video to get started.")
        return

    # save uploaded file to temp
    tmp_in = tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix, delete=False)
    tmp_in.write(uploaded.read())
    tmp_in.close()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Input")
        st.video(tmp_in.name)

    with col2:
        st.subheader("Settings summary")
        st.markdown(f"""
        | Setting | Value |
        |---|---|
        | RGB weight | **{rgb_w}** |
        | Motion weight | **{mot_w}** |
        | Alert ON | **{high_thresh}** |
        | Alert OFF | **{low_thresh}** |
        | Smooth window | **{smooth_window}** |
        | Inference stride | **{stride}** |
        """)

        run_btn = st.button("▶ Run Analysis", type="primary", use_container_width=True)

    if not run_btn:
        return

    st.divider()
    progress_bar = st.progress(0.0)
    status_text  = st.empty()

    with st.spinner("Loading models..."):
        load_models()

    output_path, timeline, stats = process_video(
        tmp_in.name,
        rgb_w, mot_w,
        smooth_window, high_thresh, low_thresh,
        stride,
        progress_bar, status_text
    )

    # ── verdict ──
    # Use both hysteresis alarm frames AND raw max/avg score as signals
    violence_by_alarm = stats["alert_pct"] > 5
    violence_by_score = stats["max_score"] >= high_thresh
    suspicious        = stats["avg_score"] >= 0.35 or stats["max_score"] >= 0.4

    if violence_by_alarm or violence_by_score:
        st.markdown(
            f'<div class="alert-box">🚨 VIOLENCE DETECTED — '
            f'max score: {stats["max_score"]:.2f} | '
            f'{stats["alert_pct"]}% of frames triggered alert</div>',
            unsafe_allow_html=True
        )
    elif suspicious:
        st.markdown(
            f'<div style="background:#ff990022;border:2px solid #ff9900;border-radius:8px;'
            f'padding:12px 20px;color:#ff9900;font-size:1.2rem;font-weight:bold;text-align:center;">'
            f'⚠️ SUSPICIOUS ACTIVITY — max score: {stats["max_score"]:.2f} (below alert threshold {high_thresh})'
            f'</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="safe-box">✅ NO VIOLENCE DETECTED — max score: {stats["max_score"]:.2f}</div>',
            unsafe_allow_html=True
        )

    st.divider()

    # ── output video + stats ──
    col_vid, col_stats = st.columns([2, 1])

    with col_vid:
        st.subheader("Annotated Output")
        with open(output_path, "rb") as f:
            st.video(f.read())
        with open(output_path, "rb") as f:
            st.download_button("⬇ Download Annotated Video", f,
                               file_name="violence_detection_output.mp4",
                               mime="video/mp4")

    with col_stats:
        st.subheader("Summary")
        st.metric("Max Violence Score",  f"{stats['max_score']:.3f}")
        st.metric("Avg Violence Score",  f"{stats['avg_score']:.3f}")
        st.metric("Alert Frames",        f"{stats['alert_frames']} / {stats['total_frames']}")
        st.metric("Alert %",             f"{stats['alert_pct']}%")
        st.metric("Duration",            f"{stats['duration_sec']}s @ {stats['fps']} fps")
        st.metric("Resolution",          stats["resolution"])

    # ── score timeline chart ──
    st.subheader("Score Timeline")
    fig = make_score_chart(timeline, high_thresh, low_thresh)
    st.plotly_chart(fig, use_container_width=True)

    # cleanup
    os.unlink(tmp_in.name)


# ─────────────────────────────────────────────
# Tab: Metrics
# ─────────────────────────────────────────────

def tab_metrics():
    st.header("Model Evaluation Metrics")

    # ── confusion matrices ──
    st.subheader("Confusion Matrices")
    cm_col1, cm_col2, cm_col3 = st.columns(3)

    cm_files = {
        "RGB Stream (S3D)":         ROOT / "results/logs/rgb/confusion_matrix_rgb_val.png",
        "Motion Stream (ResNet+TSM)": ROOT / "results/logs/motion/confusion_matrix_motion_val.png",
        "Fusion":                   ROOT / "results/logs/fusion/confusion_matrix_fusion_val.png",
    }
    for col, (title, path) in zip([cm_col1, cm_col2, cm_col3], cm_files.items()):
        with col:
            st.markdown(f"**{title}**")
            if path.exists():
                st.image(str(path), use_column_width=True)
            else:
                st.warning("Not found. Run eval script first.")

    st.divider()

    # ── per-stream metrics tables ──
    st.subheader("Per-Stream Metrics (Val Split)")
    mc1, mc2, mc3 = st.columns(3)

    metric_files = {
        "RGB":    ROOT / "results/logs/rgb/eval_rgb_val_results.csv",
        "Motion": ROOT / "results/logs/motion/eval_motion_val_results.csv",
        "Fusion": ROOT / "results/logs/fusion/eval_fusion_val_results.csv",
    }
    for col, (label, path) in zip([mc1, mc2, mc3], metric_files.items()):
        with col:
            st.markdown(f"**{label}**")
            df = load_csv_metrics(str(path))
            if df is not None:
                # highlight key rows
                key_rows = df[df["Metric"].str.contains("accuracy|f1_macro|roc_auc", case=False, na=False)]
                st.dataframe(key_rows, use_container_width=True, hide_index=True)
                with st.expander("Full table"):
                    st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.warning("Not found.")

    st.divider()

    # ── training loss curves ──
    st.subheader("Training Curves")

    fig_rgb = loss_chart(
        str(ROOT / "results/logs/rgb/rgb_losses.csv"),
        "RGB Stream — Training"
    )
    fig_mot = loss_chart(
        str(ROOT / "results/logs/motion/motion_losses.csv"),
        "Motion Stream — Training"
    )

    lc1, lc2 = st.columns(2)
    with lc1:
        if fig_rgb:
            st.plotly_chart(fig_rgb, use_container_width=True)
        else:
            st.warning("RGB training log not found.")
    with lc2:
        if fig_mot:
            st.plotly_chart(fig_mot, use_container_width=True)
        else:
            st.warning("Motion training log not found.")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    st.title("🔍 Real-Time Violence Detection")
    st.caption("Two-stream deep learning system: S3D (RGB) + ResNet18+TSM (Motion) | RWF-2000 dataset")

    rgb_w, mot_w, high_thresh, low_thresh, smooth_window, stride = sidebar()

    tab1, tab2 = st.tabs(["▶ Demo", "📊 Metrics"])

    with tab1:
        tab_demo(rgb_w, mot_w, high_thresh, low_thresh, smooth_window, stride)

    with tab2:
        tab_metrics()


if __name__ == "__main__":
    main()
