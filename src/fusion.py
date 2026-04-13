"""
fusion.py
---------
Score-level fusion utilities for two-stream violence detection.

Components:
  ScoreFusion       — weighted average of RGB + Motion Fight probabilities
  TemporalSmoother  — rolling window average for stable real-time scores
  HysteresisDecision — stateful alarm with separate enter/exit thresholds

Design: both streams are trained independently.
Fusion happens purely at inference time over their softmax outputs.
No additional training is required.
"""

import numpy as np


# ─────────────────────────────────────────────
# Score Fusion
# ─────────────────────────────────────────────

class ScoreFusion:
    """
    Weighted average of softmax probability vectors from two streams.

    Both streams output [N, 2] probability arrays (NonFight, Fight).
    The fused result is also [N, 2] and sums to 1 along dim=1.

    Args:
        rgb_weight    : relative weight for RGB stream    (default 0.5)
        motion_weight : relative weight for Motion stream (default 0.5)

    Weights are automatically normalized so they sum to 1.
    """

    def __init__(self, rgb_weight: float = 0.5, motion_weight: float = 0.5):
        total = rgb_weight + motion_weight
        self.rgb_w    = rgb_weight    / total
        self.motion_w = motion_weight / total

    def fuse(self, rgb_probs: np.ndarray, motion_probs: np.ndarray) -> np.ndarray:
        """
        Fuse probability arrays from both streams.

        Args:
            rgb_probs    : np.ndarray [N, 2] or [2]
            motion_probs : np.ndarray [N, 2] or [2]

        Returns:
            fused_probs  : np.ndarray same shape, rows sum to 1
        """
        return self.rgb_w * rgb_probs + self.motion_w * motion_probs

    def fight_score(self, rgb_probs: np.ndarray, motion_probs: np.ndarray) -> np.ndarray:
        """
        Return the fused Fight class probability only.

        Args:
            rgb_probs    : np.ndarray [N, 2] or scalar [2]
            motion_probs : np.ndarray [N, 2] or scalar [2]

        Returns:
            np.ndarray [N] — Fight probability for each sample
        """
        fused = self.fuse(rgb_probs, motion_probs)
        return fused[..., 1]  # index 1 = Fight class

    def __repr__(self):
        return f"ScoreFusion(rgb={self.rgb_w:.2f}, motion={self.motion_w:.2f})"


# ─────────────────────────────────────────────
# Temporal Smoother
# ─────────────────────────────────────────────

class TemporalSmoother:
    """
    Rolling window average over recent Fight scores.

    Reduces jitter from frame-to-frame fluctuations in real-time inference.
    At every timestep, call update(score) to get the smoothed value.

    Args:
        window : number of recent scores to average (default 8)
    """

    def __init__(self, window: int = 8):
        self.window = window
        self._buffer: list = []

    def update(self, score: float) -> float:
        """Add score and return current smoothed average."""
        self._buffer.append(score)
        if len(self._buffer) > self.window:
            self._buffer.pop(0)
        return float(np.mean(self._buffer))

    def reset(self):
        """Clear buffer — call between video clips."""
        self._buffer.clear()

    @property
    def current(self) -> float:
        """Return current smoothed value without updating."""
        return float(np.mean(self._buffer)) if self._buffer else 0.0


# ─────────────────────────────────────────────
# Hysteresis Decision
# ─────────────────────────────────────────────

class HysteresisDecision:
    """
    Stateful violence alarm with hysteresis thresholds.

    Prevents rapid toggling by using separate thresholds:
      - alarm activates  when score >= high_thresh
      - alarm deactivates when score <  low_thresh

    Args:
        high_thresh : threshold to trigger alarm  (default 0.7)
        low_thresh  : threshold to clear alarm    (default 0.4)
    """

    def __init__(self, high_thresh: float = 0.7, low_thresh: float = 0.4):
        assert low_thresh < high_thresh, "low_thresh must be less than high_thresh"
        self.high_thresh = high_thresh
        self.low_thresh  = low_thresh
        self._active     = False

    def decide(self, score: float) -> bool:
        """
        Update state and return current alarm decision.

        Args:
            score : float in [0, 1] — fused Fight probability

        Returns:
            bool — True if violence alarm is active
        """
        if not self._active and score >= self.high_thresh:
            self._active = True
        elif self._active and score < self.low_thresh:
            self._active = False
        return self._active

    def reset(self):
        """Reset alarm state — call between video clips."""
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active
