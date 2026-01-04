# helpers: metrics, logging, seeding, etc.
import os 
from pathlib import Path
import numpy as np 

# supported video extensions
VIDEO_EXTS = ["*.mp4", "*.MP4", "*.avi", "*.AVI", "*.mkv", "*.MOV", "*.mov"]

def get_videos(folder: Path):
    """Return list of video paths inside folder (any supported extension)."""
    vids = []
    for ext in VIDEO_EXTS:
        vids.extend(folder.glob(ext))
    return vids

def uniform_sample_indices(num_frames: int, clip_len: int):
    """Return indices for uniformly sampling clip_len frames."""
    if num_frames <= 0:
        return []

    if num_frames >= clip_len:
        idxs = np.linspace(0, num_frames - 1, clip_len)
        idxs = np.round(idxs).astype(int).tolist()
    else:
        # if video shorter than clip_len, repeat last frame
        idxs = list(range(num_frames))
        while len(idxs) < clip_len:
            idxs.append(num_frames - 1)
    return idxs
