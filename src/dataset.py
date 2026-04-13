import cv2 
import numpy as np 
import torch
from torch.utils.data import Dataset
from pathlib import Path
import torchvision.transforms.functional as TF
import random

from .utils import get_videos, uniform_sample_indices, seed_everything

seed_everything(42)


class RWFVideoDataset(Dataset):
    """
    PyTorch Dataset for RWF-2000.

    Args:
        root_dir: path to 'data/RWF-2000'
        split: 'train', 'val', or 'test'
        clip_len: number of frames per clip (T)
        resize: (width, height) to resize frames, e.g. (224, 224)
        mode:
            'rgb'   -> return RGB clip only
            'motion'-> return motion clip only (frame differences)
            'both'  -> return (rgb_clip, motion_clip, label)
        augment: if True, apply augmentation (only for training)
    """

    def __init__(self,
                 root_dir: str,
                 split: str = "train",
                 clip_len: int = 16,
                 resize=(224, 224),
                 mode: str = "rgb",
                 augment: bool = False):
        
        assert split in {"train", "val", "test"}
        assert mode in {"rgb", "motion", "both"}

        self.root_dir = Path(root_dir)
        self.split = split
        self.clip_len = clip_len
        self.resize = resize  # (width, height)
        self.mode = mode
        self.augment = augment  # only True for training split
        
        self.samples = []  # list of (video_path, label)
        
        for cls_name, label in [("Fight", 1), ("NonFight", 0)]:
            folder = self.root_dir / split / cls_name
            videos = get_videos(folder)
            for v in videos:
                self.samples.append((v, label))
        print(f"[{split}] Found {len(self.samples)} videos (mode={mode}, augment={augment})")

    def __len__(self):
        return len(self.samples)

    def _load_frames(self, video_path: Path):
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # BGR -> RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()
        return frames

    def _get_augment_params(self):
        """
        Sample augmentation parameters ONCE per clip so that all frames
        in the same clip are transformed identically.
        This is critical — if each frame gets different augmentation,
        the motion clip (frame differences) becomes meaningless.
        """
        return {
            "hflip": random.random() < 0.5,
            "brightness": random.uniform(0.7, 1.3),   # simulate CCTV lighting variation
            "contrast":   random.uniform(0.7, 1.3),   # simulate lens/exposure difference
            "grayscale":  random.random() < 0.1,      # simulate low-quality CCTV footage
        }

    def _apply_augment_to_frame(self, img_tensor, params):
        """
        Apply augmentation to a single RGB frame tensor [3, H, W].
        NOTE: Only applied to RGB frames — NOT motion frames.
        Motion frames are derived from already-augmented raw frames,
        so they inherit the spatial flip automatically.
        """
        if params["hflip"]:
            img_tensor = TF.hflip(img_tensor)
        img_tensor = TF.adjust_brightness(img_tensor, params["brightness"])
        img_tensor = TF.adjust_contrast(img_tensor, params["contrast"])
        if params["grayscale"]:
            img_tensor = TF.rgb_to_grayscale(img_tensor, num_output_channels=3)
        return img_tensor

    def _build_rgb_clip(self, frames, idxs, aug_params=None):
        """Build RGB clip tensor [T, 3, H, W]."""
        w, h = self.resize  # (width, height)
        clip = []
        for i in idxs:
            img = frames[i]
            img = cv2.resize(img, (w, h))  # cv2 uses (width, height)
            img = torch.from_numpy(img).permute(2, 0, 1).float()  # [3, H, W]
            img = img / 255.0
            if aug_params is not None:
                img = self._apply_augment_to_frame(img, aug_params)
            clip.append(img)
        clip = torch.stack(clip, dim=0)  # [T, 3, H, W]
        return clip
    
    def _build_motion_clip(self, frames, idxs, aug_params=None):
        """
        Build motion clip tensor [T, 1, H, W] using abs diff of grayscale frames.
        We compute T-1 diffs and duplicate last to reach length T.

        Horizontal flip is applied to raw frames BEFORE computing diff,
        so the motion direction is consistent with the RGB stream.
        Brightness/contrast/grayscale are NOT applied to motion frames
        because they operate on intensity, not motion signal.
        """
        w, h = self.resize  # (width, height)

        # get sampled frames first
        sampled = [frames[i] for i in idxs]

        # convert to grayscale and resize
        gray_frames = []
        for img in sampled:
            img = cv2.resize(img, (w, h))
            # apply horizontal flip to raw frame before grayscale conversion
            # so motion direction matches RGB stream
            if aug_params is not None and aug_params["hflip"]:
                img = cv2.flip(img, 1)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            gray_frames.append(gray)

        diffs = []
        for t in range(1, len(gray_frames)):
            diff = cv2.absdiff(gray_frames[t], gray_frames[t - 1])
            diff = np.clip(diff * 5, 0, 255).astype(np.uint8)
            diffs.append(diff)
        
        if len(diffs) == 0:
            # edge case: not enough frames -> zeros
            motion = torch.zeros(self.clip_len, 1, h, w)  # [T,1,H,W]
            return motion
        
        # pad last diff to reach T
        while len(diffs) < self.clip_len:
            diffs.append(diffs[-1])

        # convert to tensor
        motion_frames = []
        for diff in diffs[:self.clip_len]:
            timg = torch.from_numpy(diff).unsqueeze(0).float() / 255.0  # [1, H, W]
            motion_frames.append(timg)
        motion = torch.stack(motion_frames, dim=0)  # [T, 1, H, W]
        return motion
    
    def __getitem__(self, index):
        video_path, label = self.samples[index]
        frames = self._load_frames(video_path)

        w, h = self.resize

        # sample augmentation params ONCE per clip (consistent across all frames)
        aug_params = self._get_augment_params() if self.augment else None

        if len(frames) == 0:
            if self.mode == "rgb":
                clip = torch.zeros(self.clip_len, 3, h, w)
                return clip, torch.tensor(label, dtype=torch.long)
            elif self.mode == "motion":
                clip = torch.zeros(self.clip_len, 1, h, w)
                return clip, torch.tensor(label, dtype=torch.long)
            else:
                rgb_clip = torch.zeros(self.clip_len, 3, h, w)
                motion_clip = torch.zeros(self.clip_len, 1, h, w)
                return rgb_clip, motion_clip, torch.tensor(label, dtype=torch.long)
            
        idxs = uniform_sample_indices(len(frames), self.clip_len)
        
        if self.mode == "rgb":
            rgb_clip = self._build_rgb_clip(frames, idxs, aug_params)
            return rgb_clip, torch.tensor(label, dtype=torch.long)

        elif self.mode == "motion":
            motion_clip = self._build_motion_clip(frames, idxs, aug_params)
            return motion_clip, torch.tensor(label, dtype=torch.long)

        else:  # both
            rgb_clip = self._build_rgb_clip(frames, idxs, aug_params)
            motion_clip = self._build_motion_clip(frames, idxs, aug_params)
            return rgb_clip, motion_clip, torch.tensor(label, dtype=torch.long)


# if __name__ == "__main__":
#     # test without augmentation (val mode)
#     ds_val = RWFVideoDataset(root_dir="data/RWF-2000", split="val", mode="both", augment=False)
#     sample = ds_val[0]
#     print("Val sample shapes:", [x.shape for x in sample])

#     # test with augmentation (train mode)
#     ds_train = RWFVideoDataset(root_dir="data/RWF-2000", split="train", mode="both", augment=True)
#     sample = ds_train[0]
#     print("Train sample shapes:", [x.shape for x in sample])