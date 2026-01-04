from torch.utils.data import DataLoader
from dataset import RWFVideoDataset

root = "../data/RWF-2000"

# RGB only
train_ds = RWFVideoDataset(root, split="train", clip_len=16, mode="rgb")
train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)

clips, labels = next(iter(train_loader))
print("RGB clips:", clips.shape)    # [B, T, 3, H, W]
print("Labels:", labels)

# Motion only
motion_ds = RWFVideoDataset(root, split="train", clip_len=16, mode="motion")
motion_loader = DataLoader(motion_ds, batch_size=2, shuffle=True)

mclips, mlabels = next(iter(motion_loader))
print("Motion clips:", mclips.shape)  # [B, T, 1, H, W]
print("Labels:", mlabels)

# Both
both_ds = RWFVideoDataset(root, split="train", clip_len=16, mode="both")
both_loader = DataLoader(both_ds, batch_size=2, shuffle=True)

rgb, motion, labels = next(iter(both_loader))
print("RGB:", rgb.shape, "Motion:", motion.shape, "Labels:", labels)
