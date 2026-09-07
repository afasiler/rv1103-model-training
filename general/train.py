"""
Generic training loop shape: load data -> forward -> loss -> backward ->
checkpoint. Under general/ (not pipeline/) because this shape doesn't
depend on the specific architecture - only model.py and prepare_data.py's
target format change if the architecture changes, this loop doesn't.

Loss: focal-loss-style for the heatmap (standard for CenterNet-style
heads - penalizes confident-wrong predictions harder than a plain MSE
would, and down-weights the many empty/background cells so they don't
dominate the loss), plain L1 for offset/size, masked to only the cells
that actually contain a ground-truth center (no point regressing offset/
size for a cell with no person in it).

Expects data prepared by pipeline/prepare_data.py (.npz files with
heatmap/offset/size arrays) - does not read raw images/YOLO labels itself.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from model import RV1103DetectionModel


class HeatmapTargetDataset(Dataset):
    """Reads .npz target files from prepare_data.py, plus the matching
    grayscale image. Expects <data_dir>/images/<name>.png and
    <targets_dir>/<name>.npz to share the same basename."""

    def __init__(self, images_dir, targets_dir):
        self.images_dir = images_dir
        self.targets_dir = targets_dir
        self.names = [
            os.path.splitext(f)[0] for f in os.listdir(targets_dir) if f.endswith(".npz")
        ]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        from PIL import Image
        img = Image.open(os.path.join(self.images_dir, name + ".png")).convert("L")
        img_arr = np.array(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_arr).unsqueeze(0)  # (1, H, W)

        target = np.load(os.path.join(self.targets_dir, name + ".npz"))
        heatmap = torch.from_numpy(target["heatmap"])
        offset = torch.from_numpy(target["offset"])
        size = torch.from_numpy(target["size"])
        return img_tensor, heatmap, offset, size


def focal_loss(pred, target, alpha=2.0, beta=4.0):
    """CornerNet/CenterNet-style penalty-reduced focal loss for heatmaps.
    pred: sigmoid output, 0..1. target: 0..1, 1.0 at true centers."""
    pos_mask = (target == 1.0).float()
    neg_mask = (target < 1.0).float()

    pos_loss = -torch.log(pred.clamp(min=1e-6)) * torch.pow(1 - pred, alpha) * pos_mask
    neg_loss = -torch.log((1 - pred).clamp(min=1e-6)) * torch.pow(pred, alpha) * torch.pow(1 - target, beta) * neg_mask

    n_pos = pos_mask.sum()
    if n_pos == 0:
        return neg_loss.sum()
    return (pos_loss.sum() + neg_loss.sum()) / n_pos


def offset_size_loss(pred, target, heatmap_target):
    """Only penalize offset/size at cells with an actual ground-truth
    center - elsewhere there's nothing meaningful to regress toward."""
    mask = (heatmap_target == 1.0).unsqueeze(1)  # (N, 1, H, W), broadcasts over the 2 channels
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device)
    return F.l1_loss(pred * mask, target * mask, reduction="sum") / mask.sum()


def train(data_dir, targets_dir, epochs, batch_size, lr, checkpoint_out):
    dataset = HeatmapTargetDataset(os.path.join(data_dir, "images"), targets_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    print(f"{len(dataset)} training examples")

    model = RV1103DetectionModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for img, heatmap_t, offset_t, size_t in loader:
            optimizer.zero_grad()
            heatmap_p, offset_p, size_p = model(img)
            heatmap_p = heatmap_p.squeeze(1)  # (N, H, W), matches heatmap_t

            loss_hm = focal_loss(heatmap_p, heatmap_t)
            loss_off = offset_size_loss(offset_p, offset_t, heatmap_t)
            loss_sz = offset_size_loss(size_p, size_t, heatmap_t)
            loss = loss_hm + loss_off + 0.1 * loss_sz  # size loss weighted down - larger-magnitude target than offset

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"epoch {epoch+1}/{epochs}: avg loss {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), checkpoint_out)
    print(f"saved checkpoint to {checkpoint_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="directory with an images/ subfolder")
    parser.add_argument("--targets-dir", required=True, help="output of prepare_data.py (.npz files)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--checkpoint-out", default="rv1103_detector.pt")
    args = parser.parse_args()
    train(args.data_dir, args.targets_dir, args.epochs, args.batch_size, args.lr, args.checkpoint_out)
