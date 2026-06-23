"""Phase 4: Training loop with CTC loss.

Loads the synthetic dataset, trains the CRNN with ``torch.nn.CTCLoss`` and
saves the weights to ``crnn.pth``. The trickiest part of CTC is getting the
tensor shapes right, so the data path is heavily commented:

    logits (from model) : (T, B, NUM_CLASSES)
    log_probs for CTC   : log_softmax(logits, dim=2)  -> (T, B, NUM_CLASSES)
    targets             : 1-D concatenation of all label indices in the batch
    input_lengths       : (B,) every entry = T (CNN output is fixed width)
    target_lengths      : (B,) true length of each label

Usage:
    python train.py --epochs 5 --batch-size 32
"""

import argparse
import csv
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from config import (
    BLANK_IDX,
    IMG_HEIGHT,
    IMG_WIDTH,
    NUM_CLASSES,
    decode,
    encode,
)
from model import CRNN


class OCRDataset(Dataset):
    """Reads images + labels.csv and returns (image_tensor, encoded_label)."""

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.samples = []
        with open(os.path.join(data_dir, "labels.csv"), newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append((row["filename"], row["label"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, label = self.samples[idx]
        path = os.path.join(self.data_dir, filename)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        # Normalise to [0, 1] and add the channel dimension -> (1, H, W).
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).unsqueeze(0)
        target = torch.tensor(encode(label), dtype=torch.long)
        return img, target, label


def collate_fn(batch):
    """Stack images and flatten targets the way CTCLoss expects.

    CTCLoss wants the targets as one concatenated 1-D tensor plus a vector of
    per-sample target lengths, so we build those here instead of padding.
    """
    images, targets, labels = zip(*batch)
    images = torch.stack(images, dim=0)                       # (B, 1, H, W)
    target_lengths = torch.tensor([t.numel() for t in targets], dtype=torch.long)
    targets = torch.cat(targets, dim=0)                       # (sum(len),)
    return images, targets, target_lengths, list(labels)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset = OCRDataset(args.data_dir)
    print(f"Dataset size: {len(dataset)}")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.workers,
    )

    model = CRNN().to(device)
    # zero_infinity guards against the occasional batch where T < target length.
    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # A OneCycle schedule (warm-up then anneal) drives the optimiser through the
    # flat CTC "constant-output" saddles far faster than a fixed LR, which lets
    # the model overfit this small synthetic set within a handful of epochs.
    steps_per_epoch = len(loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.15,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for step, (images, targets, target_lengths, labels) in enumerate(loader):
            images = images.to(device)
            targets = targets.to(device)

            logits = model(images)                      # (T, B, NUM_CLASSES)
            log_probs = logits.log_softmax(dim=2)       # (T, B, NUM_CLASSES)

            T, B, _ = log_probs.shape
            # Every sample uses the full CNN sequence length T.
            input_lengths = torch.full((B,), T, dtype=torch.long)

            loss = criterion(log_probs, targets, input_lengths, target_lengths)

            optimizer.zero_grad()
            loss.backward()
            # Clip to keep the LSTM stable early in training.
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            if (step + 1) % 10 == 0:
                print(
                    f"epoch {epoch} step {step + 1}/{len(loader)} "
                    f"loss {loss.item():.4f}"
                )

        avg = running_loss / len(loader)
        print(f"== epoch {epoch} done. avg loss {avg:.4f} ==")
        _show_samples(model, loader, device, n=3)

    torch.save(model.state_dict(), args.out)
    print(f"Saved weights to {args.out}")


@torch.no_grad()
def _show_samples(model, loader, device, n=3):
    """Print a few greedy-decoded predictions to eyeball progress."""
    model.eval()
    images, _, _, labels = next(iter(loader))
    images = images.to(device)
    logits = model(images)                      # (T, B, NUM_CLASSES)
    preds = logits.argmax(dim=2).permute(1, 0)  # (B, T)
    for i in range(min(n, len(labels))):
        print(f"   gt='{labels[i]}'  pred='{decode(preds[i].tolist())}'")
    model.train()


def main():
    parser = argparse.ArgumentParser(description="Train the CRNN OCR model.")
    parser.add_argument("--data-dir", type=str, default="data/train")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=str, default="crnn.pth")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
