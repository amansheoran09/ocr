"""Evaluation helper: character-level and exact-match accuracy.

Runs the trained model over a labelled dataset and reports how often the greedy
CTC decode matches the ground truth. Useful for sanity-checking a training run.

Usage:
    python evaluate.py --weights crnn.pth --data-dir data/train --limit 300
"""

import argparse

import torch
from torch.utils.data import DataLoader

from config import decode
from inference import OCRPredictor
from train import OCRDataset, collate_fn


def char_accuracy(pred, gt):
    """Length-normalised character match (simple positional comparison)."""
    if not gt:
        return 1.0 if not pred else 0.0
    matches = sum(p == g for p, g in zip(pred, gt))
    return matches / max(len(gt), len(pred))


@torch.no_grad()
def evaluate(weights, data_dir, limit=None):
    predictor = OCRPredictor(weights)
    model, device = predictor.model, predictor.device

    dataset = OCRDataset(data_dir)
    loader = DataLoader(dataset, batch_size=64, collate_fn=collate_fn)

    n = exact = 0
    char_acc_sum = 0.0
    samples = []
    for images, _, _, labels in loader:
        logits = model(images.to(device))          # (T, B, C)
        preds = logits.argmax(dim=2).permute(1, 0)  # (B, T)
        for i, gt in enumerate(labels):
            pred = decode(preds[i].tolist())
            exact += int(pred == gt)
            char_acc_sum += char_accuracy(pred, gt)
            if len(samples) < 10:
                samples.append((gt, pred))
            n += 1
            if limit and n >= limit:
                break
        if limit and n >= limit:
            break

    print(f"Evaluated {n} samples")
    print(f"Exact-match accuracy : {exact / n:.3f}")
    print(f"Char-level accuracy  : {char_acc_sum / n:.3f}")
    print("Samples (gt -> pred):")
    for gt, pred in samples:
        print(f"   {gt:<10} -> {pred}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the CRNN OCR model.")
    parser.add_argument("--weights", type=str, default="crnn.pth")
    parser.add_argument("--data-dir", type=str, default="data/train")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    evaluate(args.weights, args.data_dir, args.limit)


if __name__ == "__main__":
    main()
