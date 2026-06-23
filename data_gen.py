"""Phase 2: Synthetic data generation.

Renders random alphanumeric strings into 32x128 grayscale images using
system fonts, applies light augmentations (blur, rotation, noise) and
writes them to ``data/train/`` alongside a ``labels.csv`` manifest.

Usage:
    python data_gen.py --num 1000 --out data/train
"""

import argparse
import csv
import glob
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import ALPHABET, IMG_HEIGHT, IMG_WIDTH, MAX_TEXT_LEN, MIN_TEXT_LEN

# Common system font locations on Debian/Ubuntu images.
FONT_GLOBS = [
    "/usr/share/fonts/truetype/dejavu/*.ttf",
    "/usr/share/fonts/truetype/liberation/*.ttf",
    "/usr/share/fonts/truetype/freefont/*.ttf",
]


def find_fonts():
    """Return a list of usable .ttf font paths found on the system."""
    fonts = []
    for pattern in FONT_GLOBS:
        fonts.extend(glob.glob(pattern))
    # Drop bold/italic-only oddities is unnecessary; variety helps robustness.
    if not fonts:
        raise RuntimeError("No system .ttf fonts found; cannot render text.")
    return sorted(fonts)


def random_text():
    """Generate a random alphanumeric string within the configured length."""
    length = random.randint(MIN_TEXT_LEN, MAX_TEXT_LEN)
    return "".join(random.choice(ALPHABET) for _ in range(length))


def render_text(text, font_path):
    """Render ``text`` onto a white background, centred, as a PIL image."""
    # Render on a larger canvas first, then resize to the target geometry so
    # that long strings still fit regardless of the chosen font size.
    canvas_w, canvas_h = IMG_WIDTH * 2, IMG_HEIGHT * 2
    img = Image.new("L", (canvas_w, canvas_h), color=255)
    draw = ImageDraw.Draw(img)

    font_size = random.randint(28, 40)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except OSError:
        font = ImageFont.load_default()

    # Centre the text using its bounding box.
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = (canvas_w - text_w) // 2 - bbox[0]
    y = (canvas_h - text_h) // 2 - bbox[1]
    draw.text((x, y), text, fill=random.randint(0, 60), font=font)

    return img


def augment(pil_img):
    """Apply random light augmentations and return a numpy grayscale array."""
    img = np.array(pil_img, dtype=np.uint8)

    # Minor rotation (-5..+5 degrees) about the centre, white border fill.
    angle = random.uniform(-5, 5)
    h, w = img.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img = cv2.warpAffine(
        img, matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255
    )

    # Resize to final geometry.
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)

    # Slight Gaussian blur, applied sometimes.
    if random.random() < 0.5:
        k = random.choice([3, 3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)

    # Background / sensor noise, applied sometimes.
    if random.random() < 0.5:
        noise = np.random.normal(0, random.uniform(5, 18), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img


def generate(num_samples, out_dir):
    """Generate ``num_samples`` images into ``out_dir`` plus a labels.csv."""
    os.makedirs(out_dir, exist_ok=True)
    fonts = find_fonts()
    print(f"Found {len(fonts)} fonts. Generating {num_samples} samples -> {out_dir}")

    labels_path = os.path.join(out_dir, "labels.csv")
    with open(labels_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])

        for i in range(num_samples):
            text = random_text()
            font_path = random.choice(fonts)
            pil_img = render_text(text, font_path)
            img = augment(pil_img)

            filename = f"img_{i:05d}.png"
            cv2.imwrite(os.path.join(out_dir, filename), img)
            writer.writerow([filename, text])

            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{num_samples}")

    print(f"Done. Labels written to {labels_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic OCR data.")
    parser.add_argument("--num", type=int, default=1000, help="number of images")
    parser.add_argument("--out", type=str, default="data/train", help="output dir")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    generate(args.num, args.out)


if __name__ == "__main__":
    main()
