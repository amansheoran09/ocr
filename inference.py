"""Phase 1/5: Inference module.

Exposes a small, import-friendly API so an external web backend can load the
trained CRNN once and call ``predict`` per request:

    from inference import OCRPredictor
    predictor = OCRPredictor("crnn.pth")
    text = predictor.predict("some_image.png")

Also runnable from the CLI:
    python inference.py --weights crnn.pth --image path/to/img.png
"""

import argparse

import cv2
import numpy as np
import torch

from config import IMG_HEIGHT, IMG_WIDTH, decode
from model import CRNN


class OCRPredictor:
    """Loads CRNN weights and recognises text from images or arrays."""

    def __init__(self, weights_path, device=None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = CRNN().to(self.device)
        state = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()

    def _preprocess(self, image):
        """Accept a path or a grayscale/BGR array -> (1, 1, H, W) tensor."""
        if isinstance(image, str):
            img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(image)
        else:
            img = image
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        img = img.astype(np.float32) / 255.0
        tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        return tensor.to(self.device)

    @torch.no_grad()
    def predict(self, image):
        """Return the greedy-decoded string for a single image."""
        tensor = self._preprocess(image)
        logits = self.model(tensor)                 # (T, 1, NUM_CLASSES)
        pred = logits.argmax(dim=2).squeeze(1)      # (T,)
        return decode(pred.tolist())


def main():
    parser = argparse.ArgumentParser(description="Run OCR inference.")
    parser.add_argument("--weights", type=str, default="crnn.pth")
    parser.add_argument("--image", type=str, required=True)
    args = parser.parse_args()

    predictor = OCRPredictor(args.weights)
    print(predictor.predict(args.image))


if __name__ == "__main__":
    main()
