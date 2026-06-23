# OCR Pipeline (CRNN + CTC)

An independent Optical Character Recognition pipeline built from scratch with
PyTorch. A CRNN (CNN + BiLSTM) is trained with CTC loss on synthetic
alphanumeric text images.

## Project structure

```
ocr/
├── config.py         # charset, image geometry, CTC encode/decode helpers
├── data_gen.py       # Phase 2: synthetic data generation -> data/train/
├── model.py          # Phase 3: CRNN (mini-VGG CNN + BiLSTM + linear head)
├── train.py          # Phase 4: training loop with torch.nn.CTCLoss
├── inference.py      # importable OCRPredictor for a web backend + CLI
├── requirements.txt
├── LOG.md            # tensor-shape documentation
└── data/train/       # generated images + labels.csv
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Phase 2 — generate 1000 synthetic samples
python data_gen.py --num 1000 --out data/train

# Phase 4 — train for 5 epochs
python train.py --epochs 5 --batch-size 32

# Inference (CLI)
python inference.py --weights crnn.pth --image data/train/img_00000.png
```

## Web backend integration

```python
from inference import OCRPredictor

predictor = OCRPredictor("crnn.pth")   # load once at startup
text = predictor.predict("image.png")  # call per request
```

`predict` also accepts a numpy array (grayscale or BGR), so a backend can pass
a decoded upload directly without touching disk.

## Model summary

- **CNN**: mini-VGG, 1-channel input, outputs a 512-d feature sequence along
  the image width.
- **RNN**: 2-layer bidirectional LSTM (hidden 256 per direction).
- **Head**: linear projection to `NUM_CLASSES = 63` (62 alphanumeric + 1 CTC
  blank).

See `LOG.md` for the exact tensor shapes flowing between the CNN, RNN and CTC
loss.
