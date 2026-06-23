"""Phase 3: CRNN model architecture.

A CNN feature extractor (mini-VGG) collapses a 1-channel 32x128 image into a
sequence of feature vectors along the width axis. A BiLSTM models the sequence
and a linear layer projects to ``NUM_CLASSES`` (alphabet + CTC blank).

Tensor-shape contract (batch size B):
    input        : (B, 1, 32, 128)
    cnn output   : (B, 512, 1, 18)  -> squeezed to (B, 512, 18)
    rnn input    : (T=18, B, 512)
    rnn output   : (T=18, B, 512)        (2*hidden, bidirectional)
    logits       : (T=18, B, NUM_CLASSES)  (ready for CTCLoss after log_softmax)
"""

import torch
import torch.nn as nn

from config import BLANK_IDX, IMG_CHANNELS, NUM_CLASSES


class CNNBackbone(nn.Module):
    """Mini-VGG that maps (B, 1, 32, 128) -> (B, 512, 32) feature sequence."""

    def __init__(self, in_channels=IMG_CHANNELS):
        super().__init__()

        def conv_block(cin, cout, batch_norm=True):
            # BatchNorm on every conv block keeps activations well-scaled and
            # is the single biggest accelerator for CRNN/CTC convergence.
            layers = [nn.Conv2d(cin, cout, kernel_size=3, stride=1, padding=1)]
            if batch_norm:
                layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.ReLU(inplace=True))
            return layers

        self.features = nn.Sequential(
            # (B, 1, 32, 128)
            *conv_block(in_channels, 64),
            nn.MaxPool2d(2, 2),                       # -> (B, 64, 16, 64)
            *conv_block(64, 128),
            nn.MaxPool2d(2, 2),                       # -> (B, 128, 8, 32)
            *conv_block(128, 256),
            *conv_block(256, 256),
            # Halve both height and width here. Bringing the sequence length
            # down (T~18) keeps the blank-to-character ratio low enough for the
            # CTC model to escape the early "all-blank" collapse quickly.
            nn.MaxPool2d(kernel_size=2, stride=(2, 2), padding=(0, 1)),  # (B,256,4,17)
            *conv_block(256, 512),
            *conv_block(512, 512),
            # Pool height only (stride (2,1)) to preserve the width/sequence.
            nn.MaxPool2d(kernel_size=2, stride=(2, 1), padding=(0, 1)),  # (B,512,2,18)
        )
        # Collapse the remaining height to 1 while keeping the width axis,
        # making the backbone robust to small geometry changes.
        self.collapse = nn.AdaptiveAvgPool2d((1, None))

    def forward(self, x):
        x = self.features(x)            # (B, 512, H', W')
        x = self.collapse(x)            # (B, 512, 1, W')
        x = x.squeeze(2)                # (B, 512, W')
        return x


class CRNN(nn.Module):
    """CNN + BiLSTM + linear projection for CTC-based sequence recognition."""

    def __init__(self, num_classes=NUM_CLASSES, rnn_hidden=256, rnn_layers=2):
        super().__init__()
        self.cnn = CNNBackbone()
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=True,
            batch_first=False,
        )
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

        # CTC models tend to collapse to "predict blank everywhere" early in
        # training. Biasing the blank logit negative at init discourages that
        # local minimum so the model starts emitting characters sooner.
        nn.init.zeros_(self.fc.bias)
        self.fc.bias.data[BLANK_IDX] = -3.0

    def forward(self, x):
        # x: (B, 1, 32, 128)
        feats = self.cnn(x)             # (B, 512, T)
        feats = feats.permute(2, 0, 1)  # (T, B, 512) -> time-major for the RNN
        rnn_out, _ = self.rnn(feats)    # (T, B, 2*hidden)
        logits = self.fc(rnn_out)       # (T, B, num_classes)
        return logits


if __name__ == "__main__":
    # Quick shape sanity check.
    model = CRNN()
    dummy = torch.randn(4, IMG_CHANNELS, 32, 128)
    out = model(dummy)
    print("input :", tuple(dummy.shape))
    print("logits:", tuple(out.shape), "(T, B, NUM_CLASSES)")
    print("params:", sum(p.numel() for p in model.parameters()))
