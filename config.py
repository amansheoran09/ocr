"""Shared configuration for the OCR pipeline.

Centralises the character set, image geometry and CTC helpers so that
data generation, training and inference all agree on the same contract.
A web backend can import `decode`, `IMG_HEIGHT`, `IMG_WIDTH` and
`NUM_CLASSES` directly from here.
"""

import string

# ----------------------------------------------------------------------------
# Image geometry
# ----------------------------------------------------------------------------
IMG_HEIGHT = 32
IMG_WIDTH = 128
IMG_CHANNELS = 1

# ----------------------------------------------------------------------------
# Character set
# ----------------------------------------------------------------------------
# Index 0 is reserved for the CTC "blank" token. Real characters start at 1.
ALPHABET = string.digits + string.ascii_uppercase + string.ascii_lowercase
BLANK_IDX = 0

# char -> index (1-based) and index -> char
CHAR_TO_IDX = {ch: i + 1 for i, ch in enumerate(ALPHABET)}
IDX_TO_CHAR = {i + 1: ch for i, ch in enumerate(ALPHABET)}

# Total classes = real characters + 1 blank token.
NUM_CLASSES = len(ALPHABET) + 1

# Text-length bounds for synthetic strings.
MIN_TEXT_LEN = 4
MAX_TEXT_LEN = 8


def encode(text):
    """Map a string to a list of integer class indices (1-based)."""
    return [CHAR_TO_IDX[ch] for ch in text]


def decode(indices):
    """Greedy CTC decode of a 1-D sequence of class indices.

    Collapses repeated symbols and removes the blank token, which is the
    standard best-path decoding for a CTC-trained model.
    """
    chars = []
    prev = None
    for idx in indices:
        idx = int(idx)
        if idx != prev and idx != BLANK_IDX:
            chars.append(IDX_TO_CHAR.get(idx, ""))
        prev = idx
    return "".join(chars)
