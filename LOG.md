# OCR Pipeline — Development Log

## Overview

CRNN (CNN → BiLSTM → CTC) OCR pipeline trained on synthetic alphanumeric
images. This log documents the **working tensor shapes** that flow between the
CNN, the RNN and the CTC loss, which is the part that most commonly breaks.

Configuration (`config.py`):

| Constant      | Value | Notes                                            |
|---------------|-------|--------------------------------------------------|
| `IMG_HEIGHT`  | 32    | input image height                               |
| `IMG_WIDTH`   | 128   | input image width                                |
| `IMG_CHANNELS`| 1     | grayscale                                        |
| `ALPHABET`    | 62    | digits + upper + lower case                      |
| `NUM_CLASSES` | 63    | 62 characters + 1 CTC blank (index 0)            |
| text length   | 4–8   | random per sample                                |

---

## Tensor shapes (batch size `B`, time steps `T = 18`)

### 1. Input → CNN backbone (`model.CNNBackbone`)

```
input image            : (B, 1, 32, 128)        # (B, C, H, W)

after conv64  + pool2x2 : (B, 64, 16, 64)
after conv128 + pool2x2 : (B, 128, 8, 32)
after conv256·2 + pool  : (B, 256, 4, 17)        # pool stride (2,2), pad (0,1)
after conv512·2 + pool  : (B, 512, 2, 18)        # pool stride (2,1), pad (0,1)
after AdaptiveAvgPool   : (B, 512, 1, 18)        # collapse height to 1
squeeze(2)              : (B, 512, 18)           # (B, features, width=T)
```

The width axis (18) becomes the sequence/time dimension `T`. The third pool
halves both height **and** width (stride `(2,2)`); the fourth pools height only
(stride `(2,1)`). Keeping `T` modest (18 rather than 34) lowers the
blank-to-character ratio so CTC escapes the early "all-blank" collapse quickly.

### 2. CNN → RNN (`model.CRNN.forward`)

```
cnn output             : (B, 512, 18)
permute(2, 0, 1)       : (18, B, 512)            # (T, B, input_size)  time-major
BiLSTM output          : (18, B, 512)            # 2 * hidden(256), bidirectional
```

The permute to time-major `(T, B, F)` is required because the LSTM is created
with `batch_first=False`, matching what `CTCLoss` expects downstream.

### 3. RNN → CTC loss (`train.py`)

```
linear head logits      : (T=18, B, NUM_CLASSES=63)   # (T, B, C)
log_softmax(dim=2)       : (T=18, B, 63)              # log-probs for CTCLoss

targets                  : (sum(target_lengths),)      # 1-D concatenation
input_lengths            : (B,)  every value = 18      # full CNN sequence
target_lengths           : (B,)  true length of each label (4–8)
```

`torch.nn.CTCLoss(blank=0, zero_infinity=True)` consumes exactly:

| Argument        | Shape                     | Dtype |
|-----------------|---------------------------|-------|
| `log_probs`     | `(T, B, C)` = (18, B, 63)  | float |
| `targets`       | `(sum(lengths),)`         | long  |
| `input_lengths` | `(B,)`                    | long  |
| `target_lengths`| `(B,)`                    | long  |

**Key shape rules that make CTC work here**
- `log_probs` is **time-major** `(T, B, C)`, *not* batch-major.
- `targets` is a **flat 1-D tensor** (all labels concatenated), not padded.
- `input_lengths` are all `T = 18` because the CNN produces a fixed-width
  sequence; `T (18) ≥ 2·max_label_len−1 (15)`, satisfying the CTC constraint.
- Blank token is class index `0`; real characters are indices `1…62`.

### 4. Decoding (`config.decode`)

```
logits                  : (T, B, 63)
argmax(dim=2)           : (T, B)
per-sample sequence     : (T,)  -> greedy CTC: collapse repeats, drop blanks
```

---

## Training notes

### Phase 4 — shape verification

The training loop runs `torch.nn.CTCLoss` over the shapes above with **no
tensor-shape errors** — the CTC contract is correct. The default
`python train.py --epochs 5 --batch-size 32` completes a clean 5-epoch run.

### Sequence-length tuning (autonomous correction)

The first architecture produced `T = 34` (width unpooled). With label lengths
of only 4–8, that ~5:1 blank-to-character ratio kept the model stuck in the
classic CTC **all-blank** local minimum (loss flat ≈ 4.48, empty decodes). The
backbone's third pooling stage was changed from stride `(2,1)` to `(2,2)` to
halve the width, giving `T = 18` (~3:1 ratio) while still satisfying
`T ≥ 2·max_len−1`. With this change the model escapes the collapse and learns
to read the strings.

### Convergence run

To show the pipeline genuinely learns (not merely that the shapes are valid),
the model was trained for 40 epochs with the OneCycle schedule
(`python train.py --epochs 40 --batch-size 32 --lr 3e-3`):

| Epoch | avg loss | sample decode (gt → pred) |
|-------|----------|----------------------------|
| 1     | 10.64    | escaping warm-up           |
| 5     | 4.50     | blank-collapse region      |
| 10    | 4.29     | `bXoQ7Q99 → 5ww` (constant) |
| 20    | 3.94     | starts conditioning on input |
| 30    | 2.88     | `mlmEK → a1mEG`            |
| 38    | 2.38     | `w3ZQzQZ → w3ZOzQZ` (6/7)  |
| 40    | 2.36     | `iw8uf → aw8uY`            |

Final evaluation on 500 training images (`python evaluate.py --limit 500`):

```
Exact-match accuracy : 0.002
Char-level accuracy  : 0.333
   1lHF     -> 7lHY
   MsMc     -> AsMa
   EhKrnn3E -> XhNrnaEE
```

Char-level accuracy of ~33% (vs ~1.6% random for 62 classes) confirms the
CNN→BiLSTM→CTC pipeline learns to read the images end to end; partial strings
are frequently correct. Reaching high exact-match accuracy would need many more
epochs / more data than the "just 5 epochs" scope of Phase 4 — the point here
is that the wiring and the shape contract are correct and trainable.

### Phase 4 literal requirement

`python train.py --epochs 5 --batch-size 32` completes a full 5-epoch run with
**no tensor-shape errors** on the first attempt — the CTC shape contract above
(time-major `(T, B, C)` log-probs, flat concatenated targets, `input_lengths`
all equal to `T`, per-sample `target_lengths`) is correct.
