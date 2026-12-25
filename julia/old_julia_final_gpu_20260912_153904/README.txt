JULIA FINAL GPU TRAINING v6.1 — EVIDENCE PACKAGE
============================================================
Run ID     : 20260912_153904
Started    : 2026-09-12T15:39:04.653
Ended      : 2026-09-12T16:13:42.054
Wall time  : 34.61 min

HYPERPARAMETERS
  Optimizer     : AdamW (decay=0.0001)
  Initial LR    : 0.001
  LR schedule   : cosine, 0.001 → 1e-6
  Batch size    : 32
  Epochs        : 50
  Augmentation  : flip + shift±4 + cutout

RESULTS
  Best epoch   : 49
  Best val acc : 56.28%
  TEST ACC     : 55.67%
  Test loss    : 1.17
  Inference    : 0.43 ms/image
  Peak GPU mem : 931.4 MiB
