JULIA FINAL GPU TRAINING v9 — EVIDENCE PACKAGE
============================================================
Run ID     : 20260912_214610
Wall time  : 22.89 min

HYPERPARAMETERS (from tuning_gpu.jl)
  Optimizer     : Adam
  Initial LR    : 0.0005  ← tuning winner
  LR schedule   : cosine, 0.0005 → 1e-6
  Batch size    : 32  ← tuning winner
  Epochs        : 50 (patience=10)
  Augmentation  : horizontal flip (p=0.5)

RESULTS
  Actual epochs    : 32
  Early stopped    : true
  Best epoch       : 22
  Best val acc     : 55.56%
  TEST ACC         : 54.42%
  Test loss        : 1.2087
  Inference        : 0.41 ms/image
  Peak GPU mem     : 817.9 MiB
