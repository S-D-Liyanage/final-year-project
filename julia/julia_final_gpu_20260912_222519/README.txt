JULIA FINAL GPU TRAINING v10 — THESIS-ALIGNED
============================================================
Run ID     : 20260912_222519
Wall time  : 28.58 min

HYPERPARAMETERS (matches thesis Table 3)
  Optimizer     : Adam
  Learning rate : 0.001 (constant)
  Batch size    : 64
  Epochs        : 50 (patience=15)
  Augmentation  : horizontal flip + small shift

RESULTS
  Actual epochs    : 45
  Early stopped    : true
  Best epoch       : 30
  Best val acc     : 57.12%
  TEST ACC         : 56.2%
  Test loss        : 1.1557
  Inference        : 0.4 ms/image
  Peak GPU mem     : 806.9 MiB

COMPARISON TO THESIS (Julia, Table 7)
  Thesis test accuracy  : 72.88%
  This run test accuracy: 56.2%
