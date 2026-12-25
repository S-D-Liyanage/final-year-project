# convert_py.py — run once
# Converts fer2013.csv into X.npy, y.npy, labels.csv for fast Python loading.
# Uses the same normalization (0..1) and one-hot encoding as the Julia side,
# so Python and Julia compare on identical data.

import os
import sys
import time
import numpy as np
import pandas as pd

# ==================================================================
# CONFIG
# ==================================================================
CSV_PATH = "fer2013.csv"

# ==================================================================
# HEADER
# ==================================================================
print("=" * 66)
print("CONVERTING FER-2013 CSV → NUMPY")
print("=" * 66)
print(f"Working directory: {os.getcwd()}")
print(f"CSV path         : {CSV_PATH}")
print()

# ==================================================================
# 1. CHECK INPUT FILE
# ==================================================================
if not os.path.exists(CSV_PATH):
    print(f"ERROR: {CSV_PATH} not found in {os.getcwd()}")
    print("Copy it from the Julia folder:")
    print("  cp ~/Project/projects/julia/fer2013.csv .")
    sys.exit(1)

size_mb = os.path.getsize(CSV_PATH) / 1e6
print(f"Found {CSV_PATH} ({size_mb:.1f} MB)")
print()

# ==================================================================
# 2. LOAD CSV
# ==================================================================
print("Reading CSV ...")
t0 = time.time()
df = pd.read_csv(CSV_PATH)
n = len(df)
print(f"  Rows    : {n}")
print(f"  Columns : {list(df.columns)}")
print(f"  Time    : {time.time() - t0:.1f}s")
print()

# Sanity check — required columns
for col in ["pixels", "emotion", "Usage"]:
    if col not in df.columns:
        print(f"ERROR: missing column '{col}' in CSV")
        sys.exit(1)

# ==================================================================
# 3. PARSE PIXELS → 48x48x1 ARRAYS, NORMALIZED TO [0,1]
# ==================================================================
print("Parsing pixels into 48×48×1 arrays ...")
print("  (this takes 3–5 minutes for 35,887 images)")

t0 = time.time()
X = np.zeros((n, 48, 48, 1), dtype=np.float32)

pixels_col = df["pixels"].values
for i, p in enumerate(pixels_col):
    X[i, :, :, 0] = np.fromstring(p, sep=" ").reshape(48, 48) / 255.0

    if (i + 1) % 5000 == 0:
        elapsed = time.time() - t0
        pct = (i + 1) / n * 100
        print(f"  processed {i+1:6d}/{n}  ({pct:5.1f}%)  elapsed {elapsed:5.1f}s")

print(f"  Done in {time.time() - t0:.1f}s")
print(f"  X shape: {X.shape}")
print(f"  X dtype: {X.dtype}")
print(f"  X range: [{X.min():.3f}, {X.max():.3f}]")
print()

# ==================================================================
# 4. ONE-HOT ENCODE LABELS
# ==================================================================
print("One-hot encoding emotion labels ...")
y = pd.get_dummies(df["emotion"]).values.astype(np.float32)
print(f"  y shape: {y.shape}")
print(f"  Classes: {y.shape[1]}")
print()

# ==================================================================
# 5. SAVE FILES
# ==================================================================
print("Saving ...")
np.save("X.npy", X)
print(f"  ✓ X.npy      ({X.nbytes/1e6:.1f} MB)")

np.save("y.npy", y)
print(f"  ✓ y.npy      ({y.nbytes/1e6:.1f} MB)")

df[["emotion", "Usage"]].to_csv("labels.csv", index=False)
print(f"  ✓ labels.csv ({os.path.getsize('labels.csv')/1e6:.1f} MB)")

print()

# ==================================================================
# 6. SUMMARY + VERIFICATION
# ==================================================================
print("=" * 66)
print("CONVERSION COMPLETE")
print("=" * 66)

# Count splits
usage_counts = df["Usage"].value_counts()
print("\nDataset split:")
for name, count in usage_counts.items():
    print(f"  {name:15s}: {count:6d}")

print("\nEmotion distribution:")
emotion_names = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
for i, name in enumerate(emotion_names):
    count = int(df["emotion"].eq(i).sum())
    print(f"  {name:10s}: {count:6d}")

# Quick round-trip verification
print("\nVerification (reloading saved files) ...")
X_check = np.load("X.npy", mmap_mode="r")
y_check = np.load("y.npy", mmap_mode="r")
labels_check = pd.read_csv("labels.csv")

assert X_check.shape == (n, 48, 48, 1), f"X shape mismatch: {X_check.shape}"
assert y_check.shape == (n, 7),          f"y shape mismatch: {y_check.shape}"
assert len(labels_check) == n,           f"labels row mismatch: {len(labels_check)}"
assert X_check[0].max() <= 1.0,          "Normalization failed (max > 1)"
assert X_check[0].min() >= 0.0,          "Normalization failed (min < 0)"

print("  ✓ X.npy shape and range OK")
print("  ✓ y.npy shape OK")
print("  ✓ labels.csv rows OK")
print()
print("Ready to run tuning_gpu.py and final_python_gpu.py")