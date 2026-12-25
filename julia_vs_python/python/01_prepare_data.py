"""
01_prepare_data.py
Loads FER-2013, reshapes, normalizes, and splits using the official
Usage column (Training / PublicTest / PrivateTest).

Outputs:
  data/X.npy      (N, 48, 48, 1) float32, pixel values in [0, 1]
  data/y.npy      (N, 7)         float32, one-hot labels
  data/y_int.npy  (N,)           int64,   integer labels
  data/usage.npy  (N,)           strings, which split each row belongs to
"""
import os
import sys
import time
import numpy as np
import pandas as pd

# Paths relative to project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CSV  = os.path.join(DATA, "fer2013.csv")

if not os.path.exists(CSV):
    sys.exit(f"ERROR: {CSV} not found")

print(f"Reading {CSV}")
t0 = time.time()
df = pd.read_csv(CSV)
n = len(df)
print(f"  rows: {n}")

# --- parse pixels ---
print("Parsing pixels into 48x48x1 arrays ...")
X = np.zeros((n, 48, 48, 1), dtype=np.float32)
for i, p in enumerate(df["pixels"].values):
    X[i, :, :, 0] = np.fromstring(p, sep=" ").reshape(48, 48) / 255.0
    if (i + 1) % 5000 == 0:
        print(f"  {i+1}/{n}  ({time.time()-t0:.0f}s)")

# --- labels ---
y_int = df["emotion"].values.astype(np.int64)
y     = np.eye(7, dtype=np.float32)[y_int]
usage = df["Usage"].values  # strings: "Training", "PublicTest", "PrivateTest"

# --- save ---
print("Saving ...")
np.save(os.path.join(DATA, "X.npy"),      X)
np.save(os.path.join(DATA, "y.npy"),      y)
np.save(os.path.join(DATA, "y_int.npy"),  y_int)
np.save(os.path.join(DATA, "usage.npy"),  usage)

# --- report ---
print(f"\nShapes:")
print(f"  X      {X.shape}   dtype={X.dtype}")
print(f"  y      {y.shape}   dtype={y.dtype}")
print(f"  y_int  {y_int.shape}")
print(f"  usage  {usage.shape}")

print(f"\nSplit sizes (official FER-2013):")
for split in ("Training", "PublicTest", "PrivateTest"):
    cnt = (usage == split).sum()
    print(f"  {split:12s}: {cnt}")

print(f"\nClass distribution (training):")
names = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
tr = usage == "Training"
for i, name in enumerate(names):
    cnt = int((y_int[tr] == i).sum())
    print(f"  {name:10s}: {cnt}")

print(f"\nDone in {time.time()-t0:.0f}s")