# tuning_gpu.py
# Python GPU hyperparameter tuning for FER-2013.
# Add --replot to skip tuning and only regenerate plots from existing CSVs.

import os
import sys
import gc
import time
import json
import argparse
import subprocess
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"]   = "2"
os.environ["TF_GPU_ALLOCATOR"]       = "cuda_malloc_async"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

OUT_DIR       = "python_tuning_plots"
RESULTS_CSV   = "tuning_gpu_results.csv"
SUMMARY_CSV   = "tuning_gpu_summary.csv"
EVIDENCE_JSON = "tuning_gpu_evidence.json"
WORKER_PREFIX = "_worker_result_"

os.makedirs(OUT_DIR, exist_ok=True)
def p(fname): return os.path.join(OUT_DIR, fname)

LEARNING_RATES = [0.0005, 0.001, 0.005]
BATCH_SIZES    = [16, 32]
TUNE_EPOCHS    = 12
TRAIN_N        = 15000
VAL_N          = 1500

parser = argparse.ArgumentParser()
parser.add_argument("--worker", action="store_true")
parser.add_argument("--replot", action="store_true",
                    help="Skip tuning, regenerate plots from existing CSVs")
parser.add_argument("--lr",     type=float, default=None)
parser.add_argument("--bs",     type=int,   default=None)
parser.add_argument("--out",    type=str,   default=None)
args = parser.parse_args()

def load_subsets():
    for f in ["X.npy", "y.npy", "labels.csv"]:
        if not os.path.exists(f):
            raise FileNotFoundError(f"{f} not found. Run convert_py.py first.")
    X = np.load("X.npy", mmap_mode="r")
    y = np.load("y.npy", mmap_mode="r")
    labels_df = pd.read_csv("labels.csv")
    usage = labels_df["Usage"].values

    train_mask = usage == "Training"
    val_mask   = usage == "PublicTest"

    X_train_pool = np.array(X[train_mask]); y_train_pool = np.array(y[train_mask])
    X_val_pool   = np.array(X[val_mask]);   y_val_pool   = np.array(y[val_mask])

    rng = np.random.default_rng(42)
    train_idx = rng.permutation(len(X_train_pool))[:TRAIN_N]
    val_idx   = rng.permutation(len(X_val_pool))[:VAL_N]

    return (X_train_pool[train_idx], y_train_pool[train_idx],
            X_val_pool[val_idx],     y_val_pool[val_idx])

def build_model():
    return models.Sequential([
        layers.Input(shape=(48, 48, 1)),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(7, activation="softmax"),
    ])

# ==================================================================
# WORKER MODE
# ==================================================================
if args.worker:
    lr, bs, out_path = args.lr, args.bs, args.out
    print(f"\n[WORKER] LR={lr} | Batch={bs}")

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for g in gpus:
            try: tf.config.experimental.set_memory_growth(g, True)
            except Exception: pass

    X_train, y_train, X_val, y_val = load_subsets()
    tf.keras.backend.clear_session(); gc.collect()

    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])

    rows = []
    for epoch in range(1, TUNE_EPOCHS + 1):
        t0 = time.time()
        hist = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                         epochs=1, batch_size=bs, verbose=0, shuffle=True)
        et = time.time() - t0
        row = {"lr": lr, "batch": bs, "epoch": epoch,
               "train_loss": float(hist.history["loss"][0]),
               "train_acc":  float(hist.history["accuracy"][0]),
               "val_loss":   float(hist.history["val_loss"][0]),
               "val_acc":    float(hist.history["val_accuracy"][0]),
               "epoch_time_s": et}
        rows.append(row)
        print(f"  epoch {epoch:2d} | train={row['train_loss']:.4f} | "
              f"val={row['val_loss']:.4f} | acc={row['val_acc']*100:5.2f}% | {et:5.1f}s")

    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"[WORKER] Saved {out_path}")
    sys.exit(0)

# ==================================================================
# ORCHESTRATOR
# ==================================================================
gpus = tf.config.list_physical_devices("GPU")
print("=" * 66)
print("PYTHON GPU HYPERPARAMETER TUNING" + ("  (--replot mode)" if args.replot else ""))
print("=" * 66)
print("TensorFlow :", tf.__version__)
print("GPUs found :", gpus if gpus else "None")
if not args.replot:
    print("Strategy   : subprocess per config (clean GPU memory)")
print("=" * 66)

TUNING_TOTAL = 0.0

if not args.replot:
    configs = [(lr, bs) for lr in LEARNING_RATES for bs in BATCH_SIZES]
    print(f"\nGrid: {len(configs)} configs x {TUNE_EPOCHS} epochs = "
          f"{len(configs)*TUNE_EPOCHS} total epochs")
    print("=" * 66)

    TUNING_START = time.time()
    worker_files = []

    for i, (lr, bs) in enumerate(configs, 1):
        print(f"\n[{i}/{len(configs)}] Spawning worker for LR={lr} | Batch={bs}")
        worker_out = f"{WORKER_PREFIX}lr{lr}_bs{bs}.csv"
        if os.path.exists(worker_out): os.remove(worker_out)

        result = subprocess.run(
            [sys.executable, __file__, "--worker",
             "--lr", str(lr), "--bs", str(bs), "--out", worker_out],
            capture_output=True, text=True)

        if result.stdout: print(result.stdout.rstrip())
        if result.returncode != 0 or not os.path.exists(worker_out):
            print(f"  ⚠ Worker failed for LR={lr} Batch={bs}")
            if result.stderr: print("  stderr:", result.stderr.strip()[:500])
            continue
        worker_files.append(worker_out)

    TUNING_TOTAL = time.time() - TUNING_START

    if not worker_files:
        print("\nERROR: No successful configs. Aborting.")
        sys.exit(1)

    df = pd.concat([pd.read_csv(f) for f in worker_files], ignore_index=True)
    df = df.sort_values(["lr", "batch", "epoch"]).reset_index(drop=True)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"\n✓ Saved {RESULTS_CSV}  ({len(df)} rows)")

    for f in worker_files: os.remove(f)

    summary = (df.loc[df.groupby(["lr", "batch"])["val_acc"].idxmax()]
                 .loc[:, ["lr", "batch", "epoch", "val_acc", "epoch_time_s"]]
                 .rename(columns={"epoch": "best_epoch"}))
    summary["best_val_acc"] = (summary["val_acc"] * 100).round(2)

    mean_times = (df[df["epoch"] > 1]
                    .groupby(["lr", "batch"])["epoch_time_s"]
                    .mean().reset_index()
                    .rename(columns={"epoch_time_s": "mean_epoch_time_s"}))
    summary = summary.merge(mean_times, on=["lr", "batch"], how="left")
    summary = summary[["lr", "batch", "best_epoch", "best_val_acc", "mean_epoch_time_s"]]
    summary.to_csv(SUMMARY_CSV, index=False)
    print(f"✓ Saved {SUMMARY_CSV}")

    print("\n" + "=" * 66)
    print("TUNING SUMMARY")
    print("=" * 66)
    print(summary.to_string(index=False))

    best_row = summary.loc[summary["best_val_acc"].idxmax()]
    evidence = {
        "script": "tuning_gpu.py",
        "framework": f"TensorFlow {tf.__version__}",
        "gpu_name": gpus[0].name if gpus else "CPU",
        "device": "GPU" if gpus else "CPU",
        "isolation": "subprocess per config",
        "dataset": {"name": "FER-2013",
                    "train_subset": TRAIN_N, "val_subset": VAL_N},
        "hyperparameters": {"learning_rates": LEARNING_RATES,
                            "batch_sizes": BATCH_SIZES,
                            "tune_epochs": TUNE_EPOCHS},
        "best_config": {
            "lr": float(best_row["lr"]),
            "batch": int(best_row["batch"]),
            "best_epoch": int(best_row["best_epoch"]),
            "best_val_acc": float(best_row["best_val_acc"]),
            "mean_epoch_time_s": float(best_row["mean_epoch_time_s"]),
        },
        "timing": {"total_tuning_time_s": round(TUNING_TOTAL, 2),
                   "total_tuning_time_min": round(TUNING_TOTAL / 60, 2)},
        "results": df.to_dict(orient="records"),
    }
    with open(EVIDENCE_JSON, "w") as f:
        json.dump(evidence, f, indent=2)
    print(f"✓ Saved {EVIDENCE_JSON}")

# ==================================================================
# LOAD (either from just-run data or from disk in --replot mode)
# ==================================================================
if args.replot:
    print("\nLoading existing CSVs ...")
    if not os.path.exists(RESULTS_CSV):
        print(f"ERROR: {RESULTS_CSV} not found. Run without --replot first.")
        sys.exit(1)
    df = pd.read_csv(RESULTS_CSV)
    summary = pd.read_csv(SUMMARY_CSV)
    print(f"Loaded {len(df)} rows from {RESULTS_CSV}")

best_row = summary.loc[summary["best_val_acc"].idxmax()]
best_lr, best_bs = best_row["lr"], best_row["batch"]
best_group = df[(df["lr"] == best_lr) & (df["batch"] == best_bs)].sort_values("epoch")

# ==================================================================
# PLOTS
# ==================================================================
print("\n" + "=" * 66)
print("GENERATING PLOTS")
print("=" * 66)

config_keys = sorted(df.groupby(["lr", "batch"]).groups.keys())
palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
colors = {cfg: palette[i % len(palette)] for i, cfg in enumerate(config_keys)}
def cfg_label(lr, bs): return f"LR={lr}, B={bs}"

# --- 1. Validation Loss ---
fig, ax = plt.subplots(figsize=(10, 6))
for (lr, bs), g in df.groupby(["lr", "batch"]):
    g = g.sort_values("epoch")
    ax.plot(g["epoch"], g["val_loss"], marker="o", markersize=5, linewidth=2,
            color=colors[(lr, bs)], label=cfg_label(lr, bs))
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation Loss")
ax.set_title("Python (GPU) Tuning: Validation Loss", fontweight="bold")
ax.legend(fontsize=10); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(p("python_tuning_val_loss.png"), dpi=120); plt.close()
print("  ✓ python_tuning_val_loss.png")

# --- 2. Validation Accuracy ---
fig, ax = plt.subplots(figsize=(10, 6))
for (lr, bs), g in df.groupby(["lr", "batch"]):
    g = g.sort_values("epoch")
    ax.plot(g["epoch"], g["val_acc"] * 100, marker="s", markersize=5, linewidth=2,
            color=colors[(lr, bs)], label=cfg_label(lr, bs))
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation Accuracy (%)")
ax.set_title("Python (GPU) Tuning: Validation Accuracy", fontweight="bold")
ax.legend(fontsize=10); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(p("python_tuning_val_acc.png"), dpi=120); plt.close()
print("  ✓ python_tuning_val_acc.png")

# --- 3. Training Loss ---
fig, ax = plt.subplots(figsize=(10, 6))
for (lr, bs), g in df.groupby(["lr", "batch"]):
    g = g.sort_values("epoch")
    ax.plot(g["epoch"], g["train_loss"], marker="o", markersize=5, linewidth=2,
            color=colors[(lr, bs)], label=cfg_label(lr, bs))
ax.set_xlabel("Epoch"); ax.set_ylabel("Training Loss")
ax.set_title("Python (GPU) Tuning: Training Loss", fontweight="bold")
ax.legend(fontsize=10); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(p("python_tuning_train_loss.png"), dpi=120); plt.close()
print("  ✓ python_tuning_train_loss.png")

# --- 4. Best Config: Train vs Val  (FIXED) ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(best_group["epoch"], best_group["train_acc"] * 100,
        marker="o", markersize=5, linewidth=2, color="green", label="Train")
ax.plot(best_group["epoch"], best_group["val_acc"] * 100,
        marker="s", markersize=5, linewidth=2, color="orange", label="Validation")
ax.axhline(best_row["best_val_acc"], color="purple", linestyle="--", linewidth=2,
           label=f"Best val acc = {best_row['best_val_acc']:.2f}%")
ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)")
ax.set_title(f"Python Best Config: LR={best_lr}, Batch={int(best_bs)}", fontweight="bold")
ax.legend(fontsize=10); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(p("python_tuning_best_config.png"), dpi=120); plt.close()
print("  ✓ python_tuning_best_config.png")

# --- 5. Avg Epoch Time ---
mean_times_plot = (df[df["epoch"] > 1]
                     .groupby(["lr", "batch"])["epoch_time_s"].mean().reset_index()
                     .rename(columns={"epoch_time_s": "mean_epoch_time_s"}))
mean_times_plot["label"] = mean_times_plot.apply(
    lambda r: f"{r['lr']}\nB={int(r['batch'])}", axis=1)
mean_times_plot = mean_times_plot.sort_values(["lr", "batch"])

fig, ax = plt.subplots(figsize=(11, 6))
bars = ax.bar(mean_times_plot["label"], mean_times_plot["mean_epoch_time_s"],
              color="#1f9ed4", edgecolor="black", linewidth=1.2)
for bar, t in zip(bars, mean_times_plot["mean_epoch_time_s"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{t:.1f}s", ha="center", fontsize=10, fontweight="bold")
ax.set_xlabel("Configuration (LR / Batch)"); ax.set_ylabel("Seconds per Epoch")
ax.set_title("Python (GPU) Tuning: Average Epoch Time by Configuration", fontweight="bold")
ax.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(p("python_tuning_epoch_time.png"), dpi=120); plt.close()
print("  ✓ python_tuning_epoch_time.png")

# --- 6. Best Val Acc per Config ---
best_per_cfg = (df.loc[df.groupby(["lr", "batch"])["val_acc"].idxmax()]
                  .sort_values("val_acc", ascending=False))
best_per_cfg["label"] = best_per_cfg.apply(
    lambda r: f"{r['lr']}\nB={int(r['batch'])}", axis=1)
x_pos = np.arange(len(best_per_cfg))

fig, ax = plt.subplots(figsize=(11, 6))
bars = ax.bar(x_pos, best_per_cfg["val_acc"] * 100,
              color=[colors[(r["lr"], r["batch"])] for _, r in best_per_cfg.iterrows()],
              edgecolor="black", linewidth=1.2)
for bar, acc in zip(bars, best_per_cfg["val_acc"] * 100):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{acc:.2f}%", ha="center", fontsize=10, fontweight="bold")
ax.set_xticks(x_pos); ax.set_xticklabels(best_per_cfg["label"], fontsize=10)
ax.set_ylabel("Best Validation Accuracy (%)"); ax.set_xlabel("Configuration")
ax.set_title("Python (GPU) Tuning: Best Validation Accuracy per Configuration",
             fontweight="bold")
ax.set_ylim(0, max(best_per_cfg["val_acc"] * 100) * 1.15)
ax.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(p("python_tuning_best_acc.png"), dpi=120); plt.close()
print("  ✓ python_tuning_best_acc.png")

# --- 7. Dashboard  (FIXED) ---
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

for (lr, bs), g in df.groupby(["lr", "batch"]):
    g = g.sort_values("epoch")
    axes[0, 0].plot(g["epoch"], g["val_loss"], marker="o", markersize=4,
                    linewidth=1.8, color=colors[(lr, bs)], label=cfg_label(lr, bs))
axes[0, 0].set_title("Validation Loss", fontweight="bold")
axes[0, 0].set_xlabel("Epoch"); axes[0, 0].set_ylabel("Loss")
axes[0, 0].legend(fontsize=8); axes[0, 0].grid(alpha=0.3)

for (lr, bs), g in df.groupby(["lr", "batch"]):
    g = g.sort_values("epoch")
    axes[0, 1].plot(g["epoch"], g["val_acc"] * 100, marker="s", markersize=4,
                    linewidth=1.8, color=colors[(lr, bs)], label=cfg_label(lr, bs))
axes[0, 1].set_title("Validation Accuracy", fontweight="bold")
axes[0, 1].set_xlabel("Epoch"); axes[0, 1].set_ylabel("Accuracy (%)")
axes[0, 1].legend(fontsize=8); axes[0, 1].grid(alpha=0.3)

for (lr, bs), g in df.groupby(["lr", "batch"]):
    g = g.sort_values("epoch")
    axes[0, 2].plot(g["epoch"], g["train_loss"], marker="o", markersize=4,
                    linewidth=1.8, color=colors[(lr, bs)], label=cfg_label(lr, bs))
axes[0, 2].set_title("Training Loss", fontweight="bold")
axes[0, 2].set_xlabel("Epoch"); axes[0, 2].set_ylabel("Loss")
axes[0, 2].legend(fontsize=8); axes[0, 2].grid(alpha=0.3)

axes[1, 0].plot(best_group["epoch"], best_group["train_acc"] * 100,
                marker="o", markersize=4, linewidth=2, color="green", label="Train")
axes[1, 0].plot(best_group["epoch"], best_group["val_acc"] * 100,
                marker="s", markersize=4, linewidth=2, color="orange", label="Validation")
axes[1, 0].axhline(best_row["best_val_acc"], color="purple", linestyle="--",
                   linewidth=1.5, label=f"Best = {best_row['best_val_acc']:.2f}%")
axes[1, 0].set_title(f"Best Config (LR={best_lr}, B={int(best_bs)})", fontweight="bold")
axes[1, 0].set_xlabel("Epoch"); axes[1, 0].set_ylabel("Accuracy (%)")
axes[1, 0].legend(fontsize=9); axes[1, 0].grid(alpha=0.3)

axes[1, 1].bar(mean_times_plot["label"], mean_times_plot["mean_epoch_time_s"],
               color="#1f9ed4", edgecolor="black", linewidth=1)
axes[1, 1].set_title("Avg Epoch Time", fontweight="bold")
axes[1, 1].set_xlabel("LR / Batch"); axes[1, 1].set_ylabel("Seconds")
axes[1, 1].tick_params(axis="x", labelsize=8); axes[1, 1].grid(alpha=0.3, axis="y")

axes[1, 2].bar(x_pos, best_per_cfg["val_acc"] * 100,
               color=[colors[(r["lr"], r["batch"])] for _, r in best_per_cfg.iterrows()],
               edgecolor="black", linewidth=1)
for i, acc in enumerate(best_per_cfg["val_acc"] * 100):
    axes[1, 2].text(i, acc + 0.5, f"{acc:.1f}%", ha="center",
                    fontsize=8, fontweight="bold")
axes[1, 2].set_xticks(x_pos); axes[1, 2].set_xticklabels(best_per_cfg["label"], fontsize=8)
axes[1, 2].set_title("Best Val Acc per Config", fontweight="bold")
axes[1, 2].set_ylabel("Accuracy (%)"); axes[1, 2].grid(alpha=0.3, axis="y")

plt.suptitle("Python (TensorFlow) GPU Tuning — Complete Dashboard",
             fontsize=15, fontweight="bold", y=1.00)
plt.tight_layout()
plt.savefig(p("python_tuning_dashboard.png"), dpi=120, bbox_inches="tight")
plt.close()
print("  ✓ python_tuning_dashboard.png")

# ==================================================================
# FINAL REPORT
# ==================================================================
print("\n" + "=" * 66)
print("BEST GPU CONFIGURATION (Python)")
print("=" * 66)
print(f"  Learning rate : {best_row['lr']}")
print(f"  Batch size    : {int(best_row['batch'])}")
print(f"  Best val acc  : {best_row['best_val_acc']}%")
print(f"  Best epoch    : {int(best_row['best_epoch'])}")
print(f"  Mean epoch    : {best_row['mean_epoch_time_s']:.2f} s")
if not args.replot:
    print(f"  Total tuning  : {TUNING_TOTAL/60:.2f} min")
print("=" * 66)

print("\nFILES PRODUCED")
for f in [RESULTS_CSV, SUMMARY_CSV, EVIDENCE_JSON]:
    if os.path.exists(f):
        print(f"  {f:<40} {os.path.getsize(f)/1024:>8.1f} KB")
print(f"\nPlots in {OUT_DIR}/")
for f in sorted(os.listdir(OUT_DIR)):
    if f.endswith(".png"):
        print(f"  {f:<45} {os.path.getsize(p(f))/1024:>8.1f} KB")
print("=" * 66)
print("Done.")