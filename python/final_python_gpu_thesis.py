# final_python_gpu_thesis.py — v3
# Fixes: (1) gentle augmentation matching thesis, (2) cosine LR decay for smooth curves.

import os
import sys
import gc
import time
import json
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=UserWarning)

OUT_DIR = "python_thesis_results_v3"
os.makedirs(OUT_DIR, exist_ok=True)
def p(f): return os.path.join(OUT_DIR, f)

# ==================================================================
# CONFIG — thesis LR, gentle augmentation, cosine decay
# ==================================================================
LEARNING_RATE = 0.001
BATCH_SIZE    = 64
EPOCHS        = 50

print("=" * 66)
print("PYTHON — THESIS REPRODUCTION v3 (gentle aug + cosine LR)")
print("=" * 66)
print(f"LR={LEARNING_RATE} (cosine → 1e-5) | Batch={BATCH_SIZE} | Epochs={EPOCHS}")
print("=" * 66)

gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus if gpus else "None")
if gpus:
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass

# ==================================================================
# LOAD
# ==================================================================
print("\nLoading X.npy / y.npy / labels.csv ...")
for f in ["X.npy", "y.npy", "labels.csv"]:
    if not os.path.exists(f):
        raise FileNotFoundError(f"{f} not found. Run convert_py.py first.")

X = np.load("X.npy")
y = np.load("y.npy")
labels_df = pd.read_csv("labels.csv")
usage = labels_df["Usage"].values

train_mask = usage == "Training"
val_mask   = usage == "PublicTest"
test_mask  = usage == "PrivateTest"

X_train, y_train = X[train_mask], y[train_mask]
X_val,   y_val   = X[val_mask],   y[val_mask]
X_test,  y_test  = X[test_mask],  y[test_mask]

print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# ==================================================================
# MODEL — gentle augmentation + cosine LR
# ==================================================================
def build_model():
    return models.Sequential([
        layers.Input(shape=(48, 48, 1)),

        # Gentle augmentation (matches thesis: flips + small rotations + shifts)
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.02, fill_mode="constant", fill_value=0.0),      # ±7°
        layers.RandomTranslation(0.04, 0.04, fill_mode="constant", fill_value=0.0),  # ±2px

        # Thesis architecture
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

class EpochTime(callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None): self.t0 = time.time()
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        logs["epoch_time_s"] = time.time() - self.t0

def make_callbacks():
    return [
        callbacks.ModelCheckpoint(filepath=p("python_best.h5"),
                                   monitor="val_loss", save_best_only=True, verbose=0),
        EpochTime(),
    ]

# ==================================================================
# TRAIN (cosine LR + auto-fallback on OOM)
# ==================================================================
def run_training(batch_size):
    tf.keras.backend.clear_session()
    gc.collect()
    model = build_model()

    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LEARNING_RATE,
        decay_steps=EPOCHS * (len(X_train) // batch_size),
        alpha=0.01,
    )

    model.compile(optimizer=tf.keras.optimizers.Adam(lr_schedule),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    t_start = time.time()
    hist = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                     epochs=EPOCHS, batch_size=batch_size,
                     verbose=1, callbacks=make_callbacks())
    return model, hist, time.time() - t_start

actual_batch = BATCH_SIZE
try:
    model, history, total_train_time = run_training(BATCH_SIZE)
except tf.errors.ResourceExhaustedError:
    print(f"\n⚠ OOM at batch={BATCH_SIZE}. Falling back to batch=32 ...")
    actual_batch = 32
    tf.keras.backend.clear_session(); gc.collect()
    model, history, total_train_time = run_training(32)

actual_epochs = len(history.history["loss"])
best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
best_val_acc = float(max(history.history["val_accuracy"]))
print(f"\nBest epoch: {best_epoch} | Best val acc: {best_val_acc*100:.2f}%")

# ==================================================================
# TEST
# ==================================================================
test_loss, test_acc = model.evaluate(X_test, y_test, batch_size=actual_batch, verbose=0)
t0 = time.time()
_ = model.predict(X_test, batch_size=actual_batch, verbose=0)
inf_per_image_ms = (time.time() - t0) / len(X_test) * 1000

print(f"Test accuracy: {test_acc*100:.2f}%")
print(f"Inference    : {inf_per_image_ms:.2f} ms/image")

# ==================================================================
# CONFUSION MATRIX
# ==================================================================
y_pred_prob = model.predict(X_test, batch_size=actual_batch, verbose=0)
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_test, axis=1)

cm = confusion_matrix(y_true, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, zero_division=0)

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
pd.DataFrame({
    "emotion":   EMOTIONS,
    "precision": np.round(precision * 100, 2),
    "recall":    np.round(recall * 100, 2),
    "f1_score":  np.round(f1 * 100, 2),
}).to_csv(p("python_thesis_per_class_metrics.csv"), index=False)

# ==================================================================
# SUMMARY
# ==================================================================
pd.DataFrame({
    "metric": ["language", "device", "gpu_name",
               "learning_rate", "lr_schedule", "batch_size", "epochs_set", "actual_epochs",
               "train_images", "val_images", "test_images",
               "best_epoch", "best_val_accuracy",
               "test_accuracy", "test_loss",
               "total_train_time_min", "avg_epoch_time_s",
               "inference_ms_per_image", "total_parameters"],
    "value": ["Python (TensorFlow)", "GPU", "NVIDIA GeForce MX230",
              LEARNING_RATE, "cosine (1e-3 → 1e-5)", actual_batch, EPOCHS, actual_epochs,
              len(X_train), len(X_val), len(X_test),
              best_epoch, round(best_val_acc * 100, 2),
              round(test_acc * 100, 2), round(test_loss, 4),
              round(total_train_time / 60, 2),
              round(float(np.mean(history.history["epoch_time_s"])), 2),
              round(inf_per_image_ms, 2),
              model.count_params()],
}).to_csv(p("python_thesis_summary.csv"), index=False)

hist_df = pd.DataFrame(history.history)
hist_df.index = hist_df.index + 1
hist_df.to_csv(p("python_thesis_epoch_history.csv"))

# ==================================================================
# PLOTS
# ==================================================================
er = hist_df.index

plt.figure(figsize=(10, 6))
plt.plot(er, hist_df["loss"], marker="o", label="Train", markersize=4)
plt.plot(er, hist_df["val_loss"], marker="s", label="Val", markersize=4)
plt.axvline(best_epoch, color="green", linestyle="--", label=f"Best ({best_epoch})")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid(alpha=0.3)
plt.title("Python v3: Train vs Validation Loss", fontweight="bold")
plt.tight_layout(); plt.savefig(p("python_thesis_loss_curve.png"), dpi=120); plt.close()

plt.figure(figsize=(10, 6))
plt.plot(er, hist_df["accuracy"] * 100, marker="o", label="Train", markersize=4)
plt.plot(er, hist_df["val_accuracy"] * 100, marker="s", label="Val", markersize=4)
plt.axhline(test_acc * 100, color="purple", linestyle="--", label=f"Test {test_acc*100:.2f}%")
plt.axvline(best_epoch, color="green", linestyle="--", label=f"Best ({best_epoch})")
plt.xlabel("Epoch"); plt.ylabel("Accuracy (%)"); plt.legend(); plt.grid(alpha=0.3)
plt.title("Python v3: Train vs Validation Accuracy", fontweight="bold")
plt.tight_layout(); plt.savefig(p("python_thesis_accuracy_curve.png"), dpi=120); plt.close()

plt.figure(figsize=(8, 6.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=EMOTIONS, yticklabels=EMOTIONS)
plt.xlabel("Predicted"); plt.ylabel("True")
plt.title("Python v3: Confusion Matrix", fontweight="bold")
plt.tight_layout(); plt.savefig(p("python_thesis_confusion_matrix.png"), dpi=120); plt.close()

cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
plt.figure(figsize=(8, 6.5))
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="viridis", xticklabels=EMOTIONS, yticklabels=EMOTIONS)
plt.xlabel("Predicted"); plt.ylabel("True")
plt.title("Python v3: Normalized CM", fontweight="bold")
plt.tight_layout(); plt.savefig(p("python_thesis_confusion_matrix_normalized.png"), dpi=120); plt.close()

x = np.arange(len(EMOTIONS)); w = 0.25
plt.figure(figsize=(10, 5.5))
plt.bar(x - w, precision * 100, w, label="Precision")
plt.bar(x,     recall * 100,    w, label="Recall")
plt.bar(x + w, f1 * 100,        w, label="F1")
plt.xticks(x, EMOTIONS); plt.ylabel("Score (%)"); plt.ylim(0, 100)
plt.title("Python v3: Per-Class", fontweight="bold")
plt.legend(); plt.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(p("python_thesis_per_class.png"), dpi=120); plt.close()

plt.figure(figsize=(10, 6))
plt.plot(er, hist_df["epoch_time_s"], marker="s", linewidth=2, color="teal", markersize=4)
plt.xlabel("Epoch"); plt.ylabel("Seconds")
plt.title("Python v3: Epoch Time", fontweight="bold"); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(p("python_thesis_epoch_time.png"), dpi=120); plt.close()

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
axes[0,0].plot(er, hist_df["loss"], label="Train"); axes[0,0].plot(er, hist_df["val_loss"], label="Val")
axes[0,0].set_title("Loss"); axes[0,0].legend(); axes[0,0].grid(alpha=0.3)
axes[0,1].plot(er, hist_df["accuracy"]*100, label="Train"); axes[0,1].plot(er, hist_df["val_accuracy"]*100, label="Val")
axes[0,1].axhline(test_acc*100, color="purple", linestyle="--", label=f"Test {test_acc*100:.2f}%")
axes[0,1].set_title("Accuracy"); axes[0,1].legend(); axes[0,1].grid(alpha=0.3)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=axes[1,0])
axes[1,0].set_title("Confusion Matrix")
axes[1,1].bar(x - w, precision*100, w, label="Precision"); axes[1,1].bar(x, recall*100, w, label="Recall"); axes[1,1].bar(x + w, f1*100, w, label="F1")
axes[1,1].set_xticks(x); axes[1,1].set_xticklabels(EMOTIONS, rotation=45); axes[1,1].set_title("Per-Class"); axes[1,1].legend()
plt.suptitle(f"Python v3 — Test Acc {test_acc*100:.2f}%", fontsize=14, fontweight="bold")
plt.tight_layout(); plt.savefig(p("python_thesis_dashboard.png"), dpi=120, bbox_inches="tight"); plt.close()

# ==================================================================
# FINAL
# ==================================================================
print("\n" + "=" * 66)
print("PYTHON v3 RESULTS")
print("=" * 66)
print(f"Test accuracy      : {test_acc*100:.2f}%")
print(f"Best val accuracy  : {best_val_acc*100:.2f}% (epoch {best_epoch})")
print(f"Epochs trained     : {actual_epochs}")
print(f"Batch size used    : {actual_batch}")
print(f"Total training     : {total_train_time/60:.2f} min")
print(f"Avg epoch time     : {np.mean(history.history['epoch_time_s']):.2f} s")
print(f"Inference          : {inf_per_image_ms:.2f} ms/image")
print("=" * 66)
print(f"Outputs in {OUT_DIR}/")