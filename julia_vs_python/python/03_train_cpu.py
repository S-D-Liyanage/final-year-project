"""
03_train_cpu.py — Final model training on FER-2013 (Python + TensorFlow, CPU).

Mirrors 03_train_cpu.jl exactly:
- Train: 10,000 seeded subset of Training split
- Val:   2,000  seeded subset of PublicTest split
- Test:  full 3,589 PrivateTest split (final evaluation only)
- LR cosine 5e-4 → 1e-5, BS=32
- Up to 50 epochs, patience 10
- Best weights (by val_accuracy) restored before test
- Same augmentation: vertical flip (axis=1)

Output:
  results/python_cpu/{training.json, training_history.csv, environment.json}
"""

import os, json, time, csv, math, threading, platform, gc
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"]   = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"]   = "3"
os.environ["OMP_NUM_THREADS"]        = "4"
os.environ["TF_NUM_INTRAOP_THREADS"] = "4"
os.environ["TF_NUM_INTEROP_THREADS"] = "2"

import tensorflow as tf
from tensorflow.keras import layers, models
import psutil

# ---------- Paths ----------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT  = os.path.join(ROOT, "results", "python_cpu")
os.makedirs(OUT, exist_ok=True)

# ---------- Hyperparameters (must match Julia) ----------
LR_INIT   = 5e-4
LR_MIN    = 1e-5
BS        = 32
EPOCHS    = 50
PATIENCE  = 10
TRAIN_N   = 10000
VAL_N     = 2000
SEED      = 42
N_CLASSES = 7

print("Device: CPU")
print(f"TensorFlow: {tf.__version__}")
print(f"Config: LR={LR_INIT}→{LR_MIN} (cosine)  BS={BS}  EPOCHS≤{EPOCHS}  PATIENCE={PATIENCE}")
print(f"Subset: {TRAIN_N} train / {VAL_N} val / full test")

# ---------- Monitor thread ----------
class Monitor:
    def __init__(self, interval=0.5):
        self.p = psutil.Process(os.getpid())
        self.interval = interval
        self.peak_rss_mb  = 0.0
        self.peak_cpu_pct = 0.0
        self._stop = False
        self._t = None
    def _run(self):
        self.p.cpu_percent(interval=None)
        while not self._stop:
            try:
                self.peak_rss_mb  = max(self.peak_rss_mb,
                                        self.p.memory_info().rss / (1024.0*1024.0))
                self.peak_cpu_pct = max(self.peak_cpu_pct,
                                        self.p.cpu_percent(interval=None))
            except Exception:
                pass
            time.sleep(self.interval)
    def start(self):
        self._t = threading.Thread(target=self._run, daemon=True); self._t.start()
    def stop(self):
        self._stop = True
        if self._t: self._t.join(timeout=self.interval + 1)

# ==================================================================
# Main
# ==================================================================
def main():
    # ---------- Data ----------
    print("Loading data ...")
    X     = np.load(os.path.join(DATA, "X.npy"))
    y     = np.load(os.path.join(DATA, "y.npy"))
    usage = np.load(os.path.join(DATA, "usage.npy"), allow_pickle=True)

    tr_pool = np.where(usage == "Training")[0]
    va_pool = np.where(usage == "PublicTest")[0]
    te_idx  = np.where(usage == "PrivateTest")[0]

    rng = np.random.default_rng(SEED)
    tr_idx = tr_pool[rng.permutation(len(tr_pool))[:min(TRAIN_N, len(tr_pool))]]
    va_idx = va_pool[rng.permutation(len(va_pool))[:min(VAL_N,   len(va_pool))]]

    X_tr = X[tr_idx]; y_tr = y[tr_idx]
    X_va = X[va_idx]; y_va = y[va_idx]
    X_te = X[te_idx]; y_te = y[te_idx]
    print(f"  train: {X_tr.shape}  val: {X_va.shape}  test: {X_te.shape}")

    X_tr_c = tf.constant(X_tr); y_tr_c = tf.constant(y_tr)
    X_va_c = tf.constant(X_va); y_va_c = tf.constant(y_va)
    X_te_c = tf.constant(X_te); y_te_c = tf.constant(y_te)

    N_TRAIN = int(X_tr_c.shape[0])
    N_VAL   = int(X_va_c.shape[0])
    N_TEST  = int(X_te_c.shape[0])

    del X, y, usage, X_tr, y_tr, X_va, y_va, X_te, y_te
    gc.collect()

    # ---------- Model (logits, no softmax) ----------
    def build_model():
        return models.Sequential([
            layers.Input((48, 48, 1)),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(2),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(2),
            layers.Conv2D(128, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(N_CLASSES),   # logits
        ])

    loss_fn = tf.keras.losses.CategoricalCrossentropy(from_logits=True)

    # ---------- Augmentation (vertical flip axis=1) ----------
    def augment_batch(xb):
        n = tf.shape(xb)[0]
        mask = tf.random.uniform([n, 1, 1, 1], 0.0, 1.0) < 0.5
        return tf.where(mask, tf.reverse(xb, axis=[1]), xb)

    # ---------- Compiled train step ----------
    def make_train_step(model, optimizer):
        @tf.function(input_signature=[
            tf.TensorSpec([None, 48, 48, 1], tf.float32),
            tf.TensorSpec([None, N_CLASSES], tf.float32),
        ])
        def step(xb, yb):
            with tf.GradientTape() as tape:
                logits = model(xb, training=True)
                loss   = loss_fn(yb, logits)
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            nb = tf.cast(tf.shape(xb)[0], tf.float32)
            correct = tf.reduce_sum(tf.cast(
                tf.equal(tf.argmax(logits, axis=1), tf.argmax(yb, axis=1)),
                tf.int32))
            return loss * nb, correct
        return step

    # ---------- Cosine LR ----------
    def cosine_lr(epoch, max_epochs):
        return LR_MIN + 0.5 * (LR_INIT - LR_MIN) * (1.0 + math.cos(math.pi * epoch / max_epochs))

    # ---------- Setup ----------
    tf.random.set_seed(SEED)
    model = build_model()
    lr_var = tf.Variable(LR_INIT, trainable=False, dtype=tf.float32)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_var)
    train_step = make_train_step(model, optimizer)

    # Warm-up (not timed)
    _ = train_step(X_tr_c[:BS], y_tr_c[:BS])

    mon = Monitor(); mon.start()

    hist = {k: [] for k in ["loss","accuracy","val_loss","val_accuracy",
                            "epoch_time_s","lr","epochs_since_improve"]}

    best_val = 0.0
    best_epoch = 0
    best_weights = None
    epochs_since_improve = 0
    actual_epochs = 0

    print(f"\nTraining up to {EPOCHS} epochs (patience {PATIENCE}, cosine LR)")
    print("=" * 86)
    print(f"{'ep':<5} | {'t_loss':<8} {'t_acc%':<8} | {'v_loss':<8} {'v_acc%':<8} | "
          f"{'time_s':<8} | {'lr':<9} | {'pat':<4}")
    print("-" * 86)

    t_total = time.time()
    for ep in range(1, EPOCHS + 1):
        actual_epochs = ep

        lr_t = cosine_lr(ep, EPOCHS)
        lr_var.assign(lr_t)

        t_ep = time.time()
        perm = np.random.permutation(N_TRAIN)

        ep_loss_gpu    = tf.constant(0.0, dtype=tf.float32)
        ep_correct_gpu = tf.constant(0,   dtype=tf.int32)

        for i in range(0, N_TRAIN, BS):
            idx = perm[i:i+BS]
            xb = tf.gather(X_tr_c, idx)
            yb = tf.gather(y_tr_c, idx)
            xb = augment_batch(xb)
            l, c = train_step(xb, yb)
            ep_loss_gpu    += l
            ep_correct_gpu += c

        tl = float(ep_loss_gpu.numpy())    / N_TRAIN
        ta = float(ep_correct_gpu.numpy()) / N_TRAIN

        # Validation (training=False)
        vl_gpu = tf.constant(0.0, dtype=tf.float32)
        va_gpu = tf.constant(0,   dtype=tf.int32)
        for i in range(0, N_VAL, BS):
            xb = X_va_c[i:i+BS]; yb = y_va_c[i:i+BS]
            logits = model(xb, training=False)
            loss   = loss_fn(yb, logits)
            nb = tf.cast(tf.shape(xb)[0], tf.float32)
            vl_gpu += loss * nb
            va_gpu += tf.reduce_sum(tf.cast(
                tf.equal(tf.argmax(logits, axis=1), tf.argmax(yb, axis=1)),
                tf.int32))
        vl = float(vl_gpu.numpy()) / N_VAL
        va = float(va_gpu.numpy()) / N_VAL

        dt = time.time() - t_ep

        hist["loss"].append(tl); hist["accuracy"].append(ta)
        hist["val_loss"].append(vl); hist["val_accuracy"].append(va)
        hist["epoch_time_s"].append(dt); hist["lr"].append(lr_t)

        marker = ""
        if va > best_val:
            best_val = va
            best_epoch = ep
            best_weights = [w.numpy().copy() for w in model.weights]
            epochs_since_improve = 0
            marker = "  ← best"
        else:
            epochs_since_improve += 1
        hist["epochs_since_improve"].append(epochs_since_improve)

        print(f"{ep:<5d} | {tl:<8.4f} {ta*100:<8.2f} | {vl:<8.4f} {va*100:<8.2f} | "
              f"{dt:<8.1f} | {lr_t:<9.2e} | {epochs_since_improve:<4d}{marker}")

        if epochs_since_improve >= PATIENCE:
            print(f"\n→ Early stopping at epoch {ep}.")
            print(f"→ Best: epoch {best_epoch}, val acc {best_val*100:.2f}%")
            break

    total = time.time() - t_total
    mon.stop()

    print("=" * 86)
    print(f"Training done in {total/60:.1f} min ({actual_epochs} epochs). "
          f"Best val acc: {best_val*100:.2f}% at epoch {best_epoch}")

    # Restore best weights
    for w, saved in zip(model.weights, best_weights):
        w.assign(saved)

    # Evaluate on all splits
    def evaluate(X, Y, bs=BS):
        vl_sum = tf.constant(0.0, dtype=tf.float32)
        va_sum = tf.constant(0,   dtype=tf.int32)
        n = 0
        for i in range(0, int(X.shape[0]), bs):
            xb = X[i:i+bs]; yb = Y[i:i+bs]
            logits = model(xb, training=False)
            loss   = loss_fn(yb, logits)
            nb = int(xb.shape[0])
            vl_sum += loss * nb
            va_sum += tf.reduce_sum(tf.cast(
                tf.equal(tf.argmax(logits, axis=1), tf.argmax(yb, axis=1)),
                tf.int32))
            n += nb
        return float(vl_sum.numpy())/n, float(va_sum.numpy())/n

    _, ta_best      = evaluate(X_tr_c, y_tr_c)
    _, va_best      = evaluate(X_va_c, y_va_c)
    te_loss, te_acc = evaluate(X_te_c, y_te_c)

    print(f"\nFinal evaluation with best weights (epoch {best_epoch}):")
    print(f"  train acc = {ta_best*100:.2f}%")
    print(f"  val   acc = {va_best*100:.2f}%")
    print(f"  test  acc = {te_acc*100:.2f}%")

    # Per-class confusion
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for i in range(0, N_TEST, BS):
        xb = X_te_c[i:i+BS]; yb = y_te_c[i:i+BS]
        logits = model(xb, training=False)
        y_pred = tf.argmax(logits, axis=1).numpy()
        y_true = tf.argmax(yb,     axis=1).numpy()
        for k in range(len(y_pred)):
            cm[y_true[k], y_pred[k]] += 1

    class_names = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]
    per_class = {}
    print("\nPer-class test accuracy:")
    for i in range(N_CLASSES):
        acc = cm[i,i] / max(cm[i,:].sum(), 1)
        per_class[class_names[i]] = float(acc)
        print(f"  {class_names[i]:<9} {acc*100:6.2f}%  (n={cm[i,:].sum()})")

    # ---------- Save evidence ----------
    evidence = {
        "lang": "Python",
        "device": "CPU",
        "framework": f"TensorFlow {tf.__version__}",
        "config": {
            "lr_init": LR_INIT, "lr_min": LR_MIN,
            "lr_schedule": "cosine", "batch": BS,
            "max_epochs": EPOCHS, "patience": PATIENCE,
            "actual_epochs": actual_epochs,
            "omp_threads": 4,
        },
        "dataset": {
            "train": N_TRAIN, "val": N_VAL, "test": N_TEST,
            "name": "FER-2013", "split": "seeded subset of official Usage column",
        },
        "best_epoch":      best_epoch,
        "best_val_acc":    best_val,
        "final_train_acc": ta_best,
        "final_val_acc":   va_best,
        "final_test_acc":  te_acc,
        "final_test_loss": te_loss,
        "total_time_s":    total,
        "peak_rss_mb":     mon.peak_rss_mb,
        "peak_cpu_pct":    mon.peak_cpu_pct,
        "per_class_acc":   per_class,
        "confusion_matrix": cm.tolist(),
        "history":         hist,
    }
    with open(os.path.join(OUT, "training.json"), "w") as f:
        json.dump(evidence, f, indent=2)

    with open(os.path.join(OUT, "training_history.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch","train_loss","train_acc","val_loss","val_acc",
                    "lr","epoch_time_s","epochs_since_improve"])
        for i in range(actual_epochs):
            w.writerow([
                i+1,
                f"{hist['loss'][i]:.6f}",
                f"{hist['accuracy'][i]:.6f}",
                f"{hist['val_loss'][i]:.6f}",
                f"{hist['val_accuracy'][i]:.6f}",
                f"{hist['lr'][i]:.8f}",
                f"{hist['epoch_time_s'][i]:.3f}",
                f"{hist['epochs_since_improve'][i]:.0f}",
            ])

    with open(os.path.join(OUT, "environment.json"), "w") as f:
        json.dump({
            "lang": "Python", "device": "CPU",
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "platform": platform.platform(),
            "omp_threads": 4,
        }, f, indent=2)

    print(f"\nSaved to {OUT}/")
    for fname in sorted(os.listdir(OUT)):
        fpath = os.path.join(OUT, fname)
        print(f"  {fname:<30} {os.path.getsize(fpath)/1024:8.1f} KB")


if __name__ == "__main__":
    main()