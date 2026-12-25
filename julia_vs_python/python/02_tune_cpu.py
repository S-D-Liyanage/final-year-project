"""
02_tune_cpu.py — Python (TensorFlow) CPU tuning, matched to 02_tune_cpu.jl.

- 5,000 train / 1,000 val subset, seed 42
- LR [5e-4, 1e-3] × BS [32, 64], 5 epochs
- Manual training via tf.GradientTape, no model.fit
- Manual augmentation: vertical flip (axis=1) to match Julia
- Metrics accumulate on device, .numpy() at epoch end
- Background monitor thread
Output: results/python_cpu/{tuning.json, tuning_summary.csv, environment.json}
"""

import os, json, time, csv, threading, platform, gc
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"]  = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
os.environ["OMP_NUM_THREADS"]       = "4"
os.environ["TF_NUM_INTRAOP_THREADS"] = "4"
os.environ["TF_NUM_INTEROP_THREADS"] = "2"

import tensorflow as tf
from tensorflow.keras import layers, models
import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT  = os.path.join(ROOT, "results", "python_cpu")
os.makedirs(OUT, exist_ok=True)

# ---------- Config (MUST MATCH JULIA) ----------
LR_LIST = [5e-4, 1e-3]
BS_LIST = [32, 64]
EPOCHS  = 5
TRAIN_N = 5000
VAL_N   = 1000
SEED    = 42

print("Using CPU (TF threads: 4+2)")
print(f"TensorFlow: {tf.__version__}")

# ---------- Monitor ----------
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

# ---------- Data ----------
print("Loading data ...")
X = np.load(os.path.join(DATA, "X.npy"))
y = np.load(os.path.join(DATA, "y.npy"))
usage = np.load(os.path.join(DATA, "usage.npy"), allow_pickle=True)

X_tr_pool = X[usage == "Training"];    y_tr_pool = y[usage == "Training"]
X_va_pool = X[usage == "PublicTest"];  y_va_pool = y[usage == "PublicTest"]

rng = np.random.default_rng(SEED)
tr_perm = rng.permutation(len(X_tr_pool))[:TRAIN_N]
va_perm = rng.permutation(len(X_va_pool))[:VAL_N]

X_tr = X_tr_pool[tr_perm]; y_tr = y_tr_pool[tr_perm]
X_va = X_va_pool[va_perm]; y_va = y_va_pool[va_perm]
print(f"  train: {X_tr.shape}  val: {X_va.shape}")

X_tr_c = tf.constant(X_tr); y_tr_c = tf.constant(y_tr)
X_va_c = tf.constant(X_va); y_va_c = tf.constant(y_va)

N_TRAIN = int(X_tr_c.shape[0])
N_VAL   = int(X_va_c.shape[0])

del X, y, usage, X_tr_pool, y_tr_pool, X_va_pool, y_va_pool, X_tr, y_tr, X_va, y_va
gc.collect()

# ---------- Model ----------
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
        layers.Dense(7, activation="softmax"),
    ])

loss_fn = tf.keras.losses.CategoricalCrossentropy()

def augment_batch(xb):
    # vertical flip: reverse axis 1 (H), matches Julia reverse(xb, dims=1)
    n = tf.shape(xb)[0]
    mask = tf.random.uniform([n, 1, 1, 1], 0.0, 1.0) < 0.5
    return tf.where(mask, tf.reverse(xb, axis=[1]), xb)

def make_train_step(model, optimizer):
    @tf.function(input_signature=[
        tf.TensorSpec([None, 48, 48, 1], tf.float32),
        tf.TensorSpec([None, 7],          tf.float32),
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

def make_val_step(model):
    @tf.function(input_signature=[
        tf.TensorSpec([None, 48, 48, 1], tf.float32),
        tf.TensorSpec([None, 7],          tf.float32),
    ])
    def step(xb, yb):
        logits = model(xb, training=False)
        loss   = loss_fn(yb, logits)
        nb = tf.cast(tf.shape(xb)[0], tf.float32)
        correct = tf.reduce_sum(tf.cast(
            tf.equal(tf.argmax(logits, axis=1), tf.argmax(yb, axis=1)),
            tf.int32))
        return loss * nb, correct
    return step

# ---------- Grid ----------
GRID = [(lr, bs) for lr in LR_LIST for bs in BS_LIST]
print(f"\nGrid: {len(GRID)} configs × {EPOCHS} epochs  ({TRAIN_N} train / {VAL_N} val)")
for lr, bs in GRID:
    print(f"  LR={lr}  BS={bs}")

all_results = []

for ci, (lr, bs) in enumerate(GRID, 1):
    print(f"\n[{ci}/{len(GRID)}] LR={lr}  BS={bs}")
    tf.keras.backend.clear_session(); gc.collect()

    model = build_model()
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    train_step = make_train_step(model, optimizer)
    val_step   = make_val_step(model)

    _ = train_step(X_tr_c[:bs], y_tr_c[:bs])  # warm-up, not timed

    mon = Monitor(); mon.start()

    hist_loss=[]; hist_acc=[]; hist_vloss=[]; hist_vacc=[]; hist_time=[]
    best_val = 0.0; best_vl = 0.0; best_ep = 1

    t_total = time.time()
    for ep in range(1, EPOCHS + 1):
        t_ep = time.time()
        perm = np.random.permutation(N_TRAIN)

        ep_loss    = tf.constant(0.0, dtype=tf.float32)
        ep_correct = tf.constant(0,   dtype=tf.int32)

        for i in range(0, N_TRAIN, bs):
            idx = perm[i:i+bs]
            xb = tf.gather(X_tr_c, idx)
            yb = tf.gather(y_tr_c, idx)
            xb = augment_batch(xb)
            l, c = train_step(xb, yb)
            ep_loss    += l
            ep_correct += c

        tl = float(ep_loss.numpy())    / N_TRAIN
        ta = float(ep_correct.numpy()) / N_TRAIN

        vl_acc = tf.constant(0.0, dtype=tf.float32)
        va_acc = tf.constant(0,   dtype=tf.int32)
        for i in range(0, N_VAL, bs):
            xb = X_va_c[i:i+bs]; yb = y_va_c[i:i+bs]
            l, c = val_step(xb, yb)
            vl_acc += l; va_acc += c
        vl = float(vl_acc.numpy()) / N_VAL
        va = float(va_acc.numpy()) / N_VAL

        dt = time.time() - t_ep
        hist_loss.append(tl); hist_acc.append(ta)
        hist_vloss.append(vl); hist_vacc.append(va); hist_time.append(dt)

        if va > best_val: best_val = va; best_vl = vl; best_ep = ep

        print(f"  ep {ep} | tl={tl:.4f} ta={ta*100:.2f}% | "
              f"vl={vl:.4f} va={va*100:.2f}% | {dt:.1f}s")

    total = time.time() - t_total; mon.stop()

    all_results.append({
        "lang":"Python","device":"CPU","config_id":ci,
        "lr":float(lr),"batch":int(bs),"epochs":EPOCHS,
        "best_val_acc":best_val,"best_val_loss":best_vl,"best_epoch":best_ep,
        "final_train_acc":hist_acc[-1],"final_val_acc":hist_vacc[-1],
        "total_time_s":total,"avg_epoch_s":float(np.mean(hist_time)),
        "peak_rss_mb":mon.peak_rss_mb,"peak_cpu_pct":mon.peak_cpu_pct,
        "peak_gpu_mib":0.0,
        "history":{"loss":hist_loss,"accuracy":hist_acc,
                   "val_loss":hist_vloss,"val_accuracy":hist_vacc,
                   "epoch_time_s":hist_time},
    })
    print(f"  → best val={best_val*100:.2f}%  avg epoch={np.mean(hist_time):.1f}s  "
          f"RSS={mon.peak_rss_mb:.0f}MB  CPU={mon.peak_cpu_pct:.0f}%")

    del model, optimizer, train_step, val_step; gc.collect()

all_results.sort(key=lambda r: -r["best_val_acc"])

with open(os.path.join(OUT, "tuning.json"), "w") as f:
    json.dump(all_results, f, indent=2)

with open(os.path.join(OUT, "tuning_summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["lr","batch","best_val_acc","best_val_loss","best_epoch",
                "total_time_s","avg_epoch_s","peak_rss_mb","peak_cpu_pct","peak_gpu_mib"])
    for r in all_results:
        w.writerow([f"{r['lr']:.4g}", r["batch"],
                    f"{r['best_val_acc']:.4f}", f"{r['best_val_loss']:.4f}", r["best_epoch"],
                    f"{r['total_time_s']:.1f}", f"{r['avg_epoch_s']:.2f}",
                    f"{r['peak_rss_mb']:.1f}", f"{r['peak_cpu_pct']:.1f}", "0.0"])

with open(os.path.join(OUT, "environment.json"), "w") as f:
    json.dump({
        "lang":"Python","device":"CPU",
        "python":platform.python_version(),"tensorflow":tf.__version__,
        "platform":platform.platform(),"omp_threads":4,
    }, f, indent=2)

best = all_results[0]
print(f"\nBest config: LR={best['lr']}  BS={best['batch']}  val={best['best_val_acc']*100:.2f}%")
print(f"Saved to {OUT}/")