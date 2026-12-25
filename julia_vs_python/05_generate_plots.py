"""
05_generate_plots.py — generates all plots for the FER-2013 Julia vs Python thesis.

Reads: results/{python_gpu,julia_gpu,python_cpu,julia_cpu}/{tuning.json, training.json}
Writes: results/plots/{01_dataset, 02_architecture, ...}/  (organized by presentation section)
"""

import os, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
RES  = os.path.join(ROOT, "results")
PLOTS = os.path.join(RES, "plots")
DATA = os.path.join(ROOT, "data")

# ---------------- palette ----------------
PY_C = "#306998"
JL_C = "#9558B2"
GRID_ALPHA = 0.3
DPI = 130

def sec(name):
    p = os.path.join(PLOTS, name)
    os.makedirs(p, exist_ok=True)
    return p

def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {os.path.relpath(path, ROOT)}")

def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

# ---------------- load evidence ----------------
E = {
    "py_gpu_train": load_json(os.path.join(RES, "python_gpu", "training.json")),
    "jl_gpu_train": load_json(os.path.join(RES, "julia_gpu",  "training.json")),
    "py_cpu_train": load_json(os.path.join(RES, "python_cpu", "training.json")),
    "jl_cpu_train": load_json(os.path.join(RES, "julia_cpu",  "training.json")),
    "py_gpu_tune":  load_json(os.path.join(RES, "python_gpu", "tuning.json")),
    "jl_gpu_tune":  load_json(os.path.join(RES, "julia_gpu",  "tuning.json")),
    "py_cpu_tune":  load_json(os.path.join(RES, "python_cpu", "tuning.json")),
    "jl_cpu_tune":  load_json(os.path.join(RES, "julia_cpu",  "tuning.json")),
}

print("=" * 70)
print("EVIDENCE LOAD REPORT")
print("=" * 70)
for k, v in E.items():
    status = "OK" if v is not None else "MISSING"
    size = f"({len(v)} items)" if isinstance(v, list) else "(dict)"
    print(f"  {k:<16} {status:<10} {size}")
print("=" * 70)

# ==================================================================
# SECTION 1 — DATASET
# ==================================================================
def section_dataset():
    print("\n[Section 1] Dataset")
    out = sec("01_dataset")

    try:
        usage = np.load(os.path.join(DATA, "usage.npy"), allow_pickle=True)
        y_int = np.load(os.path.join(DATA, "y_int.npy"))
    except Exception as e:
        print(f"  skip: {e}")
        return

    class_names = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]
    splits = ["Training", "PublicTest", "PrivateTest"]
    counts = {s: [np.sum((usage == s) & (y_int == i)) for i in range(7)] for s in splits}

    x = np.arange(7); w = 0.27
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = ["#306998", "#9558B2", "#3CB371"]
    for i, s in enumerate(splits):
        bars = ax.bar(x + (i-1)*w, counts[s], w, label=s, color=colors[i], edgecolor="black")
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+30,
                    str(int(b.get_height())), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.set_ylabel("Image count")
    ax.set_title("FER-2013 Class Distribution by Split", fontweight="bold")
    ax.legend(); ax.grid(alpha=GRID_ALPHA, axis="y")
    save(fig, os.path.join(out, "class_distribution.png"))

    try:
        X = np.load(os.path.join(DATA, "X.npy"))
        fig, axes = plt.subplots(7, 5, figsize=(10, 13))
        for c in range(7):
            idxs = np.where(y_int == c)[0][:5]
            for j, idx in enumerate(idxs):
                axes[c, j].imshow(X[idx, :, :, 0], cmap="gray")
                axes[c, j].axis("off")
                if j == 0:
                    axes[c, j].set_ylabel(class_names[c], fontsize=11, fontweight="bold")
        plt.suptitle("FER-2013 Sample Images (5 per class)", fontweight="bold", fontsize=14)
        save(fig, os.path.join(out, "sample_images.png"))
    except Exception as e:
        print(f"  sample images skipped: {e}")

    fig, ax = plt.subplots(figsize=(10, 5)); ax.axis("off")
    info = [
        ("Dataset", "FER-2013 (Facial Expression Recognition 2013)"),
        ("Total images", "35,887 grayscale, 48×48 px"),
        ("Training", "28,709 (80%)"),
        ("Validation (PublicTest)", "3,589 (10%)"),
        ("Test (PrivateTest)", "3,589 (10%) — untouched until final eval"),
        ("Classes", "7 (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)"),
        ("Imbalance", "Happy (7,215) / Disgust (436) = 16.5× ratio"),
        ("Source", "Goodfellow et al., ICONIP 2013"),
    ]
    y = 0.95
    for k, v in info:
        ax.text(0.02, y, k+":", fontsize=12, fontweight="bold", color=PY_C)
        ax.text(0.32, y, v, fontsize=12)
        y -= 0.11
    ax.set_title("Dataset Specification", fontweight="bold", fontsize=14)
    save(fig, os.path.join(out, "dataset_info_card.png"))

# ==================================================================
# SECTION 2 — ARCHITECTURE
# ==================================================================
def section_architecture():
    print("\n[Section 2] Architecture")
    out = sec("02_architecture")

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis("off"); ax.set_xlim(0, 14); ax.set_ylim(0, 8)

    layers = [
        ("Input\n48×48×1",     1.0, "#e8e8e8"),
        ("Conv2D 3×3\n32\nReLU",  2.4, "#d4e4f7"),
        ("MaxPool\n2×2",        3.6, "#c2d9f0"),
        ("Conv2D 3×3\n64\nReLU",  5.0, "#d4e4f7"),
        ("MaxPool\n2×2",        6.2, "#c2d9f0"),
        ("Conv2D 3×3\n128\nReLU", 7.6, "#d4e4f7"),
        ("BatchNorm\n128",      8.8, "#b8c9e8"),
        ("MaxPool\n2×2",        10.0, "#c2d9f0"),
        ("Flatten\n4608",       11.2, "#f5d8a8"),
        ("Dense 256\nReLU\nDropout 0.5", 12.4, "#f5d8a8"),
        ("Dense 7\n(logits)",   13.5, "#f0c8d8"),
    ]

    for i, (label, x, col) in enumerate(layers):
        box = FancyBboxPatch((x-0.55, 3.2), 1.1, 1.6,
                             boxstyle="round,pad=0.05",
                             edgecolor="black", facecolor=col, linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, 4.0, label, ha="center", va="center", fontsize=9, fontweight="bold")
        if i < len(layers)-1:
            ax.add_patch(FancyArrowPatch((x+0.55, 4.0), (layers[i+1][1]-0.55, 4.0),
                                         arrowstyle="->", mutation_scale=15, color="gray"))

    ax.text(7, 6.2, "Lightweight CNN Architecture (Identical in Python & Julia)",
            ha="center", fontsize=14, fontweight="bold")
    ax.text(7, 2.2, "Total params: ~1.23 M    |    Input → Output: 48×48×1 → 7 logits    |    Loss: categorical cross-entropy from logits",
            ha="center", fontsize=10, style="italic", color="#444")
    save(fig, os.path.join(out, "cnn_architecture.png"))

# ==================================================================
# SECTION 3/4 — TUNING
# ==================================================================
def section_tuning(dev, py_key, jl_key, folder):
    print(f"\n[{folder}] Tuning ({dev})")
    out = sec(folder)
    py = E.get(py_key)
    jl = E.get(jl_key)

    if not py and not jl:
        print("  skip — no tuning data")
        return

    def norm(d):
        if d is None: return []
        if isinstance(d, list): return d
        if isinstance(d, dict) and "configs" in d: return d["configs"]
        if isinstance(d, dict) and "results" in d: return d["results"]
        return [d]

    py = norm(py); jl = norm(jl)

    def cfg_label(r):
        return f"LR={r.get('lr')}\nBS={r.get('batch')}"

    fig, ax = plt.subplots(figsize=(11, 5))
    for r in py:
        h = r.get("history", {})
        if not h or "val_accuracy" not in h: continue
        ax.plot(range(1, len(h["val_accuracy"])+1), [v*100 for v in h["val_accuracy"]],
                marker="o", markersize=4, lw=1.8, color=PY_C, alpha=0.7,
                label=f"PY {cfg_label(r)}")
    for r in jl:
        h = r.get("history", {})
        if not h or "val_accuracy" not in h: continue
        ax.plot(range(1, len(h["val_accuracy"])+1), [v*100 for v in h["val_accuracy"]],
                marker="s", markersize=4, lw=1.8, color=JL_C, alpha=0.7,
                label=f"JL {cfg_label(r)}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Val accuracy (%)")
    ax.set_title(f"{dev} Tuning — Validation Accuracy", fontweight="bold")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=GRID_ALPHA)
    save(fig, os.path.join(out, "val_accuracy_curves.png"))

    fig, ax = plt.subplots(figsize=(11, 5))
    for r in py:
        h = r.get("history", {})
        if not h or "val_loss" not in h: continue
        ax.plot(range(1, len(h["val_loss"])+1), h["val_loss"],
                marker="o", markersize=4, lw=1.8, color=PY_C, alpha=0.7,
                label=f"PY {cfg_label(r)}")
    for r in jl:
        h = r.get("history", {})
        if not h or "val_loss" not in h: continue
        ax.plot(range(1, len(h["val_loss"])+1), h["val_loss"],
                marker="s", markersize=4, lw=1.8, color=JL_C, alpha=0.7,
                label=f"JL {cfg_label(r)}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Val loss")
    ax.set_title(f"{dev} Tuning — Validation Loss", fontweight="bold")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=GRID_ALPHA)
    save(fig, os.path.join(out, "val_loss_curves.png"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, data, col, label in [(axes[0], py, PY_C, "Python (TF)"),
                                 (axes[1], jl, JL_C, "Julia (Flux)")]:
        if not data: continue
        labels = [f"{r.get('lr')}\nBS={r.get('batch')}" for r in data]
        vals = [r.get("best_val_acc", 0)*100 for r in data]
        order = np.argsort(vals)[::-1]
        labels = [labels[i] for i in order]
        vals = [vals[i] for i in order]
        bars = ax.bar(range(len(vals)), vals, color=col, edgecolor="black")
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v+0.5, f"{v:.2f}%",
                    ha="center", fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Best val accuracy (%)")
        ax.set_title(f"{label} — Best Val Acc", fontweight="bold")
        ax.grid(alpha=GRID_ALPHA, axis="y")
    plt.suptitle(f"{dev} Tuning — Best Configuration per Framework", fontweight="bold", fontsize=13)
    save(fig, os.path.join(out, "best_val_acc_bars.png"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, data, col, label in [(axes[0], py, PY_C, "Python (TF)"),
                                 (axes[1], jl, JL_C, "Julia (Flux)")]:
        if not data: continue
        labels = [f"{r.get('lr')}\nBS={r.get('batch')}" for r in data]
        vals = [r.get("avg_epoch_s", 0) for r in data]
        bars = ax.bar(range(len(vals)), vals, color=col, edgecolor="black")
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v+0.3, f"{v:.1f}s",
                    ha="center", fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Avg epoch time (s)")
        ax.set_title(f"{label}", fontweight="bold"); ax.grid(alpha=GRID_ALPHA, axis="y")
    plt.suptitle(f"{dev} Tuning — Average Epoch Time", fontweight="bold", fontsize=13)
    save(fig, os.path.join(out, "epoch_time_bars.png"))

# ==================================================================
# SECTION 5/6 — FINAL TRAINING
# ==================================================================
def section_training(dev, py_key, jl_key, folder):
    print(f"\n[{folder}] Training ({dev})")
    out = sec(folder)
    py = E.get(py_key)
    jl = E.get(jl_key)

    def get_hist(e):
        if e is None: return None
        return e.get("history")

    py_h = get_hist(py); jl_h = get_hist(jl)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, h, col, lbl in [(axes[0], py_h, PY_C, "Python"), (axes[1], jl_h, JL_C, "Julia")]:
        if h is None: continue
        ep = range(1, len(h["loss"])+1)
        ax.plot(ep, h["loss"], marker="o", ms=3, lw=1.8, color=col, label="Train")
        ax.plot(ep, h["val_loss"], marker="s", ms=3, lw=1.8, color="orange", label="Val")
        if "val_accuracy" in h:
            best_ep = int(np.argmax(h["val_accuracy"])) + 1
            ax.axvline(best_ep, color="purple", ls="--", lw=1.5,
                       label=f"Best epoch = {best_ep}")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.set_title(f"{lbl} — Loss", fontweight="bold")
        ax.legend(); ax.grid(alpha=GRID_ALPHA)
    plt.suptitle(f"{dev} Final Training — Loss Curves", fontweight="bold", fontsize=13)
    save(fig, os.path.join(out, "loss_curves.png"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, h, col, lbl in [(axes[0], py_h, PY_C, "Python"), (axes[1], jl_h, JL_C, "Julia")]:
        if h is None: continue
        ep = range(1, len(h["accuracy"])+1)
        ax.plot(ep, [v*100 for v in h["accuracy"]], marker="o", ms=3, lw=1.8,
                color="green", label="Train")
        ax.plot(ep, [v*100 for v in h["val_accuracy"]], marker="s", ms=3, lw=1.8,
                color="orange", label="Val")
        best_ep = int(np.argmax(h["val_accuracy"])) + 1
        ax.axvline(best_ep, color="purple", ls="--", lw=1.5, label=f"Best epoch = {best_ep}")
        best_val = max(h["val_accuracy"])*100
        ax.axhline(best_val, color="red", ls=":", lw=1.2, label=f"Best val = {best_val:.2f}%")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"{lbl} — Accuracy", fontweight="bold")
        ax.legend(fontsize=9); ax.grid(alpha=GRID_ALPHA)
    plt.suptitle(f"{dev} Final Training — Accuracy Curves", fontweight="bold", fontsize=13)
    save(fig, os.path.join(out, "accuracy_curves.png"))

    fig, ax = plt.subplots(figsize=(11, 5))
    if py_h and "epoch_time_s" in py_h:
        ep = range(1, len(py_h["epoch_time_s"])+1)
        ax.plot(ep, py_h["epoch_time_s"], marker="o", ms=3, lw=1.6,
                color=PY_C, label="Python")
    if jl_h and "epoch_time_s" in jl_h:
        ep = range(1, len(jl_h["epoch_time_s"])+1)
        ax.plot(ep, jl_h["epoch_time_s"], marker="s", ms=3, lw=1.6,
                color=JL_C, label="Julia")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Seconds")
    ax.set_title(f"{dev} — Per-Epoch Training Time", fontweight="bold")
    ax.legend(); ax.grid(alpha=GRID_ALPHA)
    save(fig, os.path.join(out, "epoch_time_curve.png"))

    fig, ax = plt.subplots(figsize=(9, 4))
    if py_h and "lr" in py_h:
        ax.plot(range(1, len(py_h["lr"])+1), py_h["lr"], lw=2, color=PY_C, label="Python")
    if jl_h and "lr" in jl_h:
        ax.plot(range(1, len(jl_h["lr"])+1), jl_h["lr"], lw=2, color=JL_C, label="Julia")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Learning rate")
    ax.set_title(f"{dev} — LR Schedule (cosine 5e-4 → 1e-5)", fontweight="bold")
    ax.legend(); ax.grid(alpha=GRID_ALPHA); ax.ticklabel_format(style="sci", axis="y")
    save(fig, os.path.join(out, "lr_schedule.png"))

    fig, ax = plt.subplots(figsize=(10, 5)); ax.axis("off")
    rows = []
    for h, lbl in [(py, "Python"), (jl, "Julia")]:
        if h is None: continue
        rows.append([
            lbl,
            f"{h.get('best_epoch','?')}",
            f"{h.get('best_val_acc',0)*100:.2f}%",
            f"{h.get('final_test_acc',0)*100:.2f}%",
            f"{h.get('total_time_s',0)/60:.1f} min",
            f"{h.get('peak_rss_mb',0):.0f} MB",
            f"{h.get('peak_gpu_mib',0):.0f} MiB" if dev=="GPU" else "—",
        ])
    headers = ["Framework","Best epoch","Best val","Test acc","Total time","Peak RSS","Peak GPU"]
    table = ax.table(cellText=rows, colLabels=headers, loc="center",
                     cellLoc="center", colColours=[PY_C]*len(headers))
    table.auto_set_font_size(False); table.set_fontsize(11); table.scale(1, 2)
    for (r,c), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(color="white", fontweight="bold")
    ax.set_title(f"{dev} Final Training — Summary", fontweight="bold", fontsize=14, pad=20)
    save(fig, os.path.join(out, "training_summary_card.png"))

# ==================================================================
# SECTION 7 — CROSS-LANGUAGE COMPARISON
# ==================================================================
def section_comparison():
    print("\n[Section 7] Cross-language comparison")
    out = sec("07_comparison")

    runs = [
        ("Python GPU", E.get("py_gpu_train"), PY_C),
        ("Julia GPU",  E.get("jl_gpu_train"), JL_C),
        ("Python CPU", E.get("py_cpu_train"), PY_C),
        ("Julia CPU",  E.get("jl_cpu_train"), JL_C),
    ]
    runs = [(n, d, c) for n, d, c in runs if d is not None]

    fig, ax = plt.subplots(figsize=(10, 5))
    names = [r[0] for r in runs]
    vals  = [r[1].get("final_test_acc", 0)*100 for r in runs]
    cols  = [r[2] for r in runs]
    bars = ax.bar(names, vals, color=cols, edgecolor="black")
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.5, f"{v:.2f}%", ha="center",
                fontsize=11, fontweight="bold")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Final Test Accuracy — Python vs Julia", fontweight="bold")
    ax.grid(alpha=GRID_ALPHA, axis="y")
    save(fig, os.path.join(out, "test_accuracy_bar.png"))

    fig, ax = plt.subplots(figsize=(10, 5))
    vals = [r[1].get("total_time_s", 0)/60 for r in runs]
    bars = ax.bar(names, vals, color=cols, edgecolor="black")
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.5, f"{v:.1f} min", ha="center",
                fontsize=11, fontweight="bold")
    ax.set_ylabel("Total training time (minutes)")
    ax.set_title("Training Time — Python vs Julia", fontweight="bold")
    ax.grid(alpha=GRID_ALPHA, axis="y")
    save(fig, os.path.join(out, "training_time_bar.png"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    gpu_mib = [r[1].get("peak_gpu_mib", 0) for r in runs]
    rss_mb  = [r[1].get("peak_rss_mb", 0) for r in runs]
    for ax, vals, title, ylabel in [
        (axes[0], gpu_mib, "Peak GPU Memory (MiB)", "MiB"),
        (axes[1], rss_mb, "Peak System RAM (MB)", "MB")]:
        bars = ax.bar(names, vals, color=cols, edgecolor="black")
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x()+b.get_width()/2, v+max(vals)*0.02, f"{v:.0f}",
                        ha="center", fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel); ax.set_title(title, fontweight="bold")
        ax.grid(alpha=GRID_ALPHA, axis="y")
        ax.tick_params(axis="x", rotation=15)
    plt.suptitle("Memory Footprint — Python vs Julia", fontweight="bold", fontsize=13)
    save(fig, os.path.join(out, "memory_bars.png"))

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(runs)); w = 0.27
    train_acc = [r[1].get("final_train_acc", 0)*100 for r in runs]
    val_acc   = [r[1].get("final_val_acc", 0)*100 for r in runs]
    test_acc  = [r[1].get("final_test_acc", 0)*100 for r in runs]
    ax.bar(x-w, train_acc, w, label="Train", color="#3CB371", edgecolor="black")
    ax.bar(x,   val_acc,   w, label="Val",   color="orange",  edgecolor="black")
    ax.bar(x+w, test_acc,  w, label="Test",  color="crimson", edgecolor="black")
    for xi, (a,b,c) in enumerate(zip(train_acc, val_acc, test_acc)):
        for dx, v in [(-w, a), (0, b), (w, c)]:
            ax.text(xi+dx, v+0.5, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Train / Val / Test Accuracy per Run", fontweight="bold")
    ax.legend(); ax.grid(alpha=GRID_ALPHA, axis="y")
    save(fig, os.path.join(out, "acc_train_val_test.png"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    classes = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]
    for ax, dev, key_py, key_jl in [
        (axes[0], "GPU", "py_gpu_train", "jl_gpu_train"),
        (axes[1], "CPU", "py_cpu_train", "jl_cpu_train")]:
        p = E.get(key_py); j = E.get(key_jl)
        if not p and not j:
            ax.axis("off"); continue
        py_pc = (p or {}).get("per_class_acc", {})
        jl_pc = (j or {}).get("per_class_acc", {})
        y_py = [py_pc.get(c, 0)*100 for c in classes]
        y_jl = [jl_pc.get(c, 0)*100 for c in classes]
        x = np.arange(7); w = 0.38
        ax.bar(x-w/2, y_py, w, label="Python", color=PY_C, edgecolor="black")
        ax.bar(x+w/2, y_jl, w, label="Julia",  color=JL_C, edgecolor="black")
        ax.set_xticks(x); ax.set_xticklabels(classes, rotation=20, ha="right")
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title(f"{dev} — Per-class Test Accuracy", fontweight="bold")
        ax.legend(); ax.grid(alpha=GRID_ALPHA, axis="y")
    plt.suptitle("Per-Class Performance by Language and Hardware", fontweight="bold", fontsize=13)
    save(fig, os.path.join(out, "per_class_acc.png"))

# ==================================================================
# SECTION 8 — CONFUSION MATRICES
# ==================================================================
def section_confusion():
    print("\n[Section 8] Confusion matrices")
    out = sec("08_confusion")

    classes = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]
    entries = [
        ("Python GPU", E.get("py_gpu_train"), PY_C),
        ("Julia GPU",  E.get("jl_gpu_train"), JL_C),
        ("Python CPU", E.get("py_cpu_train"), PY_C),
        ("Julia CPU",  E.get("jl_cpu_train"), JL_C),
    ]

    for name, e, _ in entries:
        if e is None or "confusion_matrix" not in e:
            continue
        cm = np.array(e["confusion_matrix"])
        if cm.ndim == 1:
            cm = cm.reshape(7, 7)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(7)); ax.set_xticklabels(classes, rotation=30, ha="right")
        ax.set_yticks(range(7)); ax.set_yticklabels(classes)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix (%) — {name}", fontweight="bold")
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{cm_norm[i,j]:.0f}", ha="center", va="center",
                        color="white" if cm_norm[i,j] > 50 else "black", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        save(fig, os.path.join(out, f"cm_{name.lower().replace(' ','_')}.png"))

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for ax, (name, e, _) in zip(axes.ravel(), entries):
        if e is None or "confusion_matrix" not in e:
            ax.axis("off"); continue
        cm = np.array(e["confusion_matrix"])
        if cm.ndim == 1:
            cm = cm.reshape(7, 7)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(7)); ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(7)); ax.set_yticklabels(classes, fontsize=8)
        ax.set_title(name, fontweight="bold")
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{cm_norm[i,j]:.0f}", ha="center", va="center",
                        color="white" if cm_norm[i,j] > 50 else "black", fontsize=8)
    plt.suptitle("Confusion Matrices — All Four Runs", fontweight="bold", fontsize=14)
    save(fig, os.path.join(out, "cm_all_four.png"))

# ==================================================================
# SECTION 9 — DASHBOARD
# ==================================================================
def section_dashboard():
    print("\n[Section 9] Dashboard")
    out = sec("09_dashboard")

    runs = [
        ("Python GPU", E.get("py_gpu_train"), PY_C),
        ("Julia GPU",  E.get("jl_gpu_train"), JL_C),
        ("Python CPU", E.get("py_cpu_train"), PY_C),
        ("Julia CPU",  E.get("jl_cpu_train"), JL_C),
    ]
    runs = [(n, d, c) for n, d, c in runs if d is not None]
    names = [r[0] for r in runs]
    cols  = [r[2] for r in runs]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    vals = [r[1].get("final_test_acc", 0)*100 for r in runs]
    bars = axes[0,0].bar(names, vals, color=cols, edgecolor="black")
    for b, v in zip(bars, vals):
        axes[0,0].text(b.get_x()+b.get_width()/2, v+0.5, f"{v:.2f}%",
                       ha="center", fontsize=10, fontweight="bold")
    axes[0,0].set_ylabel("Test acc (%)"); axes[0,0].set_title("Test Accuracy", fontweight="bold")
    axes[0,0].grid(alpha=GRID_ALPHA, axis="y"); axes[0,0].tick_params(axis="x", rotation=10)

    vals = [r[1].get("total_time_s", 0)/60 for r in runs]
    bars = axes[0,1].bar(names, vals, color=cols, edgecolor="black")
    for b, v in zip(bars, vals):
        axes[0,1].text(b.get_x()+b.get_width()/2, v+0.3, f"{v:.1f} min",
                       ha="center", fontsize=10, fontweight="bold")
    axes[0,1].set_ylabel("Time (min)"); axes[0,1].set_title("Training Time", fontweight="bold")
    axes[0,1].grid(alpha=GRID_ALPHA, axis="y"); axes[0,1].tick_params(axis="x", rotation=10)

    vals = [r[1].get("peak_rss_mb", 0) for r in runs]
    bars = axes[1,0].bar(names, vals, color=cols, edgecolor="black")
    for b, v in zip(bars, vals):
        axes[1,0].text(b.get_x()+b.get_width()/2, v+20, f"{v:.0f} MB",
                       ha="center", fontsize=10, fontweight="bold")
    axes[1,0].set_ylabel("Peak RSS (MB)"); axes[1,0].set_title("Peak System RAM", fontweight="bold")
    axes[1,0].grid(alpha=GRID_ALPHA, axis="y"); axes[1,0].tick_params(axis="x", rotation=10)

    vals = [r[1].get("best_val_acc", 0)*100 for r in runs]
    bars = axes[1,1].bar(names, vals, color=cols, edgecolor="black")
    for b, v in zip(bars, vals):
        axes[1,1].text(b.get_x()+b.get_width()/2, v+0.5, f"{v:.2f}%",
                       ha="center", fontsize=10, fontweight="bold")
    axes[1,1].set_ylabel("Best val acc (%)"); axes[1,1].set_title("Best Validation Accuracy", fontweight="bold")
    axes[1,1].grid(alpha=GRID_ALPHA, axis="y"); axes[1,1].tick_params(axis="x", rotation=10)

    plt.suptitle("FER-2013 CNN — Python (TensorFlow) vs Julia (Flux)",
                 fontsize=15, fontweight="bold")
    save(fig, os.path.join(out, "dashboard.png"))

# ==================================================================
# RUN ALL SECTIONS
# ==================================================================
if __name__ == "__main__":
    section_dataset()
    section_architecture()
    section_tuning("GPU", "py_gpu_tune", "jl_gpu_tune", "03_tuning_gpu")
    section_tuning("CPU", "py_cpu_tune", "jl_cpu_tune", "04_tuning_cpu")
    section_training("GPU", "py_gpu_train", "jl_gpu_train", "05_training_gpu")
    section_training("CPU", "py_cpu_train", "jl_cpu_train", "06_training_cpu")
    section_comparison()
    section_confusion()
    section_dashboard()

    print("\n" + "=" * 70)
    print(f"ALL PLOTS SAVED TO: {os.path.relpath(PLOTS, ROOT)}/")
    print("=" * 70)