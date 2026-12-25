"""
06_fix_plots.py — regenerates tuning + training plots with:
  - Clean LR formatting (0.0005 not 0.0005000000237487257)
  - Overfitting annotation on training curves

Only re-generates the affected plots.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

ROOT  = os.path.dirname(os.path.abspath(__file__))
RES   = os.path.join(ROOT, "results")
PLOTS = os.path.join(RES, "plots")
PY_C = "#306998"; JL_C = "#9558B2"; GRID_ALPHA = 0.3; DPI = 130

def load_json(path):
    if not os.path.exists(path): return None
    with open(path) as f: return json.load(f)

def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {os.path.relpath(path, ROOT)}")

def fmt_lr(x):
    """Clean LR formatting: 0.0005 -> '5e-4', 0.001 -> '1e-3'"""
    try:
        x = float(x)
    except Exception:
        return str(x)
    if x == 0: return "0"
    if x >= 0.01:  return f"{x:.4f}"
    return f"{x:.0e}".replace("e-0", "e-").replace("e+0", "e+")

def norm(d):
    if d is None: return []
    if isinstance(d, list): return d
    if isinstance(d, dict) and "configs" in d: return d["configs"]
    if isinstance(d, dict) and "results" in d: return d["results"]
    return [d]

E = {
    "py_gpu_train": load_json(os.path.join(RES, "python_gpu", "training.json")),
    "jl_gpu_train": load_json(os.path.join(RES, "julia_gpu",  "training.json")),
    "py_cpu_train": load_json(os.path.join(RES, "python_cpu", "training.json")),
    "jl_cpu_train": load_json(os.path.join(RES, "julia_cpu",  "training.json")),
    "py_gpu_tune":  norm(load_json(os.path.join(RES, "python_gpu", "tuning.json"))),
    "jl_gpu_tune":  norm(load_json(os.path.join(RES, "julia_gpu",  "tuning.json"))),
    "py_cpu_tune":  norm(load_json(os.path.join(RES, "python_cpu", "tuning.json"))),
    "jl_cpu_tune":  norm(load_json(os.path.join(RES, "julia_cpu",  "tuning.json"))),
}

# ==================================================================
# TUNING PLOTS — clean LR labels
# ==================================================================
def regen_tuning(dev, py_key, jl_key, folder):
    print(f"\n[{folder}] Regenerating tuning plots ({dev})")
    out = os.path.join(PLOTS, folder); os.makedirs(out, exist_ok=True)
    py = E[py_key]; jl = E[jl_key]

    def lbl(r):
        return f"{dev} {fmt_lr(r.get('lr'))}\nBS={r.get('batch')}"

    # ---- Validation accuracy ----
    fig, ax = plt.subplots(figsize=(11, 5))
    for r in py:
        h = r.get("history", {})
        if not h or "val_accuracy" not in h: continue
        ax.plot(range(1, len(h["val_accuracy"])+1), [v*100 for v in h["val_accuracy"]],
                marker="o", markersize=4, lw=1.8, color=PY_C, alpha=0.7,
                label=f"PY {lbl(r)}")
    for r in jl:
        h = r.get("history", {})
        if not h or "val_accuracy" not in h: continue
        ax.plot(range(1, len(h["val_accuracy"])+1), [v*100 for v in h["val_accuracy"]],
                marker="s", markersize=4, lw=1.8, color=JL_C, alpha=0.7,
                label=f"JL {lbl(r)}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Val accuracy (%)")
    ax.set_title(f"{dev} Tuning — Validation Accuracy", fontweight="bold")
    ax.legend(fontsize=8, ncol=2, loc="lower right"); ax.grid(alpha=GRID_ALPHA)
    save(fig, os.path.join(out, "val_accuracy_curves.png"))

    # ---- Validation loss ----
    fig, ax = plt.subplots(figsize=(11, 5))
    for r in py:
        h = r.get("history", {})
        if not h or "val_loss" not in h: continue
        ax.plot(range(1, len(h["val_loss"])+1), h["val_loss"],
                marker="o", markersize=4, lw=1.8, color=PY_C, alpha=0.7,
                label=f"PY {lbl(r)}")
    for r in jl:
        h = r.get("history", {})
        if not h or "val_loss" not in h: continue
        ax.plot(range(1, len(h["val_loss"])+1), h["val_loss"],
                marker="s", markersize=4, lw=1.8, color=JL_C, alpha=0.7,
                label=f"JL {lbl(r)}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Val loss")
    ax.set_title(f"{dev} Tuning — Validation Loss", fontweight="bold")
    ax.legend(fontsize=8, ncol=2, loc="upper right"); ax.grid(alpha=GRID_ALPHA)
    save(fig, os.path.join(out, "val_loss_curves.png"))

    # ---- Best val acc bar ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, data, col, label in [(axes[0], py, PY_C, "Python (TF)"),
                                 (axes[1], jl, JL_C, "Julia (Flux)")]:
        if not data: continue
        labels = [f"{fmt_lr(r.get('lr'))}\nBS={r.get('batch')}" for r in data]
        vals = [r.get("best_val_acc", 0)*100 for r in data]
        order = np.argsort(vals)[::-1]
        labels = [labels[i] for i in order]; vals = [vals[i] for i in order]
        bars = ax.bar(range(len(vals)), vals, color=col, edgecolor="black")
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v+0.5, f"{v:.2f}%",
                    ha="center", fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Best val accuracy (%)")
        ax.set_title(f"{label} — Best Val Acc", fontweight="bold")
        ax.grid(alpha=GRID_ALPHA, axis="y")
    plt.suptitle(f"{dev} Tuning — Best Configuration per Framework",
                 fontweight="bold", fontsize=13)
    save(fig, os.path.join(out, "best_val_acc_bars.png"))

    # ---- Epoch time bar ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, data, col, label in [(axes[0], py, PY_C, "Python (TF)"),
                                 (axes[1], jl, JL_C, "Julia (Flux)")]:
        if not data: continue
        labels = [f"{fmt_lr(r.get('lr'))}\nBS={r.get('batch')}" for r in data]
        vals = [r.get("avg_epoch_s", 0) for r in data]
        bars = ax.bar(range(len(vals)), vals, color=col, edgecolor="black")
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v+0.3, f"{v:.1f}s",
                    ha="center", fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Avg epoch time (s)")
        ax.set_title(f"{label}", fontweight="bold")
        ax.grid(alpha=GRID_ALPHA, axis="y")
    plt.suptitle(f"{dev} Tuning — Average Epoch Time", fontweight="bold", fontsize=13)
    save(fig, os.path.join(out, "epoch_time_bars.png"))

# ==================================================================
# TRAINING PLOTS — with overfitting annotation
# ==================================================================
def regen_training(dev, py_key, jl_key, folder):
    print(f"\n[{folder}] Regenerating training plots ({dev})")
    out = os.path.join(PLOTS, folder); os.makedirs(out, exist_ok=True)
    py = E[py_key]; jl = E[jl_key]

    def hist(e):
        return None if e is None else e.get("history")

    py_h = hist(py); jl_h = hist(jl)

    # ---- Loss curves with overfitting annotation ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, h, col, lbl in [(axes[0], py_h, PY_C, "Python"), (axes[1], jl_h, JL_C, "Julia")]:
        if h is None: continue
        ep = range(1, len(h["loss"])+1)
        ax.plot(ep, h["loss"], marker="o", ms=3, lw=1.8, color=col, label="Train loss")
        ax.plot(ep, h["val_loss"], marker="s", ms=3, lw=1.8, color="orange", label="Val loss")
        best_ep = int(np.argmax(h["val_accuracy"])) + 1
        ax.axvline(best_ep, color="purple", ls="--", lw=1.5, label=f"Best epoch = {best_ep}")
        # Shade the overfitting region
        ax.axvspan(best_ep, len(h["loss"]), color="red", alpha=0.06)
        # Annotation
        ymax = max(max(h["loss"]), max(h["val_loss"]))
        ax.text((best_ep + len(h["loss"]))/2, ymax*0.92,
                "Overfit region\n(weights discarded)", ha="center", fontsize=9,
                color="darkred", style="italic",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="darkred", alpha=0.85))
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.set_title(f"{lbl} — Loss", fontweight="bold")
        ax.legend(fontsize=9); ax.grid(alpha=GRID_ALPHA)
    plt.suptitle(f"{dev} Final Training — Loss Curves", fontweight="bold", fontsize=13)
    save(fig, os.path.join(out, "loss_curves.png"))

    # ---- Accuracy curves with overfitting annotation ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, h, col, lbl in [(axes[0], py_h, PY_C, "Python"), (axes[1], jl_h, JL_C, "Julia")]:
        if h is None: continue
        ep = range(1, len(h["accuracy"])+1)
        ax.plot(ep, [v*100 for v in h["accuracy"]], marker="o", ms=3, lw=1.8,
                color="green", label="Train acc")
        ax.plot(ep, [v*100 for v in h["val_accuracy"]], marker="s", ms=3, lw=1.8,
                color="orange", label="Val acc")
        best_ep = int(np.argmax(h["val_accuracy"])) + 1
        best_val = max(h["val_accuracy"])*100
        ax.axvline(best_ep, color="purple", ls="--", lw=1.5, label=f"Best epoch = {best_ep}")
        ax.axhline(best_val, color="red", ls=":", lw=1.2, label=f"Best val = {best_val:.2f}%")
        # Shade overfit region
        ax.axvspan(best_ep, len(h["accuracy"]), color="red", alpha=0.06)
        # Annotation showing gap
        ax.annotate(
            f"Generalisation gap grows\n(train ↑, val ↓)",
            xy=(len(h["accuracy"])*0.85, best_val + 5),
            xytext=(len(h["accuracy"])*0.55, best_val + 15),
            fontsize=9, color="darkred", style="italic",
            arrowprops=dict(arrowstyle="->", color="darkred", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="darkred", alpha=0.85))
        ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"{lbl} — Accuracy", fontweight="bold")
        ax.legend(fontsize=9, loc="lower right"); ax.grid(alpha=GRID_ALPHA)
    plt.suptitle(f"{dev} Final Training — Accuracy Curves", fontweight="bold", fontsize=13)
    save(fig, os.path.join(out, "accuracy_curves.png"))

# ==================================================================
# RUN
# ==================================================================
if __name__ == "__main__":
    print("Regenerating plots with clean LR labels and overfit annotations...")
    regen_tuning("GPU", "py_gpu_tune", "jl_gpu_tune", "03_tuning_gpu")
    regen_tuning("CPU", "py_cpu_tune", "jl_cpu_tune", "04_tuning_cpu")
    regen_training("GPU", "py_gpu_train", "jl_gpu_train", "05_training_gpu")
    regen_training("CPU", "py_cpu_train", "jl_cpu_train", "06_training_cpu")
    print("\nDone. Updated plots are in results/plots/.")