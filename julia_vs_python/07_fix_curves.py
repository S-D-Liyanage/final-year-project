"""
07_fix_curves.py — regenerate training curves with:
  - "focused" view: ends at best_epoch + 5 (for main slides)
  - "full" view: complete training with overfit region marked (for appendix)
  - Tighter y-axis so overfit doesn't dominate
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

def load_json(p):
    if not os.path.exists(p): return None
    with open(p) as f: return json.load(f)

def save(fig, p):
    fig.tight_layout()
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {os.path.relpath(p, ROOT)}")

E = {
    "py_gpu": load_json(os.path.join(RES, "python_gpu", "training.json")),
    "jl_gpu": load_json(os.path.join(RES, "julia_gpu",  "training.json")),
    "py_cpu": load_json(os.path.join(RES, "python_cpu", "training.json")),
    "jl_cpu": load_json(os.path.join(RES, "julia_cpu",  "training.json")),
}

def make_curves(name, e, dev, out_dir):
    if e is None: return
    h = e.get("history")
    if not h: return
    best_ep = int(np.argmax(h["val_accuracy"])) + 1
    N = len(h["loss"])
    os.makedirs(out_dir, exist_ok=True)

    # ---------- FOCUSED VIEW (main slide) ----------
    end_focus = min(best_ep + 5, N)
    ep_focus = range(1, end_focus + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Accuracy
    axes[0].plot(ep_focus, [v*100 for v in h["accuracy"][:end_focus]],
                 marker="o", ms=4, lw=2, color="green", label="Train")
    axes[0].plot(ep_focus, [v*100 for v in h["val_accuracy"][:end_focus]],
                 marker="s", ms=4, lw=2, color="orange", label="Validation")
    best_val = h["val_accuracy"][best_ep-1] * 100
    axes[0].axvline(best_ep, color="purple", ls="--", lw=1.8,
                    label=f"Best epoch = {best_ep}")
    axes[0].axhline(best_val, color="red", ls=":", lw=1.2,
                    label=f"Best val = {best_val:.2f}%")
    # y-axis crop
    all_acc = [v*100 for v in h["accuracy"][:end_focus] + h["val_accuracy"][:end_focus]]
    y_min, y_max = min(all_acc)-3, max(all_acc)+3
    axes[0].set_ylim(y_min, y_max)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title(f"{name} — Accuracy (learning phase)", fontweight="bold")
    axes[0].legend(fontsize=9); axes[0].grid(alpha=GRID_ALPHA)

    # Loss
    axes[1].plot(ep_focus, h["loss"][:end_focus],
                 marker="o", ms=4, lw=2, color=PY_C if "Python" in name else JL_C,
                 label="Train loss")
    axes[1].plot(ep_focus, h["val_loss"][:end_focus],
                 marker="s", ms=4, lw=2, color="orange", label="Validation loss")
    axes[1].axvline(best_ep, color="purple", ls="--", lw=1.8,
                    label=f"Best epoch = {best_ep}")
    all_loss = h["loss"][:end_focus] + h["val_loss"][:end_focus]
    axes[1].set_ylim(min(all_loss)-0.05, max(all_loss)+0.05)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].set_title(f"{name} — Loss (learning phase)", fontweight="bold")
    axes[1].legend(fontsize=9); axes[1].grid(alpha=GRID_ALPHA)

    plt.suptitle(f"{name} — Training Summary (0 → best+5 epochs)",
                 fontweight="bold", fontsize=13)
    save(fig, os.path.join(out_dir, f"{name.lower().replace(' ','_')}_focused.png"))

    # ---------- FULL VIEW (appendix) ----------
    ep_full = range(1, N + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].plot(ep_full, [v*100 for v in h["accuracy"]],
                 marker="o", ms=3, lw=1.6, color="green", label="Train")
    axes[0].plot(ep_full, [v*100 for v in h["val_accuracy"]],
                 marker="s", ms=3, lw=1.6, color="orange", label="Validation")
    axes[0].axvline(best_ep, color="purple", ls="--", lw=1.5,
                    label=f"Best epoch = {best_ep}")
    axes[0].axvspan(best_ep, N, color="red", alpha=0.07,
                    label="Overfit region (weights discarded)")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title(f"{name} — Full Accuracy", fontweight="bold")
    axes[0].legend(fontsize=8, loc="lower right"); axes[0].grid(alpha=GRID_ALPHA)

    axes[1].plot(ep_full, h["loss"],
                 marker="o", ms=3, lw=1.6,
                 color=PY_C if "Python" in name else JL_C, label="Train loss")
    axes[1].plot(ep_full, h["val_loss"],
                 marker="s", ms=3, lw=1.6, color="orange", label="Validation loss")
    axes[1].axvline(best_ep, color="purple", ls="--", lw=1.5,
                    label=f"Best epoch = {best_ep}")
    axes[1].axvspan(best_ep, N, color="red", alpha=0.07)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].set_title(f"{name} — Full Loss", fontweight="bold")
    axes[1].legend(fontsize=8, loc="upper left"); axes[1].grid(alpha=GRID_ALPHA)

    plt.suptitle(f"{name} — Full Training Curve (with overfit region)",
                 fontweight="bold", fontsize=13)
    save(fig, os.path.join(out_dir, f"{name.lower().replace(' ','_')}_full.png"))

# ==================================================================
out_gpu = os.path.join(PLOTS, "05_training_gpu")
out_cpu = os.path.join(PLOTS, "06_training_cpu")

print("Generating focused + full training curves...")
make_curves("Python GPU", E["py_gpu"], "GPU", out_gpu)
make_curves("Julia GPU",  E["jl_gpu"], "GPU", out_gpu)
make_curves("Python CPU", E["py_cpu"], "CPU", out_cpu)
make_curves("Julia CPU",  E["jl_cpu"], "CPU", out_cpu)
print("\nDone.")