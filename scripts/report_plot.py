"""Render a publication-sized plot from an actual completed classifier history.

This small helper runs separately so the report can use bundled ReportLab while
the training environment provides matplotlib. It does not import TensorFlow.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def build_plot(history_path: Path, model_name: str, output_prefix: Path) -> dict:
    history = json.loads(history_path.read_text(encoding="utf-8"))
    keys = ["loss", "val_loss", "accuracy", "val_accuracy"]
    lengths = {len(history.get(key, [])) for key in keys}
    if len(lengths) != 1 or next(iter(lengths)) < 1:
        raise ValueError("A complete classifier history needs equal nonempty loss/accuracy arrays.")
    for key in keys:
        if not all(math.isfinite(float(value)) and float(value) >= 0 for value in history[key]):
            raise ValueError(f"History contains invalid {key} values.")
        if "accuracy" in key and not all(float(value) <= 1 for value in history[key]):
            raise ValueError("Accuracy must be between zero and one.")
    count = len(history["loss"])
    epochs = list(range(1, count + 1))
    best_epoch = min(epochs, key=lambda epoch: history["val_loss"][epoch - 1])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.65), sharex=True)
    for ax, (train_key, valid_key, label) in zip(axes, [
        ("loss", "val_loss", "Cross-entropy"),
        ("accuracy", "val_accuracy", "Accuracy"),
    ]):
        ax.plot(epochs, history[train_key], color="#1764a0", marker="o", markersize=2.5, linewidth=1.2, label="Training")
        ax.plot(epochs, history[valid_key], color="#d45519", marker="s", markersize=2.5, linewidth=1.2, label="Validation")
        ax.axvline(best_epoch, color="#555555", linewidth=.7, linestyle="--")
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#dddddd", linewidth=.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(.8, count + .2)
        ax.set_xticks(epochs)
    axes[0].legend(loc="best", frameon=False)
    axes[0].set_title(model_name)
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("Epoch (dashed line: selected checkpoint)")
    fig.tight_layout(pad=.5, h_pad=.6)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.03)
    fig.savefig(output_prefix.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=.03)
    plt.close(fig)
    return {"epochs": count, "best_epoch": best_epoch, "model": model_name}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_plot(args.history, args.model, args.output)))
