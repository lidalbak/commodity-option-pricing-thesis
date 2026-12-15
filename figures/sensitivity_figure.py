"""Build the sensitivity figure in the Results chapter.

Usage: python figures/sensitivity_figure.py TABLES OUTPUT

Reads sensitivity.csv (Table app-sens) and writes
Images/results_sensitivity.pdf: for each change of one setting, the mean change
in MAE over the 192 windows (large dot; filled when |t| > 1.96) and the change in
each market (small grey dots). The shaded band spans the change that a change of
seed alone produces (the largest absolute value of the two seed rows).
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NET = "#c0392b"
GROUPS = [
    ("Training data", ["Training sample of 250,000 rows", "Training window of 12 months", "Training window of 24 months"]),
    ("Return history", ["History of 30 returns", "History of 100 returns", "History of 140 returns"]),
    ("LSTM", ["One LSTM layer", "Three LSTM layers", "Four LSTM units", "Sixteen LSTM units"]),
    ("Dense layers", ["One dense layer", "Four dense layers", "50 dense units", "200 dense units"]),
    ("Optimisation", ["Learning rate 0.00059", "Learning rate 0.0034", "No weight decay", "Leaky ReLU slope 0.2"]),
]
XMAX, XMIN = 60.0, -15.0


LABELS = {
    "train-rows-250k": "Training sample of 250,000 rows", "train-months-12": "Training window of 12 months",
    "train-months-24": "Training window of 24 months", "lookback-30": "History of 30 returns",
    "lookback-100": "History of 100 returns", "lookback-140": "History of 140 returns",
    "lstm-layers-1": "One LSTM layer", "lstm-layers-3": "Three LSTM layers", "lstm-units-4": "Four LSTM units",
    "lstm-units-16": "Sixteen LSTM units", "dense-depth-1": "One dense layer", "dense-depth-4": "Four dense layers",
    "dense-width-50": "50 dense units", "dense-width-200": "200 dense units",
    "learning-rate-0.00059": "Learning rate 0.00059", "learning-rate-0.0034": "Learning rate 0.0034",
    "weight-decay-0": "No weight decay", "leaky-slope-0.2": "Leaky ReLU slope 0.2",
    "seed-29-instead-of-17": "Second seed instead of first", "seed-43-instead-of-17": "Third seed instead of first",
}
MARKET_KEYS = ["copper", "corn", "crudeoil", "gold", "leanhogs", "wheat"]


def read_table(path: Path) -> dict:
    rows = {}
    for r in csv.DictReader(path.open()):
        rows[LABELS[r["variant"]]] = {"change": float(r["change_pct"]), "t": float(r["t"]),
                                      "markets": [float(r[f"change_{c}"]) for c in MARKET_KEYS]}
    return rows


def main(tex: Path, out: Path) -> None:
    rows = read_table(tex)
    seed = max(abs(rows["Second seed instead of first"]["change"]), abs(rows["Third seed instead of first"]["change"]))
    labels, ticks, pos = [], [], 0.0
    for name, items in GROUPS:
        ticks.append((pos, name, True))
        pos -= 1.0
        for item in items:
            labels.append((pos, item))
            ticks.append((pos, item, False))
            pos -= 1.0
        pos -= 0.4

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.axvspan(-seed, seed, color="0.88", lw=0, zorder=0)
    ax.axvline(0, color="0.3", lw=0.7, zorder=1)
    for yy, item in labels:
        r = rows[item]
        for v in r["markets"]:
            if v > XMAX:
                ax.annotate(f"{v:.0f} →", (XMAX, yy), xytext=(-2, -3), textcoords="offset points", ha="right", fontsize=6.5, color="0.45")
            else:
                ax.plot(v, yy, "o", ms=3, color="0.6", alpha=0.9, zorder=2)
        sig = abs(r["t"]) > 1.96
        ax.plot(r["change"], yy, "o", ms=7, color=NET, mfc=NET if sig else "white", mew=1.4, zorder=3)
    ax.set_yticks([p for p, _, _ in ticks])
    ax.set_yticklabels([i for _, i, _ in ticks], fontsize=7.5)
    for lab, (_, _, head) in zip(ax.get_yticklabels(), ticks):
        if head:
            lab.set_fontweight("bold")
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(pos + 0.5, 0.3)
    ax.set_xlabel("Change in MAE against the chosen configuration (percent)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="x", alpha=0.25, lw=0.4)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], ls="", marker="o", ms=7, color=NET, label="Mean, |t| > 1.96"),
               Line2D([], [], ls="", marker="o", ms=7, color=NET, mfc="white", mew=1.4, label="Mean, |t| ≤ 1.96"),
               Line2D([], [], ls="", marker="o", ms=3, color="0.6", label="One market"),
               Patch(color="0.88", label="Effect of the seed alone")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.55, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out, "seed band", seed)


if __name__ == "__main__":
    main(Path(sys.argv[1]) / "sensitivity.csv", Path(sys.argv[2]) / "results_sensitivity.pdf")
