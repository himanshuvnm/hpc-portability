"""Shared style for the two numerical figures. Run from a checkout."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
plt.rcParams.update({
    "svg.fonttype": "path", "svg.hashsalt": "hpc-portability",
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8995a4", "axes.axisbelow": True,
    "text.color": "#10203a", "axes.labelcolor": "#293955",
    "xtick.color": "#42536a", "ytick.color": "#42536a",
    "legend.frameon": False, "legend.fontsize": 10,
    "lines.linewidth": 2.2, "lines.markersize": 6,
})
blue, teal, violet, gray = "#2254ac", "#007c76", "#7746bd", "#657087"


def panels(count, title):
    fig, axes = plt.subplots(1, count, figsize=(13, 4.6))
    fig.subplots_adjust(left=.075, right=.977, top=.755, bottom=.2,
                        wspace=.39 if count == 3 else .23)
    fig.text(.026, .91, title, fontsize=16, weight='bold')
    for ax in axes:
        ax.grid(color="#dce3eb", lw=.8)
    return fig, axes


def save(fig, name):
    fig.savefig(ROOT / "figures" / (name + ".svg"), metadata={"Date": None})
    plt.close(fig)
    path = ROOT / "figures" / (name + ".svg")
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
