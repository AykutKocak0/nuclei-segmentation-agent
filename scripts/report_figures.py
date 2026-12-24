"""Rapor şekilleri, İngilizce etiketli (Aykut). Sadece results/ ve runs/ okur.

    python scripts/report_figures.py
      results/figures/report_loop_example.png   döngü örneği: ajanın B2'yi en çok geçtiği test görüntüsü
      results/figures/report_map_change.png     görüntü bazında mAP farkı (B2'ye göre), sıralı
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

from src.agent import read_jsonl, select_final  # noqa: E402
from src.data import load_gt, load_image  # noqa: E402
from src.metrics import evaluate  # noqa: E402

RESULTS, FIG = ROOT / "results", ROOT / "results" / "figures"
INK, MUTED, GRID, BLUE, RED = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6", "#e34948"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})


def changes(name: str) -> pd.Series:
    a, b = (pd.read_csv(RESULTS / f"{n}.csv").set_index("img_id")["map"] for n in (name, "b2"))
    d = (a - b).round(9)
    return d


def loop_example():
    img_id = changes("agent").idxmax()
    img, gt = load_image(img_id), load_gt(img_id)
    run = ROOT / "runs" / "agent"
    rows = read_jsonl(run / f"{img_id}.jsonl")
    final = select_final(rows)
    x = img.astype(float)
    lo, hi = np.percentile(x, (0.5, 99.8))
    x = np.clip((x - lo) / (hi - lo), 0, 1)
    fig, axes = plt.subplots(1, len(rows), figsize=(7.2, 2.5))
    for ax, r in zip(axes, rows):
        lab = np.load(run / f"{img_id}_a{r['attempt']}.npz")["labels"]
        big = np.kron(lab, np.ones((3, 3), lab.dtype))
        view = np.repeat(np.repeat(x, 3, 0), 3, 1)
        view[binary_dilation(find_boundaries(big, mode="inner"), iterations=2)] = (0.24, 0.86, 0.35)
        ax.imshow(view)
        ax.set_axis_off()
        p = r["params"]
        star = " (final)" if r["attempt"] == final else ""
        ax.set_title(f"Attempt {r['attempt']}{star}\nsigma {p['sigma']:g}, min_distance {p['min_distance']}\n"
                     f"est. errors {r['n_estimated']:g}, mAP {evaluate(lab, gt)['map']:.2f}", fontsize=8)
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.76, wspace=0.03)
    fig.savefig(FIG / "report_loop_example.png", dpi=220)
    plt.close(fig)
    print("örnek:", img_id, "final", final, "GT", int(gt.max()), [r["n_objects"] for r in rows])


def map_change():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, (name, title) in zip(axes, (("agent", "Agent with VLM"), ("agent_statsonly", "Statistics-only agent"))):
        d = changes(name).sort_values(ascending=False).to_numpy()
        ax.bar(np.arange(1, len(d) + 1), d, width=0.8, color=np.where(d >= 0, BLUE, RED))
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(title, loc="left", fontsize=9.5)
        up, down = int((d > 0).sum()), int((d < 0).sum())
        ax.text(0.98, 0.93, f"{up} better, {len(d) - up - down} unchanged, {down} worse\nmean change {d.mean():+.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
        ax.set_xlabel("Test images, sorted by change")
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for s in ("top", "right", "left", "bottom"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("mAP change vs. B2")
    fig.tight_layout(pad=0.5)
    fig.savefig(FIG / "report_map_change.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    loop_example()
    map_change()
