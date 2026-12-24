"""Hata analizi: ajan ve B2'nin final etiketlerinde hata tiplerini modaliteye göre sayar (Cihat, C6).

B2 etiketleri ayrıca saklanmadığı için ajanın 1. denemesi kullanılır: ajan DEFAULT_PARAMS ile
başlar, yani runs/agent/<id>_a1.npz birebir B2 sonucudur.

Kullanım:
    python scripts/error_analysis.py                 # runs/agent/ (test koşusu)
    python scripts/error_analysis.py --split dev     # dev'de deneme
    python scripts/error_analysis.py --examples 8

Çıktı:
    results/error_analysis.csv            system, modality, n_images, n_gt, n_pred, ok, merge, split, fp, other, missed_gt
    results/error_analysis_per_image.csv  görüntü başına aynı sayılar + map
    results/figures/errors_<img_id>.png   örnekler: ajanın en çok düzelttiği, düzeltemediği ve kötüleştirdiği vakalar
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

from _common import n_objects, write_csv

CATS = ["ok", "merge", "split", "fp", "other"]
COLORS = {"ok": (0.2, 0.8, 0.3), "merge": (0.9, 0.1, 0.1), "split": (1.0, 0.6, 0.0),
          "fp": (0.6, 0.2, 0.9), "other": (0.6, 0.6, 0.6)}


def load_npz(path):
    return np.load(path)["labels"]


def count_errors(labels, gt, metrics):
    lab = metrics.gt_error_labels(labels, gt)
    c = Counter(lab.values())
    row = {k: c.get(k, 0) for k in CATS}
    row["missed_gt"] = len(metrics.missed_gt(labels, gt))
    row["n_pred"] = n_objects(labels)
    row["n_gt"] = n_objects(gt)
    row["map"] = round(metrics.evaluate(labels, gt)["map"], 4)
    return row, lab


def overlay(ax, img, labels, lab, gt, metrics, title):
    from skimage.segmentation import find_boundaries
    im = img.astype(float) / 255.0
    ax.imshow(im)
    miss = metrics.missed_gt(labels, gt)
    if miss:
        m = find_boundaries(np.where(np.isin(gt, miss), gt, 0), mode="inner")
        rgba = np.zeros(m.shape + (4,))
        rgba[m] = (0.0, 0.9, 1.0, 1.0)
        ax.imshow(rgba)
    for cat in CATS:
        ids = [i for i, v in lab.items() if v == cat]
        if ids:
            m = find_boundaries(np.where(np.isin(labels, ids), labels, 0), mode="inner")
            rgba = np.zeros(m.shape + (4,))
            rgba[m] = (*COLORS[cat], 1.0)
            ax.imshow(rgba)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--runs", default="runs/agent")
    ap.add_argument("--examples", type=int, default=8)
    ap.add_argument("--out", default="results/error_analysis.csv")
    a = ap.parse_args()

    from src import metrics
    from src.data import load_gt, load_image, load_splits

    sp = load_splits()
    per_image, agg = [], defaultdict(lambda: Counter())
    keep = {}
    for img_id in sp[a.split]:
        fin = os.path.join(a.runs, f"{img_id}_final.npz")
        first = os.path.join(a.runs, f"{img_id}_a1.npz")
        if not (os.path.exists(fin) and os.path.exists(first)):
            continue
        gt = load_gt(img_id)
        mod = sp["modality"].get(img_id, "")
        for system, path in (("b2", first), ("agent", fin)):
            row, lab = count_errors(load_npz(path), gt, metrics)
            row.update(img_id=img_id, modality=mod, system=system)
            per_image.append(row)
            for key in ("all", mod):
                c = agg[(system, key)]
                c["n_images"] += 1
                for k in CATS + ["missed_gt", "n_pred", "n_gt"]:
                    c[k] += row[k]
        keep[img_id] = mod
    if not per_image:
        print(f"{a.runs} altında {a.split} için final/a1 dosyası bulunamadı.")
        return

    f_img = ["img_id", "modality", "system", "map", "n_gt", "n_pred"] + CATS + ["missed_gt"]
    write_csv(a.out.replace(".csv", "_per_image.csv"), per_image, f_img)
    rows = []
    for (system, key), c in sorted(agg.items()):
        rows.append({"system": system, "modality": key, **{k: c[k] for k in
                     ["n_images", "n_gt", "n_pred"] + CATS + ["missed_gt"]}})
    write_csv(a.out, rows, ["system", "modality", "n_images", "n_gt", "n_pred"] + CATS + ["missed_gt"])
    print("system  modality  n_img  merge  split  fp  missed_gt  ok")
    for r in rows:
        print(f"{r['system']:<7} {r['modality']:<9} {r['n_images']:>5}  {r['merge']:>5}  {r['split']:>5}  "
              f"{r['fp']:>3}  {r['missed_gt']:>9}  {r['ok']}")

    # ---- örnek görseller
    if a.examples <= 0:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by = defaultdict(dict)
    for r in per_image:
        by[r["img_id"]][r["system"]] = r["map"]
    gain = sorted(((v["agent"] - v["b2"], k) for k, v in by.items() if len(v) == 2))
    n = a.examples
    picks = [k for _, k in gain[::-1][: n // 2]]            # ajanın en çok düzelttiği
    picks += [k for _, k in gain[: n - n // 2] if k not in picks]  # en çok kötüleştirdiği / düzeltemediği
    os.makedirs("results/figures", exist_ok=True)
    for img_id in picks:
        img, gt = load_image(img_id), load_gt(img_id)
        fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
        ax[0].imshow(img)
        ax[0].set_title(f"{img_id[:10]}… ({keep[img_id]}) · gerçek: {n_objects(gt)} çekirdek", fontsize=9)
        ax[0].axis("off")
        for axx, system, path in ((ax[1], "B2", f"{img_id}_a1.npz"), (ax[2], "Ajan", f"{img_id}_final.npz")):
            labels = load_npz(os.path.join(a.runs, path))
            row, lab = count_errors(labels, gt, metrics)
            overlay(axx, img, labels, lab, gt, metrics,
                    f"{system}: mAP {row['map']:.2f} · merge {row['merge']} · split {row['split']} · "
                    f"fp {row['fp']} · kaçan {row['missed_gt']}")
        fig.text(0.5, 0.01, "yeşil = doğru · kırmızı = merge · turuncu = split · mor = fp · gri = diğer · "
                 "camgöbeği = kaçırılan GT", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(f"results/figures/errors_{img_id}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    with open("results/figures/errors_picks.json", "w") as f:
        json.dump({"most_improved": picks[: n // 2], "worst": picks[n // 2:]}, f, indent=1)
    print(f"{len(picks)} örnek görsel results/figures/ altına yazıldı.")


if __name__ == "__main__":
    main()
