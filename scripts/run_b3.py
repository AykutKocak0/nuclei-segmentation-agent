"""B3 oracle: her görüntü için 150'lik grid'den GT'ye göre en yüksek mAP'li set (Elif, E5).

    python scripts/run_b3.py                 # test → results/b3.csv
    python scripts/run_b3.py --split dev     # dev  → results/dev_b3.csv

GT kullandığı için gerçek bir sistem değildir; bu grid'in ulaşabileceği üst sınırı gösterir.
"""
import argparse
import json

import pandas as pd

from _grid import COLUMNS, ROOT, load_splits, param_grid, print_summary, score_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()

    sp, grid = load_splits(), param_grid()
    ids = sp[a.split]
    res = score_images(ids, grid, a.workers)
    rows = []
    for i in ids:
        k = max(range(len(grid)), key=lambda j: res[i][j]["map"])     # eşitlikte ilk (G4)
        rows.append({"img_id": i, "modality": sp["modality"][i], **res[i][k],
                     "best_params": json.dumps(grid[k])})
    df = pd.DataFrame(rows, columns=COLUMNS + ["best_params"])
    out = ROOT / "results" / ("b3.csv" if a.split == "test" else "dev_b3.csv")
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} görüntü × {len(grid)} kombinasyon → {out}")
    print_summary(df)


if __name__ == "__main__":
    main()
