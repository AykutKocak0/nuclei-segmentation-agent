"""B2 baseline: klasik hat, DEFAULT_PARAMS ile bir kez (Elif, E4).

    python scripts/run_b2.py                 # test → results/b2.csv
    python scripts/run_b2.py --split dev     # dev  → results/dev_b2.csv (Karar 2)
"""
import argparse

import pandas as pd

from _grid import COLUMNS, ROOT, load_splits, print_summary, score_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    import config

    sp = load_splits()
    ids = sp[a.split]
    res = score_images(ids, [dict(config.DEFAULT_PARAMS)], a.workers)
    df = pd.DataFrame([{"img_id": i, "modality": sp["modality"][i], **res[i][0]} for i in ids],
                      columns=COLUMNS)
    out = ROOT / "results" / ("b2.csv" if a.split == "test" else "dev_b2.csv")
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"DEFAULT_PARAMS = {config.DEFAULT_PARAMS}\n{len(df)} görüntü → {out}")
    print_summary(df)


if __name__ == "__main__":
    main()
