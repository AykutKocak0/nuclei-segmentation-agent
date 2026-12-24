"""DEFAULT_PARAMS seçimi: 150'lik grid, SADECE dev seti (Elif, E4).

    python scripts/grid_dev.py

Çıktı: results/dev_grid.csv (kombinasyon başına ortalama mAP: all, fluo, bf, he; azalan sırada).
En iyi satır config.py'ye DEFAULT_PARAMS olarak elle yazılır. segment ya da preprocess
değişirse yeniden koşulmalıdır.
"""
import numpy as np
import pandas as pd

from _grid import ROOT, load_splits, param_grid, score_images


def main():
    import config
    sp = load_splits()
    ids, grid = sp["dev"], param_grid()
    res = score_images(ids, grid)
    M = np.array([[r["map"] for r in res[i]] for i in ids])          # görüntü × kombinasyon
    mod = np.array([sp["modality"][i] for i in ids])
    df = pd.DataFrame(grid)
    df["map_all"] = M.mean(axis=0)
    for m in ("fluo", "bf", "he"):
        df[f"map_{m}"] = M[mod == m].mean(axis=0)
    df = df.sort_values("map_all", ascending=False, kind="stable")
    out = ROOT / "results" / "dev_grid.csv"
    out.parent.mkdir(exist_ok=True)
    df.round(6).to_csv(out, index=False)
    print(df.head(8).round(3).to_string(index=False))
    best = {k: df.iloc[0][k] for k in grid[0]}
    best = {k: (v if isinstance(v, str) else int(v) if k.startswith("min") else float(v))
            for k, v in best.items()}
    print("\nEn iyi set :", best)
    print("config.py  :", config.DEFAULT_PARAMS, "(AYNI)" if best == config.DEFAULT_PARAMS else "(FARKLI)")
    b = M.max(axis=1)
    print("B3 dev tavanı:", round(b.mean(), 3), {m: round(b[mod == m].mean(), 3) for m in ("fluo", "bf", "he")})


if __name__ == "__main__":
    main()
