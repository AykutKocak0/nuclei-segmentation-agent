"""B1'i bütün veri setinde önceden çalıştırır (Cihat). splits.json'u beklemeden çalışır.

Amaç: Aykut'un test listesi gelmeden VLM cevaplarını önbelleğe almak. splits.json gelince
`python scripts/run_b1.py --split test` aynı görüntüleri aynı soruyla sorduğu için cevapları
önbellekten alır ve anında biter. (Görüntü src.data.load_image ile aynı şekilde okunur: RGB,
alfa kanalı atılır. Okuma farklı olursa önbellek tutmaz, run_b1.py yine de doğru çalışır.)

Kullanım (Colab):
    python scripts/run_b1_all.py --data data/stage1_train --resume

Çıktı: results/b1_all.csv  img_id, n_pred, n_gt, count_err  (n_gt = masks/ altındaki PNG sayısı)
"""
import argparse
import glob
import os
import time

import numpy as np
from PIL import Image

from _common import append_csv, read_csv

FIELDS = ["img_id", "n_pred", "n_gt", "count_err"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/stage1_train")
    ap.add_argument("--out", default="results/b1_all.csv")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from src import vlm

    ids = sorted(d for d in os.listdir(a.data) if os.path.isdir(os.path.join(a.data, d, "images")))
    ids = ids[: a.limit or None]
    if not a.resume and os.path.exists(a.out):
        os.remove(a.out)
    done = {r["img_id"] for r in read_csv(a.out)}
    t0, n_new = time.time(), 0
    for k, img_id in enumerate(ids, 1):
        if img_id in done:
            continue
        img = np.asarray(Image.open(os.path.join(a.data, img_id, "images", img_id + ".png")))
        if img.ndim == 2:
            img = np.stack([img] * 3, -1)
        img = np.ascontiguousarray(img[..., :3])
        n_gt = len(glob.glob(os.path.join(a.data, img_id, "masks", "*.png")))
        n_pred = vlm.count_nuclei(img)
        append_csv(a.out, {"img_id": img_id, "n_pred": n_pred, "n_gt": n_gt,
                           "count_err": "" if n_pred < 0 else abs(n_pred - n_gt)}, FIELDS)
        n_new += 1
        if n_new % 20 == 0:
            vlm.flush_cache()
            el = time.time() - t0
            print(f"{k}/{len(ids)}  {el / 60:.1f} dk  (görüntü başı {el / n_new:.1f} sn)")
    vlm.flush_cache()
    rows = read_csv(a.out)
    errs = [int(r["count_err"]) for r in rows if r["count_err"] != ""]
    print(f"Bitti: {len(rows)} görüntü, çözümlenemeyen: {sum(r['count_err'] == '' for r in rows)}, "
          f"ortalama sayım hatası: {np.mean(errs):.1f}" if errs else "geçerli cevap yok")


if __name__ == "__main__":
    main()
