"""B1 baseline: VLM görüntüye bir kez bakıp sadece çekirdek sayısını söyler (Cihat, C2).

Kullanım (Colab, depo kökünden):
    python scripts/run_b1.py --split test
    python scripts/run_b1.py --split test --resume      # kopan oturumdan devam

Çıktı:
    results/b1.csv          img_id, modality, map, f1_05, count_err, n_pred, n_gt  (map ve f1_05 boş)
    runs/b1/answers.jsonl   her görüntü için ham VLM cevabı
"""
import argparse
import json
import os
import time

from _common import append_csv, n_objects, read_csv

FIELDS = ["img_id", "modality", "map", "f1_05", "count_err", "n_pred", "n_gt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--out", default="results/b1.csv")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from src.data import load_gt, load_image, load_splits
    from src import vlm

    sp = load_splits()
    ids = sp[a.split][: a.limit or None]
    if not a.resume and os.path.exists(a.out):
        os.remove(a.out)
    done = {r["img_id"] for r in read_csv(a.out)}
    os.makedirs("runs/b1", exist_ok=True)
    n_fail = 0
    t0 = time.time()
    for k, img_id in enumerate(ids, 1):
        if img_id in done:
            continue
        img = load_image(img_id)
        n_gt = n_objects(load_gt(img_id))
        n_pred = vlm.count_nuclei(img)
        if n_pred < 0:
            n_fail += 1
        row = {"img_id": img_id, "modality": sp["modality"].get(img_id, ""), "map": "", "f1_05": "",
               "count_err": "" if n_pred < 0 else abs(n_pred - n_gt), "n_pred": n_pred, "n_gt": n_gt}
        append_csv(a.out, row, FIELDS)
        with open("runs/b1/answers.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"img_id": img_id, "n_pred": n_pred, "n_gt": n_gt}) + "\n")
        if k % 10 == 0:
            vlm.flush_cache()
            print(f"{k}/{len(ids)}  {time.time() - t0:.0f} sn")
    vlm.flush_cache()
    rows = read_csv(a.out)
    errs = [int(r["count_err"]) for r in rows if r["count_err"] != ""]
    print(f"B1 bitti: {len(rows)} görüntü, çözümlenemeyen cevap: {n_fail} (bu koşu), "
          f"ortalama sayım hatası: " + (f"{sum(errs) / len(errs):.1f} ({len(errs)} geçerli cevap)" if errs else "yok (geçerli cevap yok)"))
    # Not: count_err boş olan (-1) görüntüler raporda ayrıca belirtilmeli.


if __name__ == "__main__":
    main()
