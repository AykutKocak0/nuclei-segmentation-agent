"""Yedek kırpıntı bankası: Elif'in bankası depoda yokken eleştirmen doğruluğu (C3) için (Cihat).

Elif'in E3 tanımıyla aynı yöntem ve aynı format, ama ayrı klasöre yazar (data/crop_bank_cihat/),
Elif'in bankasının üzerine yazmaz. Elif'in bankası gelince critic_accuracy.py'de --bank data/crop_bank
kullanın; rapordaki sayılar tercihen o bankadan gelsin.

Yöntem: dev setinin her görüntüsü 3 parametre setiyle segmente edilir (default = DEFAULT_PARAMS,
merge_heavy = min_distance 20, split_heavy = min_distance 3). flag_objects'in her işaretinin kırpıntısı
render_crop ile çizilir (miss: show_others=True). gt_label: merge/split için gt_error_labels; miss için
bbox içinde missed_gt'deki bir GT varsa "miss_true", yoksa "miss_false".

Kullanım (Colab, veri indirilmişken):
    python scripts/build_crop_bank_dev.py                    # bütün dev seti
    python scripts/build_crop_bank_dev.py --limit 5          # hızlı deneme
Sonra:
    python scripts/critic_accuracy.py --bank data/crop_bank_cihat --variant all --limit 60
"""
import argparse
import os
from collections import Counter

import numpy as np

from _common import write_csv

FIELDS = ["crop_id", "img_id", "param_set", "obj_id", "neighbor_id", "flag_type", "score", "gt_label"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/crop_bank_cihat")
    ap.add_argument("--limit", type=int, default=0, help="ilk N dev görüntüsü")
    ap.add_argument("--ids", default="", help="virgülle ayrılmış img_id listesi (deneme için)")
    a = ap.parse_args()

    import config
    from src import metrics, tools
    from src.data import load_gt, load_image, load_splits
    from src.vlm import _render

    ids = [i for i in a.ids.split(",") if i] or load_splits()["dev"][: a.limit or None]
    sets = {"default": dict(config.DEFAULT_PARAMS),
            "merge_heavy": {**config.DEFAULT_PARAMS, "min_distance": 20},
            "split_heavy": {**config.DEFAULT_PARAMS, "min_distance": 3}}
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for n, img_id in enumerate(ids, 1):
        img, gt = load_image(img_id), load_gt(img_id)
        mod = tools.route(img)
        for set_name, params in sets.items():
            lab = np.asarray(tools.segment(img, mod, params)).astype(np.int32)
            err = metrics.gt_error_labels(lab, gt)
            missed = metrics.missed_gt(lab, gt)
            missed_mask = np.isin(gt, missed) if missed else np.zeros(gt.shape, bool)
            for f in tools.flag_objects(img, lab, mod):
                if f["type"] == "miss":
                    r0, c0, r1, c1 = f["bbox"]
                    g = "miss_true" if missed_mask[r0:r1, c0:c1].any() else "miss_false"
                else:
                    g = err.get(int(f["obj_id"]), "other")
                cid = f"{img_id[:12]}_{set_name}_{f['type']}_{int(f['obj_id'])}_{len(rows)}"
                _render(tools.render_crop, img, lab, f).convert("RGB").save(os.path.join(a.out, cid + ".png"))
                rows.append({"crop_id": cid, "img_id": img_id, "param_set": set_name, "obj_id": int(f["obj_id"]),
                             "neighbor_id": int(f.get("neighbor_id", 0)), "flag_type": f["type"],
                             "score": round(float(f["score"]), 4), "gt_label": g})
        print(f"{n}/{len(ids)} görüntü, toplam {len(rows)} kırpıntı")
    write_csv(os.path.join(a.out, "index.csv"), rows, FIELDS)
    c = Counter((r["flag_type"], r["gt_label"]) for r in rows)
    print("\ntip     gt_label    adet")
    for (t, g), k in sorted(c.items()):
        print(f"{t:<7} {g:<11} {k}")
    print("Hedef: her tipten en az 100 kırpıntı (Yol haritası E3).")


if __name__ == "__main__":
    main()
