"""Kırpıntı bankası: dev setindeki şüpheli nesneler, GT etiketiyle (Elif, E3).

    python scripts/make_crop_bank.py         # → data/crop_bank/<crop_id>.png + index.csv

Her dev görüntüsü 3 setle segmente edilir: default, merge_heavy (min_distance 20),
split_heavy (min_distance 3). Klasör her koşuda baştan üretilir.

VARSAYIMLAR (kural 6):
  K1. flag_objects params'sız çağrılır (agent.py K6 ile aynı).
  K2. miss kırpıntıları show_others=True ile çizilir (vlm.verify ile aynı görüntü).
  K3. miss gt_label: işaretlenen BÖLGE (kutunun tamamı değil) missed_gt'deki bir GT ile
      örtüşüyorsa "miss_true", yoksa "miss_false".
"""
import shutil
import warnings
from collections import Counter

import numpy as np
from skimage.measure import regionprops

from _common import write_csv
from _grid import ROOT, load_gt, load_image, load_splits, tools

FIELDS = ["crop_id", "img_id", "param_set", "obj_id", "neighbor_id", "flag_type", "score", "gt_label"]


def main():
    import config
    from src.metrics import gt_error_labels, missed_gt

    warnings.simplefilter("ignore")
    base = dict(config.DEFAULT_PARAMS)
    sets = {"default": base, "merge_heavy": {**base, "min_distance": 20},
            "split_heavy": {**base, "min_distance": 3}}
    out = ROOT / "data" / "crop_bank"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    rows, ids = [], load_splits()["dev"]
    for n, img_id in enumerate(ids, 1):
        img, gt = load_image(img_id), load_gt(img_id)
        mod = tools.route(img)
        for name, params in sets.items():
            lab = tools.segment(img, mod, params)
            err = gt_error_labels(lab, gt)
            missed = np.isin(gt, missed_gt(lab, gt))
            regions = tools._miss_regions(img, lab, mod, tools._resolve_params(None))
            hit = {}
            for r in regionprops(regions):                                     # K3
                hit[tuple(int(v) for v in r.bbox)] = bool(missed[tuple(r.coords.T)].any())
            for f in tools.flag_objects(img, lab, mod):                        # K1
                miss = f["type"] == "miss"
                label = (("miss_true" if hit[f["bbox"]] else "miss_false") if miss
                         else err[f["obj_id"]])
                cid = f"{len(rows):05d}_{img_id[:8]}_{name}_{f['type']}"
                tools.render_crop(img, lab, f, show_others=miss).save(out / f"{cid}.png")   # K2
                rows.append({"crop_id": cid, "img_id": img_id, "param_set": name,
                             "obj_id": f["obj_id"], "neighbor_id": f["neighbor_id"],
                             "flag_type": f["type"], "score": round(f["score"], 4),
                             "gt_label": label})
        if n % 10 == 0:
            print(f"{n}/{len(ids)} görüntü, {len(rows)} kırpıntı", flush=True)
    write_csv(str(out / "index.csv"), rows, FIELDS)
    for (t, g), k in sorted(Counter((r["flag_type"], r["gt_label"]) for r in rows).items()):
        print(f"{t:<6} {g:<11} {k}")


if __name__ == "__main__":
    main()
