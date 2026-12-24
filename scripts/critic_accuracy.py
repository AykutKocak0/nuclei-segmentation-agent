"""Eleştirmen doğruluğu: VLM, kırpıntı bankasındaki şüpheli nesneleri doğru yargılıyor mu? (Cihat, C3)

Kırpıntı bankası Elif'ten gelir: data/crop_bank/<crop_id>.png + data/crop_bank/index.csv
(crop_id, img_id, param_set, obj_id, neighbor_id, flag_type, score, gt_label).
Prompt ayarı SADECE bu bankada yapılır (dev seti).

Kullanım:
    python scripts/critic_accuracy.py                       # aktif şablonlar, results/critic_accuracy.csv
    python scripts/critic_accuracy.py --variant all         # her şablonu ayrı ölç (ayar için)
    python scripts/critic_accuracy.py --limit 60            # hızlı deneme
    python scripts/critic_accuracy.py --modality all        # bf dahil (varsayılan: fluo,he)

Doğruluk tanımı (Yol haritası C3):
    merge: doğru = (onaylandı) == (gt_label == "merge")
    split: doğru = (onaylandı) == (gt_label == "split")
    miss:  doğru = (onaylandı) == (gt_label == "miss_true")
"sadece istatistik" kesinliği = işaretlerin kaçı gerçekten hata (hepsi onaylanmış sayılsaydı precision).
"""
import argparse
import os
import random

from PIL import Image

from _common import read_csv, write_csv

TRUE_LABEL = {"merge": "merge", "split": "split", "miss": "miss_true"}
# İlk 6 sütun Yol haritası bölüm 6'daki formattır; variant ve parsed ek sütunlardır.
ROW_FIELDS = ["crop_id", "flag_type", "gt_label", "vlm_answer", "confirmed", "correct", "variant", "parsed", "modality"]
SUM_FIELDS = ["flag_type", "variant", "modality", "n", "n_true_errors", "stats_only_precision", "vlm_confirm_rate",
              "accuracy", "balanced_accuracy", "precision", "recall", "f1", "unparsed", "chance_accuracy"]


def summarize(rows, flag_type, variant, modality="all"):
    rs = [r for r in rows if r["flag_type"] == flag_type and str(r["variant"]) == str(variant)
          and (modality == "all" or r["modality"] == modality)]
    n = len(rs)
    if n == 0:
        return None
    truth = [r["gt_label"] == TRUE_LABEL[flag_type] for r in rs]
    conf = [r["confirmed"] in (True, "True") for r in rs]
    tp = sum(t and c for t, c in zip(truth, conf))
    fp = sum((not t) and c for t, c in zip(truth, conf))
    fn = sum(t and (not c) for t, c in zip(truth, conf))
    acc = sum(t == c for t, c in zip(truth, conf)) / n
    tn = sum((not t) and (not c) for t, c in zip(truth, conf))
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * tpr / max(prec + tpr, 1e-9)
    base = sum(truth) / n
    return {"flag_type": flag_type, "variant": variant, "modality": modality, "n": n, "n_true_errors": sum(truth),
            "stats_only_precision": round(base, 3), "vlm_confirm_rate": round(sum(conf) / n, 3),
            "accuracy": round(acc, 3), "balanced_accuracy": round((tpr + tnr) / 2, 3),
            "precision": round(prec, 3), "recall": round(tpr, 3), "f1": round(f1, 3),
            "unparsed": sum(r["parsed"] in (False, "False") for r in rs),
            # şans seviyesi: her zaman çoğunluk sınıfını söyleyen bir yargıcın doğruluğu
            "chance_accuracy": round(max(base, 1 - base), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="data/crop_bank")
    ap.add_argument("--variant", default="active", help="'active', 'all' ya da şablon sırası (0, 1, ...)")
    ap.add_argument("--types", default="merge,split,miss")
    ap.add_argument("--modality", default="fluo,he",
                    help="bu modalitelerdeki kırpıntılar ölçülür (splits.json etiketi); 'all' = filtre yok")
    ap.add_argument("--limit", type=int, default=0, help="tip başına en fazla bu kadar kırpıntı (rastgele, seed 0)")
    ap.add_argument("--out", default="results/critic_accuracy.csv")
    ap.add_argument("--summary", default="results/critic_summary.csv")
    a = ap.parse_args()

    from src import vlm
    from src.data import load_splits

    index = read_csv(os.path.join(a.bank, "index.csv"))
    # bf bankanın çoğunu kaplıyor ama testin sadece küçük bir kısmı; varsayılan ölçüm bu yüzden fluo + he.
    modality = load_splits()["modality"]
    for r in index:
        r["modality"] = modality.get(r["img_id"], "")
    if a.modality != "all":
        keep = {m for m in a.modality.split(",") if m}
        index = [r for r in index if r["modality"] in keep]
    types = [t for t in a.types.split(",") if t]
    rng = random.Random(0)
    rows = []
    for t in types:
        items = [r for r in index if r["flag_type"] == t]
        if a.limit and len(items) > a.limit:
            items = rng.sample(items, a.limit)
        if a.variant == "active":
            variants = [vlm.ACTIVE_VARIANT[t]]
        elif a.variant == "all":
            variants = list(range(len(vlm.QUESTION_VARIANTS[t])))
        else:
            variants = [int(a.variant)]
        for v in variants:
            q = vlm.question_for(t, v)
            for k, r in enumerate(items, 1):
                im = Image.open(os.path.join(a.bank, r["crop_id"] + ".png")).convert("RGB")
                ans = vlm.vlm_ask([im], q["prompt"], max_new_tokens=8)
                res = vlm.parse_answer(t, ans, v)
                conf = bool(res)
                rows.append({"crop_id": r["crop_id"], "flag_type": t, "variant": v, "gt_label": r["gt_label"],
                             "modality": r["modality"], "vlm_answer": ans, "confirmed": conf, "parsed": res is not None,
                             "correct": conf == (r["gt_label"] == TRUE_LABEL[t])})
                if k % 50 == 0:
                    vlm.flush_cache()
                    print(f"{t} v{v}: {k}/{len(items)}")
    vlm.flush_cache()
    write_csv(a.out, rows, ROW_FIELDS)
    mods = ["all"] + sorted({r["modality"] for r in rows})
    summ = [s for t in types for v in sorted({r["variant"] for r in rows if r["flag_type"] == t})
            for m in mods if (s := summarize(rows, t, v, m))]
    write_csv(a.summary, summ, SUM_FIELDS)
    print("\ntip     şablon  mod     n  gerçek_hata  onay_oranı  acc   dengeli_acc  prec  rec   f1    sadece-ist.prec  çözümlenemeyen")
    for s in summ:
        print(f"{s['flag_type']:<7} {s['variant']:>5}  {s['modality']:<4} {s['n']:>5} {s['n_true_errors']:>11}  {s['vlm_confirm_rate']:>9.2f}  "
              f"{s['accuracy']:.2f}  {s['balanced_accuracy']:>10.2f}  {s['precision']:.2f}  {s['recall']:.2f}  "
              f"{s['f1']:.2f}  {s['stats_only_precision']:>14.2f}  {s['unparsed']:>14}")
    print("\nSeçim: her tip için dengeli_acc'ı en yüksek şablon (0.5 = şans). onay_oranı 1.00 ya da 0.00 ise şablon "
          "her şeye aynı cevabı veriyor demektir.")
    print("Bir tipte en iyi dengeli_acc bile 0.6'nın altındaysa VLM o tipte bilgi katmıyor: sadece-ist.prec yüksekse "
          "tipi STATS_ONLY_TYPES'a, düşükse IGNORED_TYPES'a ekleyin (src/vlm.py) ve ekibe bildirin.")


if __name__ == "__main__":
    main()
