"""Dev/test bölmesini, modalite etiketlerini ve fixtures'ı üretir (Aykut, A1).

Kullanım (depo kökünden):
    python scripts/make_splits.py                 # etiketle, böl, fixtures yaz, inceleme sayfası üret
    python scripts/make_splits.py --n-test 80     # Karar 1 sonrası küçük test seti

Modalite etiketi route()'tan BAĞIMSIZ "gerçek" etikettir. Bu yüzden kural sadece ilk
tahmindir: bf ve he adaylarına data/modality_review/*.png üzerinden gözle bakılır ve
yanlışlar data/modality_overrides.json içine {img_id: "fluo"|"bf"|"he"} olarak yazılır.

VARSAYIMLAR:
  V1. İlk tahmin kuralı: HSV doygunluğunun 95. yüzdeliği > SAT_THR ise "he"; değilse gri
      seviyenin medyanı > BG_THR (açık zemin) ise "bf"; değilse "fluo".
      (İlk sürüm ortalama doygunluk kullanıyordu; beyaz zeminli 11 H&E görüntüsünü "bf"
      sanıyordu. Gözle kontrolde: gerçek bf ve fluo görüntülerinde 95. yüzdelik = 0,
      H&E'de >= 0.14; fluo medyan gri <= 44, bf >= 226. Ayrım geniş, eşikler ortada.)
  V2. Aynı deneyden gelen görüntüleri gruplamak için --groups ile bir CSV
      (img_id,group) verilebilir. Verilirse test seti, dev'deki gruplarla kesişmez.
      Verilmezse rastgele tabakalı bölme yapılır ve README'ye not düşülür.
  V3. Dev: bf ve he'den (varsa) en az MIN_RARE_DEV, kalanı fluo. Test: tam veri setindeki
      modalite oranlarına göre (en büyük kalan yöntemi), dev'den kalan görüntülerden.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):  # Windows konsolunda Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

import config  # noqa: E402
from src.data import list_image_ids, load_gt, load_image  # noqa: E402

SAT_THR = 0.05
BG_THR = 127
MODALITIES = ("fluo", "bf", "he")


def rule_modality(img: np.ndarray) -> str:
    """V1: ilk tahmin kuralı."""
    rgb = img.astype(np.float64) / 255.0
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0.0)
    if np.percentile(sat, 95) > SAT_THR:
        return "he"
    gray = rgb.mean(axis=-1) * 255.0
    return "bf" if np.median(gray) > BG_THR else "fluo"


def largest_remainder(total: int, shares: dict) -> dict:
    raw = {k: total * v for k, v in shares.items()}
    out = {k: int(np.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: total - sum(out.values())]:
        out[k] += 1
    return out


def make_split(modality: dict, n_dev: int, n_test: int, min_rare: int, seed: int,
               groups: dict | None = None) -> tuple:
    rng = np.random.default_rng(seed)
    by_mod = {m: sorted(i for i, mm in modality.items() if mm == m) for m in MODALITIES}
    for m in MODALITIES:
        rng.shuffle(by_mod[m])

    # Dev (V3)
    dev_n = {m: min(min_rare, len(by_mod[m])) for m in ("bf", "he")}
    dev_n["fluo"] = min(n_dev - sum(dev_n.values()), len(by_mod["fluo"]))
    dev = [i for m in MODALITIES for i in by_mod[m][: dev_n[m]]]

    # Test (V3), dev ile kesişmez; gruplar varsa dev'in gruplarını da dışarıda bırak (V2)
    dev_groups = {groups[i] for i in dev if groups and i in groups}
    rest = {m: [i for i in by_mod[m] if i not in set(dev)
                and not (groups and groups.get(i) in dev_groups)] for m in MODALITIES}
    total = len(modality)
    shares = {m: len(by_mod[m]) / total for m in MODALITIES}
    test_n = largest_remainder(n_test, shares)
    # Bir modalitede yeterli görüntü yoksa eksik kısmı fluo'dan tamamla
    short = 0
    for m in ("bf", "he"):
        if test_n[m] > len(rest[m]):
            short += test_n[m] - len(rest[m])
            test_n[m] = len(rest[m])
    test_n["fluo"] = min(test_n["fluo"] + short, len(rest["fluo"]))
    test = [i for m in MODALITIES for i in rest[m][: test_n[m]]]
    return sorted(dev), sorted(test)


def write_review_sheets(ids_by_mod: dict, out_dir: Path, per_sheet: int = 24) -> list:
    """bf ve he adaylarının küçük resimlerini gözle kontrol için sayfalara dizer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for m in ("he", "bf"):
        ids = ids_by_mod.get(m, [])
        for s in range(0, len(ids), per_sheet):
            chunk = ids[s: s + per_sheet]
            cols = 6
            rows = int(np.ceil(len(chunk) / cols))
            fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.8), squeeze=False)
            for ax in axes.ravel():
                ax.axis("off")
            for ax, i in zip(axes.ravel(), chunk):
                ax.imshow(load_image(i))
                ax.set_title(i[:10], fontsize=7)
            fig.suptitle(f"Kural tahmini: {m} ({s + 1}-{s + len(chunk)} / {len(ids)})")
            f = out_dir / f"{m}_{s // per_sheet + 1:02d}.png"
            fig.savefig(f, dpi=80, bbox_inches="tight")
            plt.close(fig)
            written.append(f)
    return written


def pick_fixtures(dev: list, modality: dict) -> list:
    out = []
    for m in MODALITIES:
        cand = [i for i in dev if modality[i] == m]
        if cand:
            out.append(cand[0])
    for i in dev:                      # bir modalite eksikse dev'den tamamla
        if len(out) >= 3:
            break
        if i not in out:
            out.append(i)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-dev", type=int, default=config.N_DEV)
    ap.add_argument("--n-test", type=int, default=config.N_TEST)
    ap.add_argument("--groups", help="img_id,group sütunlu CSV (V2)")
    ap.add_argument("--no-review", action="store_true", help="inceleme sayfalarını üretme")
    ap.add_argument("--no-fixtures", action="store_true")
    args = ap.parse_args(argv)

    ids = list_image_ids()
    if not ids:
        sys.exit(f"Veri bulunamadı: {ROOT / config.DATA_DIR}")
    print(f"{len(ids)} görüntü bulundu.")

    rule = {i: rule_modality(load_image(i)) for i in ids}
    ov_path = ROOT / "data" / "modality_overrides.json"
    overrides = json.loads(ov_path.read_text(encoding="utf-8")) if ov_path.exists() else {}
    bad = {k: v for k, v in overrides.items() if v not in MODALITIES or k not in rule}
    if bad:
        sys.exit(f"Geçersiz override girdileri: {bad}")
    modality = {**rule, **overrides}
    print("Kural tahmini :", dict(Counter(rule.values())))
    print(f"Override sayısı: {len(overrides)}")
    print("Son modalite  :", dict(Counter(modality.values())))

    groups = None
    if args.groups:
        with open(args.groups, encoding="utf-8") as fh:
            groups = {r["img_id"]: r["group"] for r in csv.DictReader(fh)}
        print(f"Grup bilgisi: {len(set(groups.values()))} grup, {len(groups)} görüntü")

    dev, test = make_split(modality, args.n_dev, args.n_test, config.MIN_RARE_DEV,
                           config.SEED, groups)
    assert not set(dev) & set(test), "dev ve test kesişiyor"
    splits = {"seed": config.SEED, "dev": dev, "test": test,
              "modality": {i: modality[i] for i in sorted(modality)}}
    out = ROOT / config.SPLITS_PATH
    out.write_text(json.dumps(splits, indent=1), encoding="utf-8")
    print(f"dev  ({len(dev)}):", dict(Counter(modality[i] for i in dev)))
    print(f"test ({len(test)}):", dict(Counter(modality[i] for i in test)))
    print(f"Yazıldı: {out}")

    if not args.no_fixtures:
        fx_dir = ROOT / config.FIXTURES_DIR
        fx_dir.mkdir(parents=True, exist_ok=True)
        for i in pick_fixtures(dev, modality):
            np.save(fx_dir / f"{i}_img.npy", load_image(i))
            np.save(fx_dir / f"{i}_gt.npy", load_gt(i))
            print(f"fixture: {i} ({modality[i]})")

    if not args.no_review:
        by_mod = {m: sorted(i for i in ids if rule[i] == m) for m in ("bf", "he")}
        sheets = write_review_sheets(by_mod, ROOT / "data" / "modality_review")
        print(f"{len(sheets)} inceleme sayfası: data/modality_review/ (bf/he adaylarına gözle bak)")


if __name__ == "__main__":
    main()
