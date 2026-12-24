"""runs/<sistem>/ klasörünü okuyup results/<sistem>.csv dosyasını yazar (Aykut).

Örnekler:
    python scripts/evaluate_runs.py runs/agent                       # → results/agent.csv (test)
    python scripts/evaluate_runs.py runs/agent_statsonly
    python scripts/evaluate_runs.py runs/agent --split dev --out results/dev_agent.csv

Sütunlar: img_id, modality, map, f1_05, count_err, n_pred, n_gt, n_attempts, n_vlm_calls, seconds
modality, splits.json'daki gerçek modalitedir (route() kararı değil).
Final dosyası olmayan görüntüler atlanır ve sayısı ekrana yazılır.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):  # Windows konsolunda Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.agent import read_jsonl, resolve_dir  # noqa: E402
from src.data import load_gt, load_splits  # noqa: E402
from src.metrics import evaluate  # noqa: E402

COLUMNS = ["img_id", "modality", "map", "f1_05", "count_err", "n_pred", "n_gt",
           "n_attempts", "n_vlm_calls", "seconds"]


def evaluate_run_dir(run_dir: Path, ids: list, modality: dict, final_name="{img_id}_final.npz",
                     rows_filter=None) -> pd.DataFrame:
    """rows_filter: JSONL satırlarına uygulanır (iterasyon ablasyonu için ilk k deneme)."""
    recs = []
    for img_id in ids:
        jsonl = run_dir / f"{img_id}.jsonl"
        final = run_dir / final_name.format(img_id=img_id)
        if not jsonl.exists() or not final.exists():
            continue
        rows = read_jsonl(jsonl)
        if rows_filter:
            rows, final = rows_filter(rows, run_dir, img_id)
        labels = np.load(final)["labels"]
        m = evaluate(labels, load_gt(img_id))
        recs.append({"img_id": img_id, "modality": modality.get(img_id, ""), **m,
                     "n_attempts": len(rows),
                     "n_vlm_calls": int(sum(r["n_vlm_calls"] for r in rows)),
                     "seconds": round(float(sum(r["seconds"] for r in rows)), 3)})
    return pd.DataFrame(recs, columns=COLUMNS)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--out", default=None, help="varsayılan: results/<klasör adı>.csv")
    args = ap.parse_args(argv)

    run_dir = resolve_dir(args.run_dir)
    splits = load_splits()
    ids = splits[args.split]
    df = evaluate_run_dir(run_dir, ids, splits["modality"])
    out = Path(args.out) if args.out else ROOT / "results" / f"{run_dir.name}.csv"
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)}/{len(ids)} görüntü değerlendirildi → {out}")
    if len(df) < len(ids):
        print(f"UYARI: {len(ids) - len(df)} görüntünün final dosyası yok.")
    if len(df):
        print(df.groupby("modality")[["map", "f1_05", "count_err"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
