"""Ajanı bir split üzerinde çalıştırır (Aykut yazar, Cihat test için çalıştırır).

Örnekler (depo kökünden):
    python scripts/run_agent.py --split dev
    python scripts/run_agent.py --split test --resume          # Colab koparsa aynı komut
    python scripts/run_agent.py --split test --no-vlm          # → runs/agent_statsonly/ (CPU, kurallı plan)
    python scripts/run_agent.py --fixtures                     # entegrasyon: 3 fixture görüntüsü

--resume: "tamamlanmış" = <img_id>_final.npz var. Final dosyası olmayan görüntünün yarım
kalmış dosyaları silinir ve görüntü baştan çalıştırılır.
Hata veren görüntüler <out_dir>/errors.log dosyasına yazılır; koşu diğerleriyle devam eder
ve sonunda çıkış kodu 1 olur.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):  # Windows konsolunda Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config  # noqa: E402
from src.agent import resolve_dir, run_agent  # noqa: E402
from src.data import list_fixtures, load_splits  # noqa: E402


def is_complete(out: Path, img_id: str) -> bool:
    return (out / f"{img_id}_final.npz").exists()


def clean_partial(out: Path, img_id: str) -> int:
    n = 0
    for f in (list(out.glob(f"{img_id}.jsonl")) + list(out.glob(f"{img_id}_a*"))
              + list(out.glob(f"{img_id}_final.npz"))):
        f.unlink()
        n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--split", choices=["dev", "test"])
    src.add_argument("--fixtures", action="store_true", help="data/fixtures/ görüntüleri")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-vlm", action="store_true", help="sadece-istatistik ablasyonu")
    ap.add_argument("--limit", type=int, default=None, help="ilk N görüntü")
    ap.add_argument("--max-iter", type=int, default=config.MAX_ITER)
    ap.add_argument("--out-dir", default=None,
                    help="varsayılan: runs/agent ya da --no-vlm ile runs/agent_statsonly")
    args = ap.parse_args(argv)

    ids = list_fixtures() if args.fixtures else load_splits()[args.split]
    if args.limit:
        ids = ids[: args.limit]
    out_dir = args.out_dir or ("runs/agent_statsonly" if args.no_vlm else "runs/agent")
    out = resolve_dir(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    done = skipped = 0
    errors = []
    t0 = time.perf_counter()
    for n, img_id in enumerate(ids, 1):
        if is_complete(out, img_id):
            if args.resume:
                skipped += 1
                continue
        removed = clean_partial(out, img_id)
        try:
            r = run_agent(img_id, use_vlm=not args.no_vlm, max_iter=args.max_iter, out_dir=str(out))
            done += 1
            print(f"[{n}/{len(ids)}] {img_id[:12]} {r['modality']:<4} deneme={r['n_attempts']} "
                  f"final={r['final_attempt']} vlm={r['n_vlm_calls']} {r['seconds']:.1f}s"
                  + (f" (yarım kalmış {removed} dosya silindi)" if removed and args.resume else ""),
                  flush=True)
        except Exception:  # noqa: BLE001 — koşu devam etsin, hata loglansın
            errors.append(img_id)
            with open(out / "errors.log", "a", encoding="utf-8") as fh:
                fh.write(f"=== {img_id}\n{traceback.format_exc()}\n")
            print(f"[{n}/{len(ids)}] {img_id[:12]} HATA (errors.log)", flush=True)

    print(f"Bitti: {done} çalıştı, {skipped} atlandı (resume), {len(errors)} hata, "
          f"{time.perf_counter() - t0:.0f}s. Çıktı: {out}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
