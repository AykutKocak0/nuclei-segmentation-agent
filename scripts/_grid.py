"""B2 / B3 / DEFAULT_PARAMS seçimi için ortak grid yardımcıları (Elif, E4 + E5).

Grid: 150 kombinasyon. Yol haritasındaki 72'lik grid, en iyi değer kenarda
(sigma 1.0, thr_scale 0.85) kaldığı için sigma 0.5 ve 0.75, thr_scale 0.7 ile genişletildi.
VARSAYIMLAR (kural 6):
  G1. Ön işleme parametrelere bağlı değildir; görüntü başına bir kez hesaplanıp bütün
      kombinasyonlarda tekrar kullanılır. Segmentasyonun kendisi tools.segment()'tir.
  G2. Hattın kullandığı modalite route() kararıdır (ajanla aynı). CSV'deki modality sütunu
      ise splits.json'daki gerçek etikettir (evaluate_runs.py ile aynı).
  G3. thr_scale sadece Otsu'da geçerlidir; adaptive satırlarında 1.0 yazılır (etkisiz).
  G4. Eşitlikte grid sırasındaki ilk kombinasyon seçilir.
"""
from __future__ import annotations

import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):  # Windows konsolunda Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src import tools  # noqa: E402
from src.data import data_dir, load_gt, load_image, load_splits  # noqa: E402
from src.metrics import evaluate  # noqa: E402

COLUMNS = ["img_id", "modality", "map", "f1_05", "count_err", "n_pred", "n_gt"]
SIGMAS = (0.5, 0.75, 1.0, 1.5, 2.0)
MIN_DISTANCES = (3, 5, 8, 11, 14, 20)
THR_SCALES = (0.7, 0.85, 1.0, 1.15)
MIN_SIZE = 40


def param_grid() -> list:
    thr = [("otsu", s) for s in THR_SCALES] + [("adaptive", 1.0)]          # G3
    return [{"threshold": t, "thr_scale": s, "sigma": sg, "min_size": MIN_SIZE, "min_distance": d}
            for t, s in thr for sg in SIGMAS for d in MIN_DISTANCES]


def score_image(job) -> list:
    """(img_id, params listesi) -> her parametre seti için evaluate() sözlüğü."""
    img_id, params_list = job
    img = load_image(img_id)
    with warnings.catch_warnings():          # load_gt'nin örtüşme uyarısı (README'de belgeli)
        warnings.simplefilter("ignore")
        gt = load_gt(img_id)
    modality = tools.route(img)                                             # G2
    pre = tools.preprocess(img, modality)
    original = tools.preprocess
    tools.preprocess = lambda *_: pre                                       # G1
    try:
        return [evaluate(tools.segment(img, modality, p), gt) for p in params_list]
    finally:
        tools.preprocess = original


def score_images(ids: list, params_list: list, workers: int | None = None) -> dict:
    """{img_id: [evaluate sözlükleri]}; görüntüler paralel işlenir."""
    missing = [i for i in ids if not (data_dir() / i / "images" / f"{i}.png").exists()]
    if missing:
        raise SystemExit(f"{len(missing)}/{len(ids)} görüntü {data_dir()} altında yok. "
                         "Veriyi README'deki komutlarla indirin.")
    out = {}
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as ex:
        for n, (i, r) in enumerate(zip(ids, ex.map(score_image, [(i, params_list) for i in ids])), 1):
            out[i] = r
            if n % 10 == 0 or n == len(ids):
                print(f"{n}/{len(ids)} görüntü", flush=True)
    return out


def print_summary(df):
    g = df.groupby("modality")[["map", "f1_05", "count_err"]].mean()
    g.loc["all"] = df[["map", "f1_05", "count_err"]].mean()
    print(g.round(3).to_string())


__all__ = ["ROOT", "COLUMNS", "param_grid", "score_images", "load_splits", "print_summary"]
