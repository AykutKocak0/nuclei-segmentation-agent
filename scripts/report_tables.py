"""Rapordaki ek tablolar (Aykut). Sadece results/ ve runs/ okur; ajanı çalıştırmaz, ayar değiştirmez.

    python scripts/report_tables.py
      results/paired_tests.csv      sistem çiftleri: ortalama fark, bootstrap %95 GA, Wilcoxon p
      results/agent_behaviour.csv   deneme sayısı, durma nedeni, final deneme, VLM çağrıları, süre
      results/gap_closed.csv        B2 ile B3 arasındaki farkın kapatılan oranı
      results/fix_direction.csv     final ayarının değişim yönüne göre iyileşen / kötüleşen görüntüler

VARSAYIMLAR: bootstrap görüntüler üzerinden 1000 tekrar, seed 0 (ablations.py ile aynı). p değerleri
çoklu karşılaştırma için düzeltilmemiştir. Wilcoxon'da sıfır farklar atılır (scipy varsayılanı).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from scripts.ablations import bootstrap_ci  # noqa: E402
from src.agent import read_jsonl, select_final  # noqa: E402
from src.data import load_splits  # noqa: E402

RESULTS = ROOT / "results"
SUBSETS = ["all", "fluo", "he", "bf"]
PAIRS = [("agent", "b2", "map"), ("agent_statsonly", "b2", "map"), ("agent", "agent_statsonly", "map"),
         ("agent", "agent_iter3", "map"), ("agent_iter3", "agent_iter1", "map"),
         ("agent", "b1", "count_err"), ("b2", "b1", "count_err"), ("agent", "b2", "count_err"),
         ("agent", "agent_statsonly", "count_err")]


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"{name}.csv").set_index("img_id")


def part(df: pd.DataFrame, subset: str) -> pd.DataFrame:
    return df if subset == "all" else df[df["modality"] == subset]


def paired_tests() -> pd.DataFrame:
    recs = []
    for a, b, metric in PAIRS:
        for s in SUBSETS:
            A = part(load(a), s)
            d = (A[metric] - load(b).loc[A.index, metric]).to_numpy(float, copy=True)
            d[np.abs(d) < 1e-12] = 0.0
            lo, hi = bootstrap_ci(d)
            recs.append({"system_a": a, "system_b": b, "metric": metric, "subset": s, "n": len(d),
                         "mean_diff": d.mean(), "ci_low": lo, "ci_high": hi,
                         "n_higher": int((d > 0).sum()), "n_lower": int((d < 0).sum()),
                         "p_value": float(wilcoxon(d).pvalue) if (d != 0).any() else np.nan})
    return pd.DataFrame(recs)


def stop_reason(rows: list) -> str:
    last = rows[-1]
    if last["n_confirmed"] == 0:
        return "no_confirmed_error"
    return "attempt_limit" if last["plan"] is None else "no_option_or_planner_stop"


def behaviour() -> pd.DataFrame:
    sp, recs = load_splits(), []
    for system in ("agent", "agent_statsonly"):
        logs = {i: read_jsonl(ROOT / "runs" / system / f"{i}.jsonl") for i in sp["test"]}
        for s in SUBSETS:
            L = [r for i, r in logs.items() if s == "all" or sp["modality"][i] == s]
            fin, why = [select_final(r) for r in L], [stop_reason(r) for r in L]
            calls = [sum(x["n_vlm_calls"] for x in r) for r in L]
            sec = [sum(x["seconds"] for x in r) for r in L]
            recs.append({"system": system, "subset": s, "n": len(L),
                         "attempts_mean": np.mean([len(r) for r in L]),
                         **{f"attempts_{k}": sum(len(r) == k for r in L) for k in range(1, 6)},
                         **{f"stop_{w}": why.count(w) for w in
                            ("no_confirmed_error", "attempt_limit", "no_option_or_planner_stop")},
                         "final_is_first": sum(f == 1 for f in fin),
                         "final_is_first_multi": sum(f == 1 and len(r) > 1 for f, r in zip(fin, L)),
                         "questions_total": sum(calls), "questions_mean": np.mean(calls),
                         "questions_median": np.median(calls), "seconds_mean": np.mean(sec),
                         "seconds_median": np.median(sec),
                         "route_correct": sum(r[0]["modality"] == sp["modality"][r[0]["img_id"]] for r in L)})
    return pd.DataFrame(recs)


def gap_closed() -> pd.DataFrame:
    s = pd.read_csv(RESULTS / "summary.csv").pivot(index="subset", columns="system", values="map_mean")
    return pd.DataFrame([{"system": a, "subset": q, "b2": s.loc[q, "b2"], "system_map": s.loc[q, a],
                          "b3": s.loc[q, "b3"],
                          "gap_closed": (s.loc[q, a] - s.loc[q, "b2"]) / (s.loc[q, "b3"] - s.loc[q, "b2"])}
                         for a in ("agent", "agent_statsonly") for q in SUBSETS])


def fix_direction() -> pd.DataFrame:
    """Final 1. deneme değilse, ayarların 1. denemeye göre yönü:
    split_fix = min_distance/sigma arttı (parçaları birleştirir), thr_scale artmadı;
    merge_fix = min_distance/sigma azaldı ya da yalnız thr_scale arttı (yapışıkları ayırır);
    lower_threshold = yalnız thr_scale azaldı; mixed = zıt yönlü değişimler birlikte."""
    sp, recs = load_splits(), []
    b2 = load("b2")["map"]
    for system in ("agent", "agent_statsonly"):
        score = load(system)["map"]
        for i in sp["test"]:
            rows = read_jsonl(ROOT / "runs" / system / f"{i}.jsonl")
            first, last = rows[0]["params"], rows[select_final(rows) - 1]["params"]
            if first == last:
                continue
            seed = {np.sign(round(last[k] - first[k], 6)) for k in ("min_distance", "sigma")} - {0}
            thr = np.sign(round(last["thr_scale"] - first["thr_scale"], 6))
            if seed == {1} and thr <= 0:
                kind = "split_fix"
            elif seed == {-1} and thr >= 0 or not seed and thr > 0:
                kind = "merge_fix"
            else:
                kind = "lower_threshold" if not seed and thr < 0 else "mixed"
            d = round(score[i] - b2[i], 9)
            recs.append({"system": system, "subset": sp["modality"][i], "fix": kind, "d": d})
    g = pd.DataFrame(recs).groupby(["system", "subset", "fix"])["d"]
    return g.agg(n="size", n_better=lambda x: int((x > 0).sum()), n_worse=lambda x: int((x < 0).sum()),
                 mean_diff="mean").reset_index()


def main():
    for name, df in (("paired_tests", paired_tests()), ("agent_behaviour", behaviour()),
                     ("gap_closed", gap_closed()), ("fix_direction", fix_direction())):
        df.to_csv(RESULTS / f"{name}.csv", index=False)
        print(f"→ results/{name}.csv\n{df.round(4).to_string(index=False)}\n")


if __name__ == "__main__":
    main()
