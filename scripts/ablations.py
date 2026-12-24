"""Ablasyonlar ve sonuç tabloları (Aykut, A4 + A5).

Test (Gün 5 / A5):
    python scripts/ablations.py
      1. runs/agent loglarından agent_iter1 ve agent_iter3 (yeniden çalıştırmadan)
      2. results/summary.csv: sistemler × (all, fluo, bf, he), bootstrap %95 güven aralığı
      3. results/wilcoxon.csv: ajan ile B2 arasında görüntü bazında eşleştirilmiş Wilcoxon
      4. results/figures/: sistemlere göre mAP, iterasyon sayısına göre mAP

Dev (Gün 4 / A4 → Karar 3):
    python scripts/ablations.py --split dev
      results/dev_comparison.csv: ajan, sadece-istatistik ve B2 (dev).

VARSAYIMLAR:
  V1. Dev'de B2 skoru, ajanın 1. denemesinden (DEFAULT_PARAMS ile) hesaplanır: tanım gereği
      aynı hat ve aynı parametreler. Elif dev için ayrı bir B2 csv'si verirse --b2-dev ile kullanılır.
  V2. Bootstrap: görüntüler üzerinden 1000 yeniden örnekleme, seed 0, yüzdelik (%2.5, %97.5).
  V3. Wilcoxon çıktısı results/wilcoxon.csv (yol haritasında dosya adı belirtilmemiş).
      Farkların hepsi 0 ise test tanımsızdır; p_value boş bırakılır.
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

import config  # noqa: E402
from scripts.evaluate_runs import evaluate_run_dir  # noqa: E402
from src.agent import attempt_paths, resolve_dir, select_final  # noqa: E402
from src.data import load_splits  # noqa: E402

SYSTEMS = ["b1", "b2", "b3", "agent", "agent_statsonly", "agent_iter1", "agent_iter3"]
SUBSETS = ["all", "fluo", "bf", "he"]
RESULTS = ROOT / "results"


def first_k_filter(k: int):
    """İterasyon ablasyonu: sadece ilk k denemeye bakarak final seçim kuralı."""
    def f(rows, run_dir, img_id):
        rows = rows[:k]
        npz, _ = attempt_paths(run_dir, img_id, select_final(rows))
        return rows, npz
    return f


def bootstrap_ci(x: np.ndarray, n_boot: int = 1000, seed: int = config.SEED) -> tuple:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(tables: dict) -> pd.DataFrame:
    recs = []
    for system, df in tables.items():
        for subset in SUBSETS:
            d = df if subset == "all" else df[df["modality"] == subset]
            if len(d) == 0:
                continue
            maps = pd.to_numeric(d["map"], errors="coerce")
            lo, hi = bootstrap_ci(maps.values)
            recs.append({"system": system, "subset": subset,
                         "map_mean": maps.mean(), "map_ci_low": lo, "map_ci_high": hi,
                         "f1_mean": pd.to_numeric(d["f1_05"], errors="coerce").mean(),
                         "count_err_mean": d["count_err"].mean(), "n_images": len(d)})
    return pd.DataFrame(recs, columns=["system", "subset", "map_mean", "map_ci_low", "map_ci_high",
                                       "f1_mean", "count_err_mean", "n_images"])


def wilcoxon_table(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str) -> pd.DataFrame:
    from scipy.stats import wilcoxon
    m = a[["img_id", "modality", "map"]].merge(b[["img_id", "map"]], on="img_id",
                                               suffixes=("_a", "_b"))
    recs = []
    for subset in SUBSETS:
        d = m if subset == "all" else m[m["modality"] == subset]
        if len(d) == 0:
            continue
        diff = d["map_a"] - d["map_b"]
        stat = p = np.nan
        if (diff != 0).any():
            res = wilcoxon(d["map_a"], d["map_b"])
            stat, p = float(res.statistic), float(res.pvalue)
        recs.append({"system_a": name_a, "system_b": name_b, "subset": subset, "n": len(d),
                     "mean_diff": diff.mean(), "median_diff": diff.median(),
                     "n_better": int((diff > 0).sum()), "n_worse": int((diff < 0).sum()),
                     "statistic": stat, "p_value": p})
    return pd.DataFrame(recs)


def plot_figures(summary: pd.DataFrame, out_dir: Path) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    s = summary[(summary["subset"] == "all") & summary["map_mean"].notna()]
    order = [x for x in SYSTEMS if x in set(s["system"])]
    if order:
        s = s.set_index("system").loc[order]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        err = np.vstack([s["map_mean"] - s["map_ci_low"], s["map_ci_high"] - s["map_mean"]])
        ax.bar(order, s["map_mean"], yerr=err, capsize=4, color="#4C72B0")
        ax.set_ylabel("DSB mAP (ortalama, %95 GA)")
        ax.set_title("Sistemlere göre mAP (test)")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        f = out_dir / "map_by_system.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        written.append(f)

    it = [(k, n) for k, n in ((1, "agent_iter1"), (3, "agent_iter3"), (5, "agent")) if n in set(s.index)]
    if len(it) >= 2:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ks = [k for k, _ in it]
        ms = [s.loc[n, "map_mean"] for _, n in it]
        lo = [s.loc[n, "map_ci_low"] for _, n in it]
        hi = [s.loc[n, "map_ci_high"] for _, n in it]
        ax.plot(ks, ms, "o-", color="#4C72B0")
        ax.fill_between(ks, lo, hi, alpha=0.2, color="#4C72B0")
        ax.set_xticks(ks)
        ax.set_xlabel("En fazla deneme sayısı")
        ax.set_ylabel("DSB mAP")
        ax.set_title("İterasyon sayısına göre mAP (test)")
        fig.tight_layout()
        f = out_dir / "map_by_iteration.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        written.append(f)
    return written


def run_test(args):
    splits = load_splits()
    agent_dir = resolve_dir(args.agent_dir)
    for k in (1, 3):
        df = evaluate_run_dir(agent_dir, splits["test"], splits["modality"],
                              rows_filter=first_k_filter(k))
        if len(df):
            df.to_csv(RESULTS / f"agent_iter{k}.csv", index=False)
            print(f"agent_iter{k}: {len(df)} görüntü → results/agent_iter{k}.csv")

    tables = {}
    for system in SYSTEMS:
        f = RESULTS / f"{system}.csv"
        if f.exists():
            tables[system] = pd.read_csv(f)
    missing = [s for s in SYSTEMS if s not in tables]
    if missing:
        print("Eksik sonuç dosyaları (atlandı):", ", ".join(missing))
    summary = summarize(tables)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    print("→ results/summary.csv")
    print(summary[summary["subset"] == "all"].round(3).to_string(index=False))

    if "agent" in tables and "b2" in tables:
        w = wilcoxon_table(tables["agent"], tables["b2"], "agent", "b2")
        w.to_csv(RESULTS / "wilcoxon.csv", index=False)
        print("→ results/wilcoxon.csv")
        print(w.round(4).to_string(index=False))

    for f in plot_figures(summary, RESULTS / "figures"):
        print(f"→ {f}")


def run_dev(args):
    splits = load_splits()
    dev, mod = splits["dev"], splits["modality"]
    agent_dir = resolve_dir(args.agent_dir)
    tables = {"agent": evaluate_run_dir(agent_dir, dev, mod),
              "agent_statsonly": evaluate_run_dir(resolve_dir(args.statsonly_dir), dev, mod)}
    if args.b2_dev:
        tables["b2"] = pd.read_csv(args.b2_dev)
    else:  # V1
        tables["b2"] = evaluate_run_dir(agent_dir, dev, mod, rows_filter=first_k_filter(1))
    recs = []
    for name, df in tables.items():
        recs.append({"system": name, "map_mean": df["map"].mean(), "f1_mean": df["f1_05"].mean(),
                     "count_err_mean": df["count_err"].mean(), "n_images": len(df)})
    out = pd.DataFrame(recs)
    out.to_csv(RESULTS / "dev_comparison.csv", index=False)
    print(out.round(3).to_string(index=False))
    print("→ results/dev_comparison.csv")
    a, b = out.set_index("system").loc["agent", "map_mean"], out.set_index("system").loc["b2", "map_mean"]
    if np.isnan(a) or np.isnan(b):
        print("Karar 3: veri eksik.")
    elif a < b:
        print("Karar 3: Ajan dev'de B2'den KÖTÜ → plan promptu ve işaretleme eşikleri gözden geçirilmeli.")
    else:
        print("Karar 3: Ajan dev'de B2'den kötü değil → kod dondurmaya devam.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--agent-dir", default="runs/agent")
    ap.add_argument("--statsonly-dir", default="runs/agent_statsonly")
    ap.add_argument("--b2-dev", default=None, help="dev için ayrı B2 csv'si (V1)")
    args = ap.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (run_dev if args.split == "dev" else run_test)(args)


if __name__ == "__main__":
    main()
