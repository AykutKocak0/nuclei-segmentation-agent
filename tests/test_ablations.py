"""scripts/ablations.py ve scripts/evaluate_runs.py testleri (sentetik loglarla)."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts import ablations, evaluate_runs

IMG_IDS = ["i1", "i2", "i3", "i4"]
MODS = {"i1": "fluo", "i2": "fluo", "i3": "bf", "i4": "he"}


def gt_of(img_id):
    g = np.zeros((20, 20), np.int32)
    g[2:8, 2:8] = 1
    g[10:16, 10:16] = 2
    return g


def write_run(run_dir, img_id, attempts):
    """attempts: (n_confirmed, flagged_share, labels) listesi."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / f"{img_id}.jsonl", "w") as fh:
        for k, (nc, fs, lab) in enumerate(attempts, 1):
            np.savez_compressed(run_dir / f"{img_id}_a{k}.npz", labels=lab)
            fh.write(json.dumps({"img_id": img_id, "attempt": k, "n_confirmed": nc,
                                 "flagged_share": fs, "n_vlm_calls": 2, "seconds": 1.0}) + "\n")
    best = min(range(len(attempts)), key=lambda i: (attempts[i][0], attempts[i][1], i))
    np.savez_compressed(run_dir / f"{img_id}_final.npz", labels=attempts[best][2])


@pytest.fixture
def env(tmp_path, monkeypatch):
    perfect = gt_of("x")
    merged = perfect.copy()
    merged[merged == 2] = 1
    empty = np.zeros_like(perfect)
    run = tmp_path / "runs" / "agent"
    # 1. deneme kötü (merge), 2. deneme iyi → iter1 ile agent farklı
    for i in IMG_IDS:
        write_run(run, i, [(2, 0.5, merged), (0, 0.0, perfect)])
    stats = tmp_path / "runs" / "agent_statsonly"
    for i in IMG_IDS:
        write_run(stats, i, [(1, 0.5, empty)])
    results = tmp_path / "results"
    results.mkdir()
    splits = {"seed": 0, "dev": IMG_IDS, "test": IMG_IDS, "modality": MODS}
    monkeypatch.setattr(evaluate_runs, "load_gt", gt_of)
    monkeypatch.setattr(ablations, "load_splits", lambda: splits)
    monkeypatch.setattr(ablations, "RESULTS", results)
    return tmp_path, run, stats, results


def test_evaluate_run_dir(env):
    _, run, _, _ = env
    df = evaluate_runs.evaluate_run_dir(run, IMG_IDS + ["missing"], MODS)
    assert list(df.columns) == evaluate_runs.COLUMNS
    assert len(df) == 4 and (df["map"] == 1.0).all()
    assert (df["n_attempts"] == 2).all() and (df["n_vlm_calls"] == 4).all()


def test_first_k_filter_uses_only_first_attempts(env):
    _, run, _, _ = env
    df1 = evaluate_runs.evaluate_run_dir(run, IMG_IDS, MODS, rows_filter=ablations.first_k_filter(1))
    assert (df1["n_attempts"] == 1).all()
    assert (df1["map"] < 1.0).all()          # 1. deneme merge'lü


def test_bootstrap_ci():
    x = np.linspace(0, 1, 50)
    lo, hi = ablations.bootstrap_ci(x)
    assert lo < x.mean() < hi
    assert all(np.isnan(v) for v in ablations.bootstrap_ci([np.nan]))


def test_full_test_pipeline(env):
    tmp, run, _, results = env
    pd.DataFrame({"img_id": IMG_IDS, "modality": [MODS[i] for i in IMG_IDS],
                  "map": [0.2, 0.3, 0.1, 0.4], "f1_05": [0.5] * 4, "count_err": [1] * 4,
                  "n_pred": [1] * 4, "n_gt": [2] * 4}).to_csv(results / "b2.csv", index=False)
    pd.DataFrame({"img_id": IMG_IDS, "modality": [MODS[i] for i in IMG_IDS],
                  "map": [np.nan] * 4, "f1_05": [np.nan] * 4, "count_err": [3] * 4,
                  "n_pred": [5] * 4, "n_gt": [2] * 4}).to_csv(results / "b1.csv", index=False)
    evaluate_runs.evaluate_run_dir(run, IMG_IDS, MODS).to_csv(results / "agent.csv", index=False)
    ablations.main(["--agent-dir", str(run)])

    s = pd.read_csv(results / "summary.csv")
    assert set(s["system"]) >= {"b1", "b2", "agent", "agent_iter1", "agent_iter3"}
    row = s[(s["system"] == "agent") & (s["subset"] == "all")].iloc[0]
    assert row["map_mean"] == 1.0 and row["n_images"] == 4
    assert s[(s["system"] == "b1")]["map_mean"].isna().all()
    assert set(s[s["system"] == "agent"]["subset"]) == {"all", "fluo", "bf", "he"}
    w = pd.read_csv(results / "wilcoxon.csv")
    assert w.loc[w["subset"] == "all", "n_better"].iloc[0] == 4
    assert (results / "figures" / "map_by_system.png").exists()
    assert (results / "figures" / "map_by_iteration.png").exists()


def test_dev_comparison(env, capsys):
    _, run, stats, results = env
    ablations.main(["--split", "dev", "--agent-dir", str(run), "--statsonly-dir", str(stats)])
    d = pd.read_csv(results / "dev_comparison.csv").set_index("system")
    assert d.loc["agent", "map_mean"] == 1.0
    assert d.loc["agent_statsonly", "map_mean"] == 0.0
    assert d.loc["b2", "map_mean"] < 1.0
    assert "kod dondurmaya devam" in capsys.readouterr().out
