"""src/agent.py ve scripts/run_agent.py testleri.

Elif'in (tools) ve Cihat'ın (vlm) modülleri burada SAHTE sürümlerle taklit edilir;
imzalar yol haritası 6. bölümle aynıdır.
"""
import json
import types

import numpy as np
import pytest

import config
from src import agent

JSONL_KEYS = {"img_id", "attempt", "modality", "params", "n_objects", "flags", "confirmed",
              "n_confirmed", "estimated", "n_estimated", "flagged_share", "n_vlm_calls", "vlm_cache_hits", "seconds", "plan"}


def make_fakes(errors_by_md: dict, plan_mode="rule"):
    """errors_by_md: min_distance → o parametreyle kaç merge işareti çıkacağı."""
    def route(img):
        return "fluo"

    def segment(img, modality, params):
        lab = np.zeros(img.shape[:2], np.int32)
        for k in range(1, 6):
            lab[k * 10: k * 10 + 5, 5:10] = k
        lab[0, 0] = 100 + params["min_distance"]   # parametreye bağlı küçük iz
        return lab

    def flag_objects(img, labels, modality):
        md = int(labels[0, 0]) - 100
        n = errors_by_md.get(md, 0)
        return [{"obj_id": i + 1, "type": "merge", "reason": "test", "bbox": (0, 0, 5, 5),
                 "score": float(10 - i), "neighbor_id": 0} for i in range(n)]

    def verify(img, labels, flags, max_q=8):
        out = []
        for j, f in enumerate(sorted(flags, key=lambda f: -f["score"])):
            asked = j < max_q
            out.append(dict(f, asked=asked, confirmed=asked, vlm_answer="MORE" if asked else "",
                            cache_hit=False))
        return out

    def plan(history):
        if plan_mode == "stop":
            return {"action": "stop", "reason": "test"}
        if plan_mode == "same":
            return {"action": "retry", "params": dict(history[-1]["params"])}
        if plan_mode == "clip_dup":   # kırpılınca 3'e düşer → ikinci seferde tekrar
            return {"action": "retry", "params": {"min_distance": -5}}
        md = history[-1]["params"]["min_distance"]
        return {"action": "retry", "params": {"min_distance": md - 2}}

    tools = types.SimpleNamespace(route=route, segment=segment, flag_objects=flag_objects)
    vlm = types.SimpleNamespace(verify=verify, plan=plan)
    return tools, vlm


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "load_image", lambda i: np.zeros((64, 64, 3), np.uint8))
    monkeypatch.setattr(config, "DEFAULT_PARAMS", {"threshold": "otsu", "thr_scale": 1.0,
                                                   "sigma": 1.5, "min_size": 40, "min_distance": 8})

    def _setup(errors_by_md, plan_mode="rule"):
        tools, vlm = make_fakes(errors_by_md, plan_mode)
        monkeypatch.setattr(agent, "tools", tools)
        monkeypatch.setattr(agent, "vlm", vlm)
        return tmp_path
    return _setup


def rows_of(out, img_id="x"):
    return agent.read_jsonl(out / f"{img_id}.jsonl")


def test_stops_when_no_confirmed_errors(setup):
    out = setup({8: 0})
    r = agent.run_agent("x", out_dir=str(out))
    assert r["n_attempts"] == 1 and r["final_attempt"] == 1
    rows = rows_of(out)
    assert set(rows[0]) == JSONL_KEYS
    assert rows[0]["plan"] is None
    assert (out / "x_a1.npz").exists() and (out / "x_final.npz").exists()


def test_loop_improves_and_picks_fewest_confirmed(setup):
    out = setup({8: 4, 6: 2, 4: 0})
    r = agent.run_agent("x", out_dir=str(out))
    rows = rows_of(out)
    assert [row["params"]["min_distance"] for row in rows] == [8, 6, 4]
    assert [row["n_confirmed"] for row in rows] == [4, 2, 0]
    assert r["final_attempt"] == 3 and r["n_vlm_calls"] == 6
    assert rows[0]["plan"]["action"] == "retry" and rows[-1]["plan"] is None
    final = np.load(out / "x_final.npz")["labels"]
    assert np.array_equal(final, np.load(out / "x_a3.npz")["labels"])


def test_max_iter_and_final_selection(setup):
    out = setup({8: 3, 6: 1, 4: 5, 3: 5})   # en iyisi 2. deneme
    r = agent.run_agent("x", max_iter=5, out_dir=str(out))
    assert r["final_attempt"] == 2
    assert r["n_attempts"] == 4             # 8→6→4→3, sonra kırpma 3'te kalır → tekrar → dur
    assert rows_of(out)[-1]["plan"]["agent_note"] == "duplicate_after_clip"


def test_max_q_limits_questions(setup):
    out = setup({8: 12, 6: 0})
    agent.run_agent("x", out_dir=str(out), max_q=8)
    first = rows_of(out)[0]
    assert first["flags"]["merge"] == 12
    assert first["n_vlm_calls"] == 8 and first["confirmed"]["merge"] == 8
    flags = json.loads((out / "x_a1_flags.json").read_text())
    assert sum(f["asked"] for f in flags) == 8


def test_plan_stop(setup):
    out = setup({8: 3}, plan_mode="stop")
    r = agent.run_agent("x", out_dir=str(out))
    assert r["n_attempts"] == 1
    assert rows_of(out)[0]["plan"]["action"] == "stop"


def test_stats_only_confirms_everything(setup):
    out = setup({8: 2, 6: 0})
    r = agent.run_agent("x", use_vlm=False, out_dir=str(out))
    rows = rows_of(out)
    assert rows[0]["n_confirmed"] == 2 and rows[0]["n_vlm_calls"] == 0
    assert r["n_attempts"] == 2


def test_sanitize_params():
    cur = {"threshold": "otsu", "thr_scale": 1.0, "sigma": 1.5, "min_size": 40, "min_distance": 8}
    new = agent.sanitize_params(cur, {"min_distance": 30.6, "sigma": 0.1, "threshold": "bogus",
                                      "foo": 1, "min_size": "x"})
    assert new == {"threshold": "otsu", "thr_scale": 1.0, "sigma": 0.5, "min_size": 40,
                   "min_distance": 25}
    assert isinstance(agent.sanitize_params(cur, {"min_size": 55.7})["min_size"], int)
    assert agent.sanitize_params(cur, {"threshold": "adaptive"})["threshold"] == "adaptive"


def test_select_final_tie_breaks():
    rows = [{"attempt": 1, "n_confirmed": 4, "flagged_share": 0.3},
            {"attempt": 2, "n_confirmed": 1, "flagged_share": 0.2},
            {"attempt": 3, "n_confirmed": 1, "flagged_share": 0.2}]
    assert agent.select_final(rows) == 2


# ---------------- tahminli final seçimi (K7)

def checked(t, n_asked, n_yes, n_rest, rest_confirmed=False):
    return ([{"type": t, "asked": True, "confirmed": i < n_yes} for i in range(n_asked)]
            + [{"type": t, "asked": False, "confirmed": rest_confirmed} for _ in range(n_rest)])


def test_estimate_errors():
    # Cihat'ın örneği: 8 sorudan 7'si onaylı, toplam 45 şüphe → yaklaşık 39
    assert agent.estimate_errors(checked("merge", 8, 7, 37))["merge"] == pytest.approx(39.38)
    # hepsi sorulduysa tahmin = onaylanan
    assert agent.estimate_errors(checked("merge", 5, 2, 0))["merge"] == 2
    # hiç onay yoksa 0
    assert agent.estimate_errors(checked("merge", 8, 0, 20))["merge"] == 0
    # sorulmadan onaylanan tip (STATS_ONLY) olduğu gibi, sorulmayan/onaysız tip (IGNORED) 0
    mixed = checked("split", 0, 0, 6, rest_confirmed=True) + checked("miss", 0, 0, 9)
    assert agent.estimate_errors(mixed) == {"merge": 0, "split": 6, "miss": 0}
    assert agent.estimate_errors([]) == {"merge": 0, "split": 0, "miss": 0}


def test_final_sees_improvement_beyond_question_limit(setup):
    # onaylanan her denemede 8'de takılı; şüphe 40 → 12 → 30: en iyisi 2. deneme
    out = setup({8: 40, 6: 12, 4: 30, 3: 30})
    r = agent.run_agent("x", max_iter=3, out_dir=str(out))
    rows = rows_of(out)
    assert [q["n_confirmed"] for q in rows] == [8, 8, 8]
    assert [q["n_estimated"] for q in rows] == [40, 12, 30]
    assert r["final_attempt"] == 2


def test_estimate_overrides_flagged_share():
    # eski kural 1'i seçerdi (n_confirmed eşit, flagged_share düşük)
    rows = [{"attempt": 1, "n_confirmed": 8, "n_estimated": 20.0, "flagged_share": 0.2},
            {"attempt": 2, "n_confirmed": 8, "n_estimated": 12.0, "flagged_share": 0.3}]
    assert agent.select_final(rows) == 2


def test_stats_only_estimate_equals_confirmed(setup):
    out = setup({8: 12, 5: 0})
    agent.run_agent("x", use_vlm=False, out_dir=str(out))
    first = rows_of(out)[0]
    assert first["n_confirmed"] == 12 and first["n_estimated"] == 12


def test_final_keeps_first_attempt_without_clear_gain():
    def rows(first, second):
        return [{"attempt": 1, "n_confirmed": 0, "n_estimated": first, "flagged_share": 0.3},
                {"attempt": 2, "n_confirmed": 0, "n_estimated": second, "flagged_share": 0.1}]
    assert agent.select_final(rows(20.0, 16.0)) == 1          # yüzde 20 azalma yetmez
    assert agent.select_final(rows(20.0, 15.0)) == 2
    assert agent.select_final(rows(1.0, 0.0)) == 2
    assert agent.select_final(rows(1.0, 1.0)) == 1            # eşitlikte flagged_share'e bakılmaz


def test_run_agent_script_resume(setup, monkeypatch, capsys):
    from scripts import run_agent as script
    out = setup({8: 0})
    monkeypatch.setattr(script, "load_splits", lambda: {"dev": ["a", "b"], "test": []})
    monkeypatch.setattr(script, "run_agent", agent.run_agent)
    # "a" tamamlanmış, "b" yarım kalmış
    agent.run_agent("a", out_dir=str(out))
    (out / "b.jsonl").write_text("{}\n")
    assert script.main(["--split", "dev", "--resume", "--out-dir", str(out)]) == 0
    text = capsys.readouterr().out
    assert "1 çalıştı, 1 atlandı" in text
    assert (out / "b_final.npz").exists()
    assert set(rows_of(out, "b")[0]) == JSONL_KEYS


# ---------------- rule_plan (K5: sadece-istatistik ablasyonunun planlayıcısı)

BASE = {"threshold": "otsu", "thr_scale": 1.0, "sigma": 1.5, "min_size": 40, "min_distance": 8}


def row(params, merge=0, split=0, miss=0):
    return {"params": dict(params), "confirmed": {"merge": merge, "split": split, "miss": miss}}


def test_rule_plan_directions():
    assert agent.rule_plan([row(BASE, merge=3)])["params"]["min_distance"] == 5
    assert agent.rule_plan([row(BASE, split=2)])["params"]["min_distance"] == 11
    assert agent.rule_plan([row(BASE, miss=1)])["params"]["thr_scale"] == pytest.approx(0.9)
    # baskın tip en çok onaylanan
    assert agent.rule_plan([row(BASE, merge=1, split=4)])["params"]["min_distance"] == 11


def test_rule_plan_avoids_tried_and_clips():
    tried = dict(BASE, min_distance=5)
    out = agent.rule_plan([row(tried), row(BASE, merge=2)])
    assert out["params"]["min_distance"] == 8 and out["params"]["sigma"] == 1.0
    at_min = dict(BASE, min_distance=3)        # 3 − 3 → 3'e kırpılır, değişmez → sigma
    out = agent.rule_plan([row(at_min, merge=1)])
    assert out["params"] == dict(at_min, sigma=1.0)


def test_rule_plan_adaptive_miss_and_stop():
    adaptive = dict(BASE, threshold="adaptive")
    assert agent.rule_plan([row(adaptive, miss=2)])["action"] == "stop"
    assert agent.rule_plan([row(BASE)])["action"] == "stop"
    out = agent.rule_plan([row(dict(BASE, thr_scale=0.7), miss=1)])
    assert out["params"]["threshold"] == "adaptive"


def test_stats_only_runs_without_vlm_module(setup, monkeypatch):
    out = setup({8: 2, 5: 0})
    monkeypatch.setattr(agent, "vlm", None)    # CPU: vlm modülü yok
    r = agent.run_agent("x", use_vlm=False, out_dir=str(out))
    rows = rows_of(out)
    assert r["n_attempts"] == 2 and rows[1]["params"]["min_distance"] == 5
    assert rows[0]["plan"]["action"] == "retry"


def test_cache_hits_are_counted(setup, monkeypatch):
    out = setup({8: 3, 6: 0})
    orig = agent.vlm.verify
    monkeypatch.setattr(agent.vlm, "verify",
                        lambda *a, **k: [dict(f, cache_hit=True) for f in orig(*a, **k)])
    agent.run_agent("x", out_dir=str(out))
    assert rows_of(out)[0]["vlm_cache_hits"] == 3
