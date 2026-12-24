"""src/vlm.py testleri (Cihat). GPU gerektirmez: sahte arka uçlarla çalışır.

    VLM_BACKEND=stub python -m pytest tests/test_vlm.py -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import vlm  # noqa: E402


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("VLM_CACHE", str(tmp_path / "cache.json"))
    vlm._CACHE = None
    vlm._CACHE_DIRTY = 0
    vlm.reset_stats()
    monkeypatch.setattr(vlm, "STATS_ONLY_TYPES", set())
    # Testler seçilen ayardan bağımsız: tüm tipler sorulur, sabit şablonlar kullanılır.
    monkeypatch.setattr(vlm, "IGNORED_TYPES", set())
    monkeypatch.setattr(vlm, "ACTIVE_VARIANT", {"merge": 1, "split": 1, "miss": 0})
    vlm.use_stub()
    yield


def scene():
    img = np.zeros((80, 80, 3), np.uint8)
    lab = np.zeros((80, 80), np.int32)
    lab[10:30, 10:30] = 1
    lab[40:70, 40:60] = 2
    img[lab > 0] = 200
    return img, lab


def hist(confirmed, params=None, attempt=1):
    p = params or {"threshold": "otsu", "thr_scale": 1.0, "sigma": 1.5, "min_size": 40, "min_distance": 8}
    return {"attempt": attempt, "params": p, "n_objects": 10,
            "confirmed": {"merge": confirmed[0], "split": confirmed[1], "miss": confirmed[2]}}


# ---------------------------------------------------------------- vlm_ask + cache
def test_cache_hit_and_persist(tmp_path):
    calls = []
    vlm.set_backend(lambda ims, p, n: calls.append(1) or "MORE", "fake")
    img, _ = scene()
    assert vlm.vlm_ask([img], "q") == "MORE"
    assert vlm.vlm_ask([img], "q") == "MORE"
    assert len(calls) == 1 and vlm.stats()["cache_hits"] == 1 and vlm.stats()["calls"] == 2
    vlm.flush_cache()
    assert os.path.exists(os.environ["VLM_CACHE"])
    vlm._CACHE = None                                     # yeni oturum gibi
    assert vlm.vlm_ask([img], "q") == "MORE" and len(calls) == 1


def test_cache_key_depends_on_image_and_prompt():
    calls = []
    vlm.set_backend(lambda ims, p, n: calls.append(1) or "ONE", "fake")
    img, _ = scene()
    img2 = img.copy(); img2[0, 0] = 1
    vlm.vlm_ask([img], "q"); vlm.vlm_ask([img2], "q"); vlm.vlm_ask([img], "q2")
    assert len(calls) == 3


def test_stub_not_cached():
    img, _ = scene()
    vlm.vlm_ask([img], "q")
    assert vlm._CACHE is None or len(vlm._CACHE) == 0


# ---------------------------------------------------------------- count_nuclei
@pytest.mark.parametrize("ans,exp", [("42", 42), ("There are 17 nuclei.", 17), ("many", -1), ("", -1)])
def test_count_nuclei_parse(ans, exp):
    vlm.set_backend(lambda ims, p, n: ans, "fake-" + ans)
    img, _ = scene()
    assert vlm.count_nuclei(img) == exp


def test_count_nuclei_limits_pixels():
    seen = {}
    vlm.set_backend(lambda ims, p, n: seen.setdefault("size", ims[0].size) and "3", "fake-size")
    big = np.zeros((2000, 2000, 3), np.uint8)
    vlm.count_nuclei(big)
    w, h = seen["size"]
    assert w * h <= vlm.FULL_IMAGE_MAX_PIXELS


# ---------------------------------------------------------------- parse_answer
@pytest.mark.parametrize("t,ans,exp", [
    ("merge", "MORE", True), ("merge", "one.", False), ("merge", "More than one", True),
    ("merge", "I think MORE", True), ("split", "SAME", True), ("split", "Different", False),
    ("miss", "Yes", True), ("miss", "no", False), ("miss", "", None), ("merge", "maybe", None)])
def test_parse_answer(t, ans, exp):
    assert vlm.parse_answer(t, ans) == exp


# ---------------------------------------------------------------- verify
def test_verify_order_maxq_and_fields():
    img, lab = scene()
    flags = [{"obj_id": 1, "type": "merge", "reason": "", "bbox": (10, 10, 30, 30), "score": 0.5, "neighbor_id": 0},
             {"obj_id": 2, "type": "merge", "reason": "", "bbox": (40, 40, 70, 60), "score": 3.0, "neighbor_id": 0},
             {"obj_id": 0, "type": "miss", "reason": "", "bbox": (0, 60, 15, 79), "score": 1.0, "neighbor_id": 0}]
    vlm.set_backend(lambda ims, p, n: "MORE" if "red" in p else "NO", "fake-v")
    out = vlm.verify(img, lab, flags, max_q=2)
    assert [f["obj_id"] for f in out] == [1, 2, 0]           # sıra korunur
    assert flags[0].get("asked") is None                     # girdi değişmez
    asked = {f["obj_id"]: f["asked"] for f in out}
    assert asked == {1: False, 2: True, 0: True}             # en yüksek skorlu 2 işaret
    assert out[1]["confirmed"] is True and out[2]["confirmed"] is False
    assert out[0]["confirmed"] is False and out[0]["vlm_answer"] == ""


def test_verify_stats_only_types():
    img, lab = scene()
    vlm.STATS_ONLY_TYPES.add("split")
    flags = [{"obj_id": 1, "type": "split", "reason": "", "bbox": (10, 10, 30, 30), "score": 9, "neighbor_id": 2}]
    out = vlm.verify(img, lab, flags, max_q=8)
    assert out[0]["asked"] is False and out[0]["confirmed"] is True


def test_fallback_render_size():
    img, lab = scene()
    f = {"obj_id": 1, "type": "split", "bbox": (10, 10, 30, 30), "score": 1, "neighbor_id": 2}
    assert vlm._fallback_render(img, lab, f).size == (224, 224)


# ---------------------------------------------------------------- plan (kural tabanlı)
def test_plan_stop_when_no_errors():
    assert vlm.plan([hist((0, 0, 0))])["action"] == "stop"


def test_rule_plan_merge_decreases_min_distance():
    d = vlm.plan([hist((4, 1, 0))])
    assert d["action"] == "retry" and d["params"]["min_distance"] == 6 and d["params"]["thr_scale"] == 1.15


def test_rule_plan_split_increases_min_distance():
    d = vlm.plan([hist((0, 3, 0))])
    assert d["params"]["min_distance"] == 11


def test_rule_plan_miss_lowers_thr_scale():
    d = vlm.plan([hist((0, 0, 2))])
    assert d["params"]["thr_scale"] == 0.9


def test_rule_plan_respects_ranges_and_avoids_repeats():
    p = {"threshold": "otsu", "thr_scale": 1.3, "sigma": 0.5, "min_size": 40, "min_distance": 3}
    d = vlm.plan([hist((5, 0, 0), p)])
    assert d["action"] == "stop"                              # bütün hamleler aralık sınırında
    h = [hist((5, 0, 0), {**p, "min_distance": 9, "sigma": 1.5}, 1),
         hist((5, 0, 0), {**p, "min_distance": 6, "sigma": 1.5}, 2)]
    d = vlm.plan(h)
    assert d["action"] == "retry"
    assert vlm._pkey(d["params"]) not in {vlm._pkey(x["params"]) for x in h}


# ---------------------------------------------------------------- plan (LLM yolu, sahte cevaplarla)
def llm(answer):
    vlm.set_backend(lambda ims, p, n: answer, "fake-llm-" + str(hash(answer)))


def test_llm_plan_picks_listed_option():
    h = [hist((3, 0, 0))]
    opts = vlm.plan_options(h)
    for n in range(1, len(opts) + 1):
        llm(str(n))
        d = vlm.plan(h, use_llm=True)
        assert d["action"] == "retry" and d["params"] == opts[n - 1][0]
    llm("0")
    assert vlm.plan(h, use_llm=True) == {"action": "stop", "reason": "planlayıcı durdurdu"}


def test_plan_options_never_move_the_wrong_way():
    base = vlm.clip_params(hist((1, 0, 0))["params"])
    for q, _ in vlm.plan_options([hist((5, 0, 0))]):          # merge: ayırmayı artırır
        assert q["min_distance"] <= base["min_distance"] and q["sigma"] <= base["sigma"]
        assert q["thr_scale"] >= base["thr_scale"]
    for q, _ in vlm.plan_options([hist((0, 5, 0))]):          # split: ayırmayı azaltır
        assert q["min_distance"] >= base["min_distance"] and q["sigma"] >= base["sigma"]


def test_plan_options_start_from_best_attempt():
    p2 = {"threshold": "otsu", "thr_scale": 1.0, "sigma": 1.5, "min_size": 40, "min_distance": 6}
    h = [hist((2, 0, 0), attempt=1), hist((9, 0, 0), p2, 2)]
    base = vlm.clip_params(h[0]["params"])
    assert all(vlm._pkey(q) != vlm._pkey(p2) for q, _ in vlm.plan_options(h))
    assert vlm.plan_options(h)[0][0]["min_distance"] == base["min_distance"] - 2


@pytest.mark.parametrize("answer", ["not json", '{"action": "retry"}', '{"action": "jump"}',
                                    '{"action": "retry", "params": {"min_distance": 8}}',
                                    '{"action": "retry", "params": {"sigma": "abc"}}'])
def test_llm_plan_invalid_becomes_stop(answer):
    llm(answer)
    assert vlm.plan([hist((3, 0, 0))], use_llm=True)["action"] == "stop"


def test_plan_options_skip_tried():
    h = [hist((3, 0, 0), attempt=1),
         hist((3, 0, 0), {"threshold": "otsu", "thr_scale": 1.0, "sigma": 1.5, "min_size": 40, "min_distance": 5}, 2)]
    assert not {vlm._pkey(q) for q, _ in vlm.plan_options(h)} & {vlm._pkey(x["params"]) for x in h}


def test_plan_prompt_contains_history():
    s = vlm._plan_prompt([hist((3, 1, 0))])
    assert '"merge": 3' in s and "min_distance" in s


# ---------------------------------------------------------------- miss kırpıntısı: show_others
def test_verify_passes_show_others_for_miss_only():
    img, lab = scene()
    seen = []
    def render(img, labels, flag, show_others=False):
        seen.append((flag["type"], show_others))
        return vlm._fallback_render(img, labels, flag, show_others)
    flags = [{"obj_id": 0, "type": "miss", "reason": "", "bbox": (0, 60, 15, 79), "score": 2, "neighbor_id": 0},
             {"obj_id": 1, "type": "merge", "reason": "", "bbox": (10, 10, 30, 30), "score": 1, "neighbor_id": 0}]
    vlm.verify(img, lab, flags, max_q=8, render=render)
    assert seen == [("miss", True), ("merge", False)]


def test_verify_works_with_renderer_without_show_others():
    img, lab = scene()
    flags = [{"obj_id": 0, "type": "miss", "reason": "", "bbox": (0, 60, 15, 79), "score": 2, "neighbor_id": 0}]
    out = vlm.verify(img, lab, flags, render=lambda i, l, f: vlm._fallback_render(i, l, f))
    assert out[0]["asked"] is True


def test_fallback_show_others_draws_yellow():
    img, lab = scene()
    f = {"obj_id": 0, "type": "miss", "bbox": (35, 35, 75, 65), "score": 1, "neighbor_id": 0}
    a = np.asarray(vlm._fallback_render(img, lab, f, show_others=True))
    assert ((a[..., 0] > 200) & (a[..., 1] > 180) & (a[..., 2] < 60)).any()


def test_verify_cache_hit_field():
    img, lab = scene()
    vlm.set_backend(lambda ims, p, n: "MORE", "fake-cache")
    flags = [{"obj_id": 1, "type": "merge", "reason": "", "bbox": (10, 10, 30, 30), "score": 1, "neighbor_id": 0},
             {"obj_id": 2, "type": "merge", "reason": "", "bbox": (40, 40, 70, 60), "score": 0.5, "neighbor_id": 0}]
    first = vlm.verify(img, lab, flags, max_q=1)
    second = vlm.verify(img, lab, flags, max_q=1)
    assert [f["cache_hit"] for f in first] == [False, False]
    assert [f["cache_hit"] for f in second] == [True, False]


# ---------------------------------------------------------------- sayma şablonları ve yok sayılan tipler
@pytest.mark.parametrize("t,v,ans,exp", [
    ("merge", 3, "3", True), ("merge", 3, "There is 1 nucleus.", False), ("merge", 3, "two", None),
    ("split", 2, "1", True), ("split", 2, "2", False),
    ("miss", 3, "0", False), ("miss", 3, "1", True),
    ("merge", 2, "MORE", True), ("miss", 2, "NO", False)])
def test_parse_count_and_new_variants(t, v, ans, exp):
    assert vlm.parse_answer(t, ans, v) == exp


def test_verify_ignored_types():
    img, lab = scene()
    vlm.IGNORED_TYPES.add("miss")
    try:
        vlm.set_backend(lambda ims, p, n: "YES", "fake-ign")
        flags = [{"obj_id": 0, "type": "miss", "reason": "", "bbox": (0, 60, 15, 79), "score": 9, "neighbor_id": 0}]
        out = vlm.verify(img, lab, flags)
        assert out[0]["asked"] is False and out[0]["confirmed"] is False
    finally:
        vlm.IGNORED_TYPES.clear()


def test_active_variants_exist():
    for t, v in vlm.ACTIVE_VARIANT.items():
        assert 0 <= v < len(vlm.QUESTION_VARIANTS[t])


def test_plan_uses_estimated_counts():
    h = {"attempt": 1, "n_objects": 100, "params": dict(vlm.clip_params({"threshold": "otsu", "thr_scale": 0.85,
         "sigma": 1.0, "min_size": 40, "min_distance": 8})), "confirmed": {"merge": 7, "split": 14, "miss": 0}}
    assert vlm.plan([h], use_llm=False)["params"]["min_distance"] == 11              # split baskın
    h["estimated"] = {"merge": 39, "split": 14, "miss": 0}
    assert vlm.plan([h], use_llm=False)["params"]["min_distance"] == 6               # merge baskın
    assert '"merge": 39' in vlm._plan_prompt([h])
