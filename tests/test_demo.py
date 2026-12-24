"""Demo testleri (Elif, E7). Gradio gerektirmez: arayüz build_ui() içinde yüklenir."""
import numpy as np

from demo import app


def _items():
    labels = np.zeros((64, 64), np.int32)
    labels[5:25, 5:25], labels[35:55, 35:55] = 1, 2
    flags = [{"obj_id": 1, "type": "merge", "reason": "r", "bbox": [5, 5, 25, 25], "score": 2.0,
              "neighbor_id": 0, "asked": True, "confirmed": True, "vlm_answer": "MORE"},
             {"obj_id": 0, "type": "miss", "reason": "r", "bbox": [40, 5, 50, 15], "score": 1.0,
              "neighbor_id": 0, "asked": False, "confirmed": False, "vlm_answer": ""}]
    p = {"threshold": "otsu", "thr_scale": 0.85, "sigma": 1.0, "min_size": 40, "min_distance": 8}

    def row(k, n, params, plan):
        return {"attempt": k, "params": params, "n_objects": 2, "n_vlm_calls": 1, "n_confirmed": n,
                "flags": {"merge": 1, "split": 0, "miss": 1}, "flagged_share": 1.0,
                "confirmed": {"merge": n, "split": 0, "miss": 0}, "plan": plan}
    p2 = {**p, "min_distance": 5}
    return [{"row": row(1, 1, p, {"action": "retry", "params": p2}), "labels": labels, "flags": flags},
            {"row": row(2, 0, p2, None), "labels": labels, "flags": []}]


def test_overlay_colors():
    it = _items()[0]
    out = np.array(app.overlay(np.full((64, 64, 3), 90, np.uint8), it["labels"], it["flags"]))
    assert max(out.shape[:2]) == app.VIEW
    for color in (app.RED, app.GREEN, app.CYAN):
        assert (out == color).all(axis=-1).any()


def test_gallery_shows_only_asked():
    it = _items()[0]
    g = app.crop_gallery(np.full((64, 64, 3), 90, np.uint8), it["labels"], it["flags"])
    assert len(g) == 1 and "MORE" in g[0][1] and "confirmed" in g[0][1]


def test_texts_and_table():
    items = _items()
    t = app.attempts_table(items, gt=items[0]["labels"])
    assert list(t["attempt"]) == ["1", "2 ★"] and t["mAP"].iloc[0] == 1.0
    assert "`min_distance` 8 → 5" in app.describe_attempt(items, 1)
    assert "no confirmed errors left" in app.describe_attempt(items, 2)


def test_gallery_adds_statistics_confirmed():
    it = _items()[0]
    split = {**it["flags"][0], "obj_id": 2, "type": "split", "neighbor_id": 1, "asked": False,
             "bbox": [35, 35, 55, 55], "vlm_answer": ""}
    g = app.crop_gallery(np.full((64, 64, 3), 90, np.uint8), it["labels"], it["flags"] + [split])
    assert len(g) == 2 and "confirmed by statistics" in g[1][1]


def test_bundled_samples_without_data_and_runs(tmp_path, monkeypatch):
    """Temiz klon: veri seti ve runs/ yokken örnekler açılmalı (D4)."""
    monkeypatch.setattr(app.config, "DATA_DIR", str(tmp_path / "yok"))
    monkeypatch.setattr(app, "RUNS", tmp_path / "runs")
    assert app.use_samples_if_no_data()
    assert app.list_runs() == ["agent", app.LIVE]
    images = [i for label, i in app.list_images("test", "agent") if "no log" not in label]
    assert images == list(app.sample_notes()) and len(images) == 5
    for i in images:
        items, img = app.load_run("agent", i), app.load_image(i)
        assert items and items[0]["labels"].shape == img.shape[:2] == app.load_gt(i).shape
        assert "est. errors" in app.attempts_table(items, app.load_gt(i))
