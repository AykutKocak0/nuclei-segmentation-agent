# --- E2 testleri: tests/test_tools.py'nin SONUNA eklenecek ---
import numpy as np

from src.tools import flag_objects, render_crop, CROP_SIZE

_E2_CENTERS = [(40, 40), (40, 110), (40, 180), (110, 40), (110, 180),
               (180, 40), (180, 110), (180, 180)]


def _e2_disk(shape, center, r):
    rr, cc = np.ogrid[:shape[0], :shape[1]]
    return (rr - center[0]) ** 2 + (cc - center[1]) ** 2 <= r ** 2


def _e2_scene():
    """Koyu zeminde 8 parlak disk (fluo gibi) + doğru etiket haritası."""
    shape = (224, 224)
    img = np.full(shape, 10, np.uint8)
    labels = np.zeros(shape, np.int32)
    for i, c in enumerate(_E2_CENTERS, 1):
        m = _e2_disk(shape, c, 12)
        img[m] = 200
        labels[m] = i
    return np.stack([img] * 3, -1), labels


def _e2_has_color(pil, rgb):
    a = np.asarray(pil)
    return bool(np.all(a == np.array(rgb, np.uint8), axis=-1).any())


def test_flag_objects_clean_scene_has_no_flags():
    img, labels = _e2_scene()
    assert flag_objects(img, labels, "fluo") == []


def test_flag_objects_merge():
    img, labels = _e2_scene()
    # ortadaki boşluğa birbirine değen iki disk; tek nesne olarak etiketle
    both = _e2_disk(labels.shape, (110, 100), 12) | _e2_disk(labels.shape, (110, 122), 12)
    img[both] = 200
    labels[both] = 9
    flags = flag_objects(img, labels, "fluo")
    merges = [f for f in flags if f["type"] == "merge"]
    assert [f["obj_id"] for f in merges] == [9]
    f = merges[0]
    assert f["neighbor_id"] == 0 and f["score"] > 1.0
    r0, c0, r1, c1 = f["bbox"]
    assert r0 < 110 < r1 and c0 < 100 and c1 > 122


def test_flag_objects_split():
    img, labels = _e2_scene()
    # 1 numaralı diskin küçük bir dilimini ayrı nesne yap
    piece = (labels == 1) & (np.arange(224)[None, :] >= 49)
    labels[piece] = 9
    flags = flag_objects(img, labels, "fluo")
    splits = [f for f in flags if f["type"] == "split"]
    assert len(splits) == 1
    assert splits[0]["obj_id"] == 9 and splits[0]["neighbor_id"] == 1
    assert 0.0 < splits[0]["score"] <= 1.0


def test_flag_objects_miss():
    img, labels = _e2_scene()
    labels[labels == 5] = 0            # (110, 180)'deki disk etiketlenmemiş
    flags = flag_objects(img, labels, "fluo")
    misses = [f for f in flags if f["type"] == "miss"]
    assert len(misses) == 1
    f = misses[0]
    assert f["obj_id"] == 0 and f["neighbor_id"] == 0
    r0, c0, r1, c1 = f["bbox"]
    assert r0 <= 110 < r1 and c0 <= 180 < c1
    assert 0.5 < f["score"] < 2.0      # alanı medyana yakın


def test_flag_objects_format_and_order():
    img, labels = _e2_scene()
    labels[labels == 5] = 0
    piece = (labels == 1) & (np.arange(224)[None, :] >= 49)
    labels[piece] = 9
    flags = flag_objects(img, labels, "fluo")
    keys = {"obj_id", "type", "reason", "bbox", "score", "neighbor_id"}
    for f in flags:
        assert set(f) == keys
        assert isinstance(f["obj_id"], int) and isinstance(f["score"], float)
        assert isinstance(f["reason"], str) and len(f["bbox"]) == 4
    scores = [f["score"] for f in flags]
    assert scores == sorted(scores, reverse=True)


def test_flag_objects_empty_labels():
    img, labels = _e2_scene()
    flags = flag_objects(img, np.zeros_like(labels), "fluo")
    assert len(flags) == 8 and all(f["type"] == "miss" for f in flags)


def test_render_crop_colors_and_size():
    img, labels = _e2_scene()
    merge = {"obj_id": 1, "type": "merge", "reason": "", "bbox": (28, 28, 53, 53),
             "score": 2.0, "neighbor_id": 0}
    split = dict(merge, type="split", neighbor_id=2, bbox=(28, 28, 53, 123))
    miss = {"obj_id": 0, "type": "miss", "reason": "", "bbox": (98, 168, 123, 193),
            "score": 1.0, "neighbor_id": 0}
    for flag, colors in [(merge, [(255, 0, 0)]),
                         (split, [(255, 0, 0), (0, 0, 255)]),
                         (miss, [(0, 255, 255)])]:
        im = render_crop(img, labels, flag)
        assert im.mode == "RGB" and im.size == (CROP_SIZE, CROP_SIZE)
        for c in colors:
            assert _e2_has_color(im, c), (flag["type"], c)


def test_render_crop_at_image_border():
    img, labels = _e2_scene()
    flag = {"obj_id": 0, "type": "miss", "reason": "", "bbox": (0, 0, 5, 30),
            "score": 1.0, "neighbor_id": 0}
    im = render_crop(img, labels, flag)
    assert im.size == (CROP_SIZE, CROP_SIZE)
