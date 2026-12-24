"""src/metrics.py testleri (sentetik etiket haritalarıyla)."""
import time

import numpy as np
import pytest

from src.metrics import evaluate, gt_error_labels, missed_gt


def disk_labels(shape, centers, r):
    """Verilen merkezlerde r yarıçaplı diskler; id = 1..N."""
    lab = np.zeros(shape, np.int32)
    yy, xx = np.mgrid[-r: r + 1, -r: r + 1]
    disk = yy ** 2 + xx ** 2 <= r * r
    for k, (cy, cx) in enumerate(centers, start=1):
        # sadece diskin çevresindeki kutuya bak (tüm görüntüyü taramak yavaş)
        r0, r1 = max(cy - r, 0), min(cy + r + 1, shape[0])
        c0, c1 = max(cx - r, 0), min(cx + r + 1, shape[1])
        d = disk[r0 - (cy - r): r1 - (cy - r), c0 - (cx - r): c1 - (cx - r)]
        lab[r0:r1, c0:c1][d] = k
    return lab


@pytest.fixture
def gt():
    return disk_labels((100, 100), [(20, 20), (20, 60), (60, 20), (60, 70)], 8)


def test_gt_itself_is_perfect(gt):
    r = evaluate(gt, gt)
    assert r["map"] == 1.0 and r["f1_05"] == 1.0
    assert r["count_err"] == 0 and r["n_pred"] == r["n_gt"] == 4
    assert set(gt_error_labels(gt, gt).values()) == {"ok"}
    assert missed_gt(gt, gt) == []


def test_relabeling_does_not_matter(gt):
    pred = gt.copy()
    pred[gt > 0] = gt[gt > 0] * 17 + 3          # ardışık olmayan id'ler
    assert evaluate(pred, gt)["map"] == 1.0


def test_empty_prediction(gt):
    pred = np.zeros_like(gt)
    r = evaluate(pred, gt)
    assert r["map"] == 0.0 and r["f1_05"] == 0.0
    assert r["n_pred"] == 0 and r["count_err"] == 4
    assert gt_error_labels(pred, gt) == {}
    assert missed_gt(pred, gt) == [1, 2, 3, 4]


def test_known_map_value():
    # 10x10 kare GT, 2 sütun kaydırılmış tahmin: IoU = 80/120 = 0.667
    gt = np.zeros((30, 30), np.int32)
    gt[5:15, 5:15] = 1
    pred = np.zeros_like(gt)
    pred[5:15, 7:17] = 1
    r = evaluate(pred, gt)
    # IoU > t sadece t = 0.50, 0.55, 0.60, 0.65 için doğru → 4/10
    assert r["map"] == pytest.approx(0.4)
    assert r["f1_05"] == 1.0


def test_strict_threshold():
    # IoU tam 0.5 → "IoU > t" kuralı gereği t=0.5'te eşleşme yok
    gt = np.zeros((20, 20), np.int32)
    gt[0:10, 0:10] = 1
    pred = np.zeros_like(gt)
    pred[0:10, 0:5] = 1                    # IoU = 50/100
    assert evaluate(pred, gt)["map"] == 0.0


def test_merge(gt):
    pred = gt.copy()
    pred[gt == 2] = 1                      # 1 ve 2'yi tek nesnede birleştir
    labs = gt_error_labels(pred, gt)
    assert labs[1] == "merge"
    assert labs[3] == "ok" and labs[4] == "ok"
    assert evaluate(pred, gt)["n_pred"] == 3


def test_split(gt):
    pred = gt.copy()
    obj = gt == 1
    cols = np.where(obj.any(axis=0))[0]
    cut = cols[0] + 4                      # küçük parça: diskin sol ucu
    small = obj.copy()
    small[:, cut:] = False
    pred[small] = 9
    labs = gt_error_labels(pred, gt)
    assert labs[9] == "split"
    assert labs[1] == "ok"                 # büyük parça hâlâ IoU >= 0.5


def test_fp_and_missed(gt):
    pred = gt.copy()
    pred[gt == 4] = 0                      # 4 kaçırıldı
    pred[90:96, 90:96] = 7                 # zeminde sahte nesne
    labs = gt_error_labels(pred, gt)
    assert labs[7] == "fp"
    assert missed_gt(pred, gt) == [4]
    assert missed_gt(pred, gt, mode="iou") == [4]


def test_missed_modes_differ_on_merge(gt):
    # Merge içindeki GT: "iou" modunda kaçırılmış, "overlap" modunda değil (V4)
    pred = gt.copy()
    pred[gt == 2] = 1
    assert missed_gt(pred, gt) == []
    assert set(missed_gt(pred, gt, mode="iou")) == {1, 2}


def test_shape_mismatch():
    with pytest.raises(ValueError):
        evaluate(np.zeros((5, 5)), np.zeros((6, 6)))


def test_speed():
    # Yol haritası: bir görüntü 0.1 saniyenin altında ölçülmeli
    rng = np.random.default_rng(0)
    centers = [(int(y), int(x)) for y, x in rng.integers(10, 990, size=(300, 2))]
    gt = disk_labels((1000, 1000), centers, 9)
    pred = np.roll(gt, 2, axis=1)
    evaluate(pred, gt)                     # ısınma
    t0 = time.perf_counter()
    evaluate(pred, gt)
    gt_error_labels(pred, gt)
    missed_gt(pred, gt)
    assert time.perf_counter() - t0 < 0.3  # üç fonksiyon birlikte
