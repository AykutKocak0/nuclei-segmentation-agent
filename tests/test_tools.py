"""tests/test_tools.py — src/tools.py için sentetik görüntü testleri.

Çalıştırma (repo kökünden):  python -m pytest tests/test_tools.py -v
"""
import time

import numpy as np
import pytest
from skimage.draw import disk

from src.tools import route, segment

PARAMS = {"threshold": "otsu", "thr_scale": 1.0, "sigma": 1.5,
          "min_size": 40, "min_distance": 8}


def _nuclei_mask(shape=(256, 256), n=20, radius=9, seed=0):
    """Birbirine değmeyen n tane disk. (maske, gerçek sayı) döner."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=bool)
    centers = []
    while len(centers) < n:
        r = rng.integers(radius + 2, shape[0] - radius - 2)
        c = rng.integers(radius + 2, shape[1] - radius - 2)
        if all((r - a) ** 2 + (c - b) ** 2 > (2 * radius + 4) ** 2 for a, b in centers):
            centers.append((r, c))
            mask[disk((r, c), radius, shape=shape)] = True
    return mask, n


def synth(modality, shape=(256, 256), n=20, seed=0):
    rng = np.random.default_rng(seed)
    mask, n_true = _nuclei_mask(shape, n, seed=seed)
    noise = rng.normal(0, 6, shape)
    if modality == "fluo":      # koyu zemin, parlak gri çekirdek
        g = np.where(mask, 180, 20) + noise
        img = np.stack([g] * 3, -1)
    elif modality == "bf":      # açık zemin, koyu gri çekirdek
        g = np.where(mask, 70, 210) + noise
        img = np.stack([g] * 3, -1)
    elif modality == "he":      # pembe zemin, mor çekirdek
        bg = np.array([235, 170, 200])
        nuc = np.array([90, 50, 140])
        img = np.where(mask[..., None], nuc, bg) + noise[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img, n_true


@pytest.mark.parametrize("modality", ["fluo", "bf", "he"])
def test_route(modality):
    img, _ = synth(modality)
    assert route(img) == modality


@pytest.mark.parametrize("modality", ["fluo", "bf", "he"])
def test_segment_dtype_shape_count(modality):
    img, n_true = synth(modality)
    labels = segment(img, modality, PARAMS)
    assert labels.dtype == np.int32
    assert labels.shape == img.shape[:2]
    n_pred = len(np.unique(labels)) - (1 if 0 in labels else 0)
    assert abs(n_pred - n_true) <= max(2, 0.2 * n_true), (n_pred, n_true)
    # etiketler 1..N ardışık
    assert labels.max() == n_pred


def test_segment_adaptive_runs():
    img, n_true = synth("fluo")
    labels = segment(img, "fluo", dict(PARAMS, threshold="adaptive"))
    assert labels.dtype == np.int32 and labels.shape == img.shape[:2]
    assert labels.max() > 0


def test_segment_empty_image():
    img = np.full((128, 128, 3), 10, dtype=np.uint8)
    labels = segment(img, "fluo", PARAMS)
    assert labels.dtype == np.int32 and labels.shape == (128, 128)


def test_segment_under_one_second():
    img, _ = synth("fluo", shape=(520, 696), n=60)
    segment(img, "fluo", PARAMS)            # ısınma
    t = time.perf_counter()
    segment(img, "fluo", PARAMS)
    assert time.perf_counter() - t < 1.0
