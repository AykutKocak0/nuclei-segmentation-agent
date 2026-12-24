"""E6 testi (Elif): bf'de sitoplazma değil çekirdek segmente edilmeli."""
import numpy as np
from skimage.draw import disk

from src.tools import route, segment

PARAMS = {"threshold": "otsu", "thr_scale": 0.85, "sigma": 1.0, "min_size": 40, "min_distance": 8}


def test_bf_segments_nuclei_not_cytoplasm():
    img = np.full((400, 400), 230, np.uint8)
    centers = [(100, 100), (100, 300), (300, 100), (300, 300)]
    for c in centers:
        img[disk(c, 60)] = 170          # sitoplazma
        img[disk(c, 8)] = 80            # çekirdek
    img = np.stack([img] * 3, axis=-1)
    assert route(img) == "bf"
    lab = segment(img, "bf", PARAMS)
    assert lab.dtype == np.int32 and lab.max() == 4
    for c in centers:
        assert lab[c] > 0
    assert np.bincount(lab.ravel())[1:].max() < 600   # sitoplazma ~11.000 piksel
