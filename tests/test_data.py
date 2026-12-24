"""src/data.py ve scripts/make_splits.py testleri (geçici klasörde sentetik veri seti)."""
import numpy as np
import pytest
from PIL import Image

import config
from scripts.make_splits import make_split, rule_modality
from src import data


@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    img_id = "abc123"
    d = tmp_path / img_id
    (d / "images").mkdir(parents=True)
    (d / "masks").mkdir()
    rgba = np.zeros((32, 40, 4), np.uint8)
    rgba[..., 0] = 10
    rgba[..., 3] = 255
    Image.fromarray(rgba, "RGBA").save(d / "images" / f"{img_id}.png")
    for k, (r, c) in enumerate([(2, 2), (20, 25)]):
        m = np.zeros((32, 40), np.uint8)
        m[r: r + 6, c: c + 6] = 255
        Image.fromarray(m).save(d / "masks" / f"m{k}.png")
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    return img_id


def test_load_image_drops_alpha(fake_dataset):
    img = data.load_image(fake_dataset)
    assert img.shape == (32, 40, 3) and img.dtype == np.uint8
    assert img[0, 0, 0] == 10


def test_load_gt_merges_masks(fake_dataset):
    gt = data.load_gt(fake_dataset)
    assert gt.dtype == np.int32 and gt.shape == (32, 40)
    assert sorted(np.unique(gt)) == [0, 1, 2]
    assert (gt == 1).sum() == 36


def test_list_image_ids(fake_dataset):
    assert data.list_image_ids() == [fake_dataset]


def test_to_rgb_handles_gray_and_16bit():
    assert data.to_rgb_uint8(np.zeros((4, 5), np.uint8)).shape == (4, 5, 3)
    a = data.to_rgb_uint8(np.full((4, 5), 1000, np.uint16))
    assert a.dtype == np.uint8 and a.max() == 255


def test_rule_modality():
    fluo = np.zeros((20, 20, 3), np.uint8)
    fluo[5:10, 5:10] = 200
    bf = np.full((20, 20, 3), 220, np.uint8)
    bf[5:10, 5:10] = 60
    he = np.zeros((20, 20, 3), np.uint8)
    he[...] = (230, 200, 240)
    he[5:10, 5:10] = (110, 80, 200)
    assert rule_modality(fluo) == "fluo"
    assert rule_modality(bf) == "bf"
    assert rule_modality(he) == "he"


def test_make_split_counts_and_disjoint():
    modality = {f"f{i}": "fluo" for i in range(500)}
    modality.update({f"b{i}": "bf" for i in range(100)})
    modality.update({f"h{i}": "he" for i in range(20)})
    dev, test = make_split(modality, 40, 120, 6, 0)
    assert len(dev) == 40 and len(test) == 120
    assert not set(dev) & set(test)
    assert sum(modality[i] == "he" for i in dev) == 6
    assert sum(modality[i] == "bf" for i in dev) == 6
    # aynı seed → aynı bölme
    assert (dev, test) == make_split(modality, 40, 120, 6, 0)


def test_make_split_respects_groups():
    modality = {f"f{i}": "fluo" for i in range(300)}
    groups = {f"f{i}": f"g{i // 10}" for i in range(300)}
    dev, test = make_split(modality, 40, 120, 6, 0, groups)
    assert not {groups[i] for i in dev} & {groups[i] for i in test}
