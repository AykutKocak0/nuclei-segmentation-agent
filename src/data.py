"""Veri yükleme (Aykut). İmzalar: yol haritası, 6. bölüm.

VARSAYIMLAR:
  V1. Maske PNG'leri dosya adına göre sıralanır ve 1..N id'leri bu sırayla verilir.
      Maskeler örtüşürse sonraki maske öncekinin üzerine yazılır (lopuhin düzeltmeli
      sürümde örtüşme beklenmez; load_gt örtüşen piksel sayısını uyarı olarak bildirir).
  V2. Veri klasöründe görüntü yoksa data/fixtures/ altındaki .npy dosyalarına düşülür.
      Böylece veriyi indirmemiş ekip üyeleri fixtures ile çalışabilir.
  V3. Gri seviye ya da 16-bit görüntüler (H, W, 3) uint8 RGB'ye çevrilir.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

import config

ROOT = Path(__file__).resolve().parents[1]


def _path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def data_dir() -> Path:
    return _path(config.DATA_DIR)


def _fixture(img_id: str, kind: str):
    f = _path(config.FIXTURES_DIR) / f"{img_id}_{kind}.npy"
    return np.load(f) if f.exists() else None


def to_rgb_uint8(arr: np.ndarray) -> np.ndarray:
    """Her türlü görüntüyü (H, W, 3) uint8 RGB'ye çevirir (V3)."""
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = a.astype(np.float64)
        hi = a.max()
        a = (a / hi * 255.0) if hi > 0 else a
        a = np.clip(np.round(a), 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    elif a.shape[-1] == 4:
        a = a[..., :3]                    # alfa kanalı atılır
    elif a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    return np.ascontiguousarray(a)


def list_image_ids() -> list:
    d = data_dir()
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir() if (p / "images").is_dir())


def load_image(img_id: str) -> np.ndarray:
    """(H, W, 3) uint8, RGB, alfa kanalı atılmış."""
    f = data_dir() / img_id / "images" / f"{img_id}.png"
    if f.exists():
        return to_rgb_uint8(np.array(Image.open(f)))
    fx = _fixture(img_id, "img")
    if fx is not None:
        return to_rgb_uint8(fx)
    raise FileNotFoundError(f"Görüntü bulunamadı: {f} (fixtures'ta da yok)")


def load_gt(img_id: str) -> np.ndarray:
    """(H, W) int32; 0 = zemin, 1..N = çekirdekler."""
    mdir = data_dir() / img_id / "masks"
    if mdir.is_dir():
        files = sorted(mdir.glob("*.png"))
        gt = None
        overlap = 0
        k = 0
        for f in files:
            m = np.array(Image.open(f))
            if m.ndim == 3:
                m = m[..., 0]
            m = m > 0
            if not m.any():
                continue
            if gt is None:
                gt = np.zeros(m.shape, np.int32)
            k += 1
            overlap += int((gt[m] > 0).sum())
            gt[m] = k
        if gt is None:
            gt = np.zeros(load_image(img_id).shape[:2], np.int32)
        if overlap:
            warnings.warn(f"{img_id}: {overlap} piksel birden fazla maskede (V1)")
        return gt
    fx = _fixture(img_id, "gt")
    if fx is not None:
        return fx.astype(np.int32)
    raise FileNotFoundError(f"Maskeler bulunamadı: {mdir} (fixtures'ta da yok)")


def load_splits() -> dict:
    """{"seed": 0, "dev": [...], "test": [...], "modality": {img_id: "fluo"|"bf"|"he"}}"""
    with open(_path(config.SPLITS_PATH), encoding="utf-8") as fh:
        return json.load(fh)


def list_fixtures() -> list:
    d = _path(config.FIXTURES_DIR)
    return sorted(p.name[: -len("_img.npy")] for p in d.glob("*_img.npy")) if d.exists() else []
