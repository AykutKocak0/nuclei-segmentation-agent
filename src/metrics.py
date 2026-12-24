"""Değerlendirme metrikleri (Aykut). Tanımlar: yol haritası, 6. bölüm "Tanımlar".

VARSAYIMLAR (yol haritası kural 6: belirsiz noktalar burada yazılıdır):
  V1. evaluate: TP + FP + FN = 0 ise (hem GT hem tahmin boş) skor 1.0 sayılır.
      BBBC038'de her görüntüde en az bir çekirdek olduğu için pratikte olmaz.
  V2. gt_error_labels / "split": "en çok örtüştüğü g başka tahminlerle de örtüşüyorsa"
      ifadesi, g'nin başka bir tahminle en az 1 piksel kesişmesi olarak okunur.
  V3. gt_error_labels / "fp": "hiçbir GT ile örtüşmesi |p|'nin %10'unu geçmiyorsa"
      ifadesi, her bir GT için ayrı ayrı (en büyük tekil örtüşme) olarak okunur.
  V4. missed_gt (EKİP KARARI, 14 Aralık): bütün tahminlerle en büyük örtüşmesi |g|'nin
      %10'unu geçmeyen GT kaçırılmış sayılır (fp'nin simetriği; mode="overlap", varsayılan).
      IoU tanımı merge içindeki GT'leri hem merge hem miss sayacağı için seçilmedi;
      karşılaştırma için mode="iou" hâlâ duruyor.
  V5. Etiket haritalarında id'lerin ardışık olması gerekmez; 0 her zaman zemindir.
"""
from __future__ import annotations

import numpy as np

# DSB mAP eşikleri: 0.50, 0.55, ..., 0.95 (kayan nokta hatası olmasın diye elle).
THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


def _compact(flat: np.ndarray):
    """Etiketleri 0..K aralığına sıkıştırır (0 = zemin her zaman ilk). np.unique'ten hızlı:
    sıralama yerine bincount ile doğrusal sürede çalışır."""
    if flat.size and flat.min() < 0:
        raise ValueError("Etiket haritasında negatif değer var")
    present = np.flatnonzero(np.bincount(flat, minlength=1))
    ids = np.union1d([0], present)
    lut = np.zeros(int(ids[-1]) + 1, np.int64)
    lut[ids] = np.arange(len(ids))
    return ids, lut[flat]


def _overlap(labels, gt):
    """Tahmin ve GT nesneleri arasındaki kesişim matrisini histogram yöntemiyle hesaplar.

    Dönüş: (pred_ids, gt_ids, inter, area_p, area_g)
      inter[i, j] = |p_i ∩ g_j| (piksel), zemin satır/sütunu atılmış.
    """
    labels = np.asarray(labels)
    gt = np.asarray(gt)
    if labels.shape != gt.shape:
        raise ValueError(f"Boyutlar uyuşmuyor: labels {labels.shape}, gt {gt.shape}")
    lab = labels.ravel().astype(np.int64, copy=False)
    g = gt.ravel().astype(np.int64, copy=False)

    p_ids, p_idx = _compact(lab)               # sıralı, ilk eleman 0 (zemin)
    g_ids, g_idx = _compact(g)

    n_p, n_g = len(p_ids), len(g_ids)
    inter = np.bincount(p_idx * n_g + g_idx, minlength=n_p * n_g).reshape(n_p, n_g)
    area_p = inter.sum(axis=1)[1:]
    area_g = inter.sum(axis=0)[1:]
    return p_ids[1:], g_ids[1:], inter[1:, 1:], area_p, area_g


def _iou(inter, area_p, area_g):
    union = area_p[:, None] + area_g[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    return iou


def _counts(iou, t):
    """IoU > t ile eşleşen çiftlerden TP, FP, FN.

    t >= 0.5 ve maskeler kendi içinde örtüşmediği için her tahmin en fazla bir GT ile,
    her GT en fazla bir tahminle eşleşebilir.
    """
    n_p, n_g = iou.shape
    if n_p == 0 or n_g == 0:
        return 0, n_p, n_g
    match = iou > t
    tp = int(match.any(axis=0).sum())          # eşleşen GT sayısı
    fp = n_p - int(match.any(axis=1).sum())    # eşleşmeyen tahmin sayısı
    fn = n_g - tp                               # eşleşmeyen GT sayısı
    return tp, fp, fn


def evaluate(labels, gt) -> dict:
    """DSB mAP, F1@0.5 ve sayım hatası.

    Dönüş: {"map": float, "f1_05": float, "count_err": int, "n_pred": int, "n_gt": int}
    """
    _, _, inter, area_p, area_g = _overlap(labels, gt)
    iou = _iou(inter, area_p, area_g)
    n_pred, n_gt = len(area_p), len(area_g)

    scores = []
    for t in THRESHOLDS:
        tp, fp, fn = _counts(iou, t)
        denom = tp + fp + fn
        scores.append(tp / denom if denom > 0 else 1.0)   # V1

    tp, fp, fn = _counts(iou, 0.5)
    denom = 2 * tp + fp + fn
    f1 = 2 * tp / denom if denom > 0 else 1.0             # V1

    return {"map": float(np.mean(scores)), "f1_05": float(f1),
            "count_err": int(abs(n_pred - n_gt)), "n_pred": int(n_pred), "n_gt": int(n_gt)}


def gt_error_labels(labels, gt) -> dict:
    """Her tahmin nesnesine GT'ye göre hata etiketi verir.

    Dönüş: {tahmin_nesne_id: "ok" | "merge" | "split" | "fp" | "other"}
    Sıra (yol haritası): merge → ok → split → fp → other.
    """
    p_ids, _, inter, area_p, area_g = _overlap(labels, gt)
    out = {}
    if len(p_ids) == 0:
        return out
    iou = _iou(inter, area_p, area_g)
    # g'yi kapsama: |p ∩ g| >= 0.5 * |g|
    covers = inter >= 0.5 * area_g[None, :] if len(area_g) else np.zeros_like(inter, dtype=bool)
    # her GT'ye kaç farklı tahmin dokunuyor
    touching_preds = (inter > 0).sum(axis=0) if len(area_g) else np.zeros(0, dtype=int)

    for i, pid in enumerate(p_ids):
        row = inter[i]
        if len(area_g) and covers[i].sum() >= 2:
            lab = "merge"
        elif len(area_g) and iou[i].max() >= 0.5:
            lab = "ok"
        else:
            lab = None
            if len(area_g) and row.max() > 0:
                j = int(row.argmax())                       # en çok örtüştüğü g
                other_preds_touch = touching_preds[j] - 1 > 0   # V2
                if other_preds_touch and row[j] >= 0.5 * area_p[i]:
                    lab = "split"
            if lab is None:
                max_ov = row.max() if len(area_g) else 0
                lab = "fp" if max_ov <= 0.1 * area_p[i] else "other"   # V3
        out[int(pid)] = lab
    return out


def missed_gt(labels, gt, mode: str = "overlap") -> list:
    """Hiçbir tahminle eşleşmeyen GT nesne id'leri (bkz. V4)."""
    _, g_ids, inter, area_p, area_g = _overlap(labels, gt)
    if len(g_ids) == 0:
        return []
    if len(area_p) == 0:
        return [int(g) for g in g_ids]
    if mode == "overlap":
        missed = inter.max(axis=0) <= 0.1 * area_g
    elif mode == "iou":
        missed = ~(_iou(inter, area_p, area_g) > 0.5).any(axis=0)
    else:
        raise ValueError(f"Bilinmeyen mode: {mode}")
    return [int(g) for g in g_ids[missed]]
