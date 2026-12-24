"""src/tools.py — Segmentasyon aracı (Elif).

E1: route, segment (+ yardımcılar: to_gray, preprocess, compute_threshold).
E2: flag_objects, render_crop.

VARSAYIMLAR (yol haritası kural 6):
- Rolling-ball (yarıçap 40, 0–255 ölçeğinde) tam çözünürlükte 520x696 görüntüde
  ~3 sn sürüyor; "1 saniyenin altında" şartını bozuyor. Bu yüzden arka plan,
  görüntü RB_SHRINK kat küçültülerek yarıçap 40/RB_SHRINK ile hesaplanır ve geri
  büyütülür (ImageJ'in "shrink" hilesi). Küçük görüntülerde (kısa kenar < 256)
  küçültme yapılmaz.
- route: "he" kararı ortalama değil 90. yüzdelik doygunlukla verilir. Soluk zeminli
  mor görüntülerde (ör. 15039b3a...) ortalama 0.12 çıkıp "bf"e düşüyordu; gri
  görüntülerde doygunluk tam 0 olduğu için yüzdelik iki grubu net ayırır.
- route eşikleri (HE_SAT_THR, BF_BG_THR) başlangıç değerleridir; dev setindeki
  gerçek modalite etiketleriyle doğrulanır ve gerekirse sadece dev'e göre ayarlanır.
- Ön işlemenin son adımı (CLAHE) çıktıyı 0–1 aralığına koyar; Otsu eşiği bu
  ön işlenmiş görüntü üzerinde hesaplanır.
- peak_local_max'te exclude_border=False: kenara değen çekirdekler kaybolmasın.
  Hiç tepe noktası çıkmayan bağlı bileşenlere, mesafe haritasının maksimumunda
  bir tohum eklenir (aksi halde watershed onları 0 bırakır).

E6 VARSAYIMI (bf, sadece dev setinde ayarlandı):
- bf görüntülerinde boyalı sitoplazma da zeminden koyu olduğu için rolling-ball
  (yarıçap 40) hücrenin tamamını bırakıyordu. bf'de arka plan, BF_TOPHAT_RADIUS
  yarıçaplı diskle morfolojik açmadır (white top-hat): diskten geniş olan sitoplazma
  arka plana gider, küçük ve koyu çekirdekler kalır. fluo ve he zinciri değişmedi.
  Yarıçap dev'deki 6 bf görüntüsünde {8, 10, 12, 15, 20, 25} arasından seçildi.

E2 VARSAYIMLARI:
- flag_objects'e opsiyonel `params=None` eklendi (kural 2'ye uygun). miss kuralı
  eşik ve min_size'a ihtiyaç duyuyor; params verilmezse config.DEFAULT_PARAMS
  (config yoksa aynı değerlerin yerel kopyası) kullanılır. Miss eşiği
  0.8 × compute_threshold(...) olup thr_scale'i de içerir ("uygulanan eşik").
- "Ön işlenmiş görüntü" = segment()'in eşiklediği görüntü, yani
  preprocess + Gaussian(sigma). Eşik ile karşılaştırma aynı görüntüde yapılır.
- miss adaylarına segment()'teki gibi açma (disk OPEN_RADIUS) uygulanır. Aksi
  halde her çekirdeğin çevresindeki ince "hale" (0.8×eşik ile eşik arası) miss
  bölgesi olarak çıkıyor.
- Bir nesne en fazla bir işaret alır; split önce denenir. (Küçük, pürüzlü
  parçaların solidity < 0.9 yüzünden aynı anda merge sayılmasını önler.)
- split komşusu: nesneye 2 piksel (Öklid) içindeki etiketlerden sınır boyunca en
  çok piksele sahip olan.
- Hiç nesne yoksa medyan alan yerine min_size kullanılır (miss skoru için).
- bbox = regionprops bbox: (r0, c0, r1, c1), r1 ve c1 hariç.
- Sonuç listesi score'a göre azalan sıralıdır.
- render_crop: bbox + 10 px pay KARE yapılır (kısa kenar büyütülür), sonra
  224×224'e ölçeklenir; böylece çekirdek şekli bozulmaz. Görüntü dışına taşan
  kısım siyahla doldurulur. Kırpıntı, görünürlük için 0.5–99.5 yüzdelikle
  germe yapılır (koyu fluo görüntüler). Konturlar ölçekleme SONRASI 2 px
  kalınlıkta çizilir, böylece net kalır.
- split kırpıntısında pencere, nesne ile komşunun bbox birleşimine göre açılır;
  aksi halde komşu (mavi) kenarda kesiliyor ve VLM SAME/DIFFERENT'a karar veremiyor.
  (flag["bbox"] değişmez, sadece kırpıntı penceresi genişler.)
- render_crop'a opsiyonel `show_others=False` eklendi: True ise diğer nesneler
  sarı ince konturla çizilir (miss sorusu "not outlined" diyor).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import exposure, filters, morphology, segmentation, transform
from skimage.color import rgb2gray, rgb2hed, rgb2hsv
from skimage.feature import peak_local_max
from skimage.measure import label as cc_label
from skimage.measure import regionprops
from skimage.restoration import rolling_ball

# ---------------------------------------------------------------- sabitler
HE_SAT_THR = 0.15      # doygunluğun 90. yüzdeliği bundan büyükse "he"
HE_SAT_PCT = 90        # soluk zeminli boyalı görüntülerde ortalama yetersiz kalıyor
BF_BG_THR = 0.5        # gri medyan (0–1) bundan büyükse zemin açık -> "bf"
RB_RADIUS = 40         # rolling-ball yarıçapı (tam çözünürlükte, 0–255 ölçeği)
RB_SHRINK = 4          # hız için arka plan bu kat küçültülmüş görüntüde hesaplanır
BF_TOPHAT_RADIUS = 12  # bf: çekirdekten biraz büyük, sitoplazmadan küçük disk (E6)
CLAHE_KERNEL = 128
CLAHE_CLIP = 0.005
ADAPTIVE_BLOCK = 51
OPEN_RADIUS = 2

# E2: eleştirmen kuralları (yol haritası 6. bölüm)
MERGE_AREA_FACTOR = 2.0    # alan > 2 × medyan
MERGE_SOLIDITY = 0.9       # ya da solidity < 0.9
SPLIT_AREA_FACTOR = 0.35   # alan < 0.35 × medyan
SPLIT_NEIGHBOR_PX = 2      # ve başka nesneye 2 px içinde
MISS_THR_FACTOR = 0.8      # ön işlenmiş görüntüde 0.8 × eşikten parlak
CROP_SIZE = 224
CROP_PAD = 10
LINE_PX = 2
RED, BLUE, CYAN, YELLOW = (255, 0, 0), (0, 0, 255), (0, 255, 255), (255, 255, 0)

# config.py yoksa (depo kurulmadan önce) kullanılan yedek; config ile aynı değerler
_FALLBACK_PARAMS = {"threshold": "otsu", "thr_scale": 0.85, "sigma": 0.5,
                    "min_size": 40, "min_distance": 8}


# ---------------------------------------------------------------- yardımcılar
def _rgb(img: np.ndarray) -> np.ndarray:
    """(H,W), (H,W,3) ya da (H,W,4) girdiyi (H,W,3) RGB'ye çevirir."""
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[-1] == 4:
        img = img[..., :3]
    return img


def to_gray(img: np.ndarray) -> np.ndarray:
    """0–1 float gri seviye."""
    return rgb2gray(_rgb(img))


def _rescale01(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    return (x - lo) / (hi - lo)


def _background_rolling_ball(x255: np.ndarray) -> np.ndarray:
    """0–255 ölçeğindeki görüntünün rolling-ball arka planı (hızlı sürüm)."""
    h, w = x255.shape
    if min(h, w) < 256 or RB_SHRINK <= 1:
        return rolling_ball(x255, radius=RB_RADIUS)
    small = transform.resize(x255, (h // RB_SHRINK, w // RB_SHRINK),
                             anti_aliasing=True, preserve_range=True)
    bg_small = rolling_ball(small, radius=RB_RADIUS / RB_SHRINK)
    return transform.resize(bg_small, (h, w), order=1, preserve_range=True)


def _background_opening(x255: np.ndarray) -> np.ndarray:
    """bf arka planı: BF_TOPHAT_RADIUS yarıçaplı diskle gri seviye açma."""
    disk = morphology.disk(BF_TOPHAT_RADIUS).astype(np.uint8)
    return cv2.morphologyEx(x255.astype(np.float32), cv2.MORPH_OPEN, disk).astype(np.float64)


def _fluo_chain(x01: np.ndarray, background=_background_rolling_ball) -> np.ndarray:
    """Çekirdeği parlak 0–1 kanal -> Gaussian(1) -> arka plan çıkarma -> normalize -> CLAHE."""
    x = filters.gaussian(x01, sigma=1.0)
    x255 = _rescale01(x) * 255.0           # rolling-ball tuzağı: 0–255 ölçeği
    x255 = np.clip(x255 - background(x255), 0, None)
    x = _rescale01(x255)
    return exposure.equalize_adapthist(x, kernel_size=CLAHE_KERNEL, clip_limit=CLAHE_CLIP)


def preprocess(img: np.ndarray, modality: str) -> np.ndarray:
    """(H,W) float 0–1, çekirdekler parlak."""
    if modality == "fluo":
        ch = to_gray(img)
    elif modality == "bf":
        return _fluo_chain(1.0 - to_gray(img), background=_background_opening)
    elif modality == "he":
        ch = _rescale01(rgb2hed(_rgb(img))[..., 0])   # hematoksilen kanalı
    else:
        raise ValueError(f"Bilinmeyen modalite: {modality!r}")
    return _fluo_chain(ch)


def _remove_small(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Alanı < min_size olan bileşenleri siler (scikit-image sürümünden bağımsız)."""
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[lab]


def compute_threshold(smoothed: np.ndarray, params: dict):
    """Eşik değeri (skaler ya da adaptive için harita). flag_objects (miss) de kullanır."""
    method = params.get("threshold", "otsu")
    if method == "otsu":
        return filters.threshold_otsu(smoothed) * float(params.get("thr_scale", 1.0))
    if method == "adaptive":
        return filters.threshold_local(smoothed, block_size=ADAPTIVE_BLOCK)
    raise ValueError(f"Bilinmeyen eşik yöntemi: {method!r}")


# ---------------------------------------------------------------- public API
def route(img) -> str:
    """Görüntü tipini kuralla belirler: "fluo" | "bf" | "he" (VLM yok)."""
    rgb = _rgb(img)
    if rgb.dtype != np.uint8:
        rgb = (_rescale01(rgb.astype(np.float64)) * 255).astype(np.uint8)
    sat = rgb2hsv(rgb)[..., 1]
    if float(np.percentile(sat, HE_SAT_PCT)) > HE_SAT_THR:
        return "he"
    if float(np.median(to_gray(rgb))) > BF_BG_THR:
        return "bf"
    return "fluo"


def segment(img, modality: str, params: dict) -> np.ndarray:
    """(H, W) int32 etiket haritası. 0 = zemin, 1..N = çekirdekler."""
    pre = preprocess(img, modality)
    sm = filters.gaussian(pre, sigma=float(params.get("sigma", 1.5)))
    mask = sm > compute_threshold(sm, params)
    mask = ndi.binary_opening(mask, structure=morphology.disk(OPEN_RADIUS))
    mask = _remove_small(mask, int(params.get("min_size", 40)))
    mask = ndi.binary_fill_holes(mask)

    out = np.zeros(mask.shape, dtype=np.int32)
    if not mask.any():
        return out

    dist = ndi.distance_transform_edt(mask)
    comps = cc_label(mask)
    peaks = peak_local_max(dist, min_distance=int(params.get("min_distance", 8)),
                           labels=comps, exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)

    # Tepe noktası olmayan bileşenlere tohum ekle
    has_marker = np.zeros(comps.max() + 1, dtype=bool)
    has_marker[comps[markers > 0]] = True
    next_id = len(peaks) + 1
    slices = ndi.find_objects(comps)
    for cid in np.flatnonzero(~has_marker[1:]) + 1:
        sl = slices[cid - 1]
        local = np.where(comps[sl] == cid, dist[sl], -1)
        r, c = np.unravel_index(np.argmax(local), local.shape)
        markers[sl][r, c] = next_id
        next_id += 1

    labels = segmentation.watershed(-dist, markers, mask=mask)
    labels, _, _ = segmentation.relabel_sequential(labels)   # 1..N ardışık
    return labels.astype(np.int32)


# ================================================================ E2
def _resolve_params(params: dict | None) -> dict:
    try:
        from config import DEFAULT_PARAMS  # depo kökünden çalıştırılınca
        p = dict(DEFAULT_PARAMS)
    except ImportError:
        p = dict(_FALLBACK_PARAMS)
    if params:
        p.update(params)
    return p


def _solidity(region) -> float:
    try:
        return float(region.solidity)
    except Exception:          # dejenere (çizgi gibi) nesnelerde dışbükey zarf hatası
        return 1.0


def _touching_neighbor(labels: np.ndarray, region) -> int:
    """Nesneye SPLIT_NEIGHBOR_PX içinde en çok sınır pikseli olan komşu etiket (yoksa 0)."""
    H, W = labels.shape
    r0, c0, r1, c1 = region.bbox
    m = SPLIT_NEIGHBOR_PX + 1
    R0, C0, R1, C1 = max(r0 - m, 0), max(c0 - m, 0), min(r1 + m, H), min(c1 + m, W)
    sub = labels[R0:R1, C0:C1]
    obj = sub == region.label
    near = ndi.distance_transform_edt(~obj) <= SPLIT_NEIGHBOR_PX
    cand = sub[near & (sub > 0) & ~obj]
    if cand.size == 0:
        return 0
    ids, counts = np.unique(cand, return_counts=True)
    return int(ids[np.argmax(counts)])


def _miss_regions(img, labels: np.ndarray, modality: str, p: dict) -> np.ndarray:
    """miss aday bölgelerinin etiket haritası."""
    sm = filters.gaussian(preprocess(img, modality), sigma=float(p["sigma"]))
    thr = compute_threshold(sm, p)                    # otsu×thr_scale ya da harita
    cand = (sm > MISS_THR_FACTOR * thr) & (labels == 0)
    cand = ndi.binary_opening(cand, structure=morphology.disk(OPEN_RADIUS))
    cand = _remove_small(cand, int(p["min_size"]))
    return cc_label(cand)


def flag_objects(img, labels, modality: str, params: dict | None = None) -> list:
    """Etiketsiz istatistiklerle şüpheli nesneleri işaretler (merge / split / miss).

    Her öğe: {"obj_id", "type", "reason", "bbox": (r0, c0, r1, c1), "score",
    "neighbor_id"}. miss için obj_id = 0; split dışında neighbor_id = 0.
    Liste score'a göre azalan sıralıdır (büyük = daha şüpheli).
    """
    labels = np.asarray(labels)
    p = _resolve_params(params)
    props = regionprops(labels.astype(np.int32, copy=False))
    areas = np.array([r.area for r in props], dtype=np.float64)
    med = float(np.median(areas)) if areas.size else float(p["min_size"])
    flags = []

    for r in props:
        area, oid = float(r.area), int(r.label)
        bbox = tuple(int(v) for v in r.bbox)

        # split: küçük VE komşuya yapışık
        if area < SPLIT_AREA_FACTOR * med:
            nb = _touching_neighbor(labels, r)
            if nb:
                flags.append({
                    "obj_id": oid, "type": "split",
                    "reason": f"area={area:.0f} < {SPLIT_AREA_FACTOR}*median({med:.0f}), "
                              f"touches {nb}",
                    "bbox": bbox, "score": float(1.0 - area / (SPLIT_AREA_FACTOR * med)),
                    "neighbor_id": nb})
                continue

        # merge: büyük VEYA dışbükey değil
        sol = _solidity(r)
        big = area > MERGE_AREA_FACTOR * med
        concave = sol < MERGE_SOLIDITY
        if big or concave:
            why = []
            if big:
                why.append(f"area={area:.0f} > {MERGE_AREA_FACTOR:g}*median({med:.0f})")
            if concave:
                why.append(f"solidity={sol:.2f} < {MERGE_SOLIDITY}")
            flags.append({
                "obj_id": oid, "type": "merge", "reason": "; ".join(why),
                "bbox": bbox,
                "score": float(max(area / med / 2.0, 1.0 + 10.0 * (MERGE_SOLIDITY - sol))),
                "neighbor_id": 0})

    # miss: eşiğin 0.8'inden parlak, maskesiz, yeterince büyük bölgeler
    for r in regionprops(_miss_regions(img, labels, modality, p)):
        area = float(r.area)
        flags.append({
            "obj_id": 0, "type": "miss",
            "reason": f"unlabeled bright region (> {MISS_THR_FACTOR}*thr), area={area:.0f}",
            "bbox": tuple(int(v) for v in r.bbox), "score": float(area / med),
            "neighbor_id": 0})

    flags.sort(key=lambda f: f["score"], reverse=True)
    return flags


def _to_uint8_rgb(img) -> np.ndarray:
    rgb = _rgb(img)
    if rgb.dtype != np.uint8:
        rgb = (_rescale01(rgb.astype(np.float64)) * 255).astype(np.uint8)
    return rgb


def _square_window(bbox, H: int, W: int):
    """bbox + CROP_PAD'i kareye genişletir; mümkünse görüntü içine kaydırır."""
    r0, c0, r1, c1 = bbox
    r0, c0, r1, c1 = r0 - CROP_PAD, c0 - CROP_PAD, r1 + CROP_PAD, c1 + CROP_PAD
    side = max(r1 - r0, c1 - c0)
    R0 = int(round((r0 + r1) / 2 - side / 2))
    C0 = int(round((c0 + c1) / 2 - side / 2))
    R0 = min(max(R0, 0), max(H - side, 0)) if side <= H else (H - side) // 2
    C0 = min(max(C0, 0), max(W - side, 0)) if side <= W else (W - side) // 2
    return R0, C0, side


def _paste(src: np.ndarray, R0: int, C0: int, side: int) -> tuple:
    """src'den [R0:R0+side, C0:C0+side] penceresi; dışarısı 0. (pencere, geçerli maske)"""
    H, W = src.shape[:2]
    out = np.zeros((side, side) + src.shape[2:], dtype=src.dtype)
    valid = np.zeros((side, side), dtype=bool)
    sr0, sc0 = max(R0, 0), max(C0, 0)
    sr1, sc1 = min(R0 + side, H), min(C0 + side, W)
    if sr1 > sr0 and sc1 > sc0:
        out[sr0 - R0:sr1 - R0, sc0 - C0:sc1 - C0] = src[sr0:sr1, sc0:sc1]
        valid[sr0 - R0:sr1 - R0, sc0 - C0:sc1 - C0] = True
    return out, valid


def _outline(mask: np.ndarray, width: int) -> np.ndarray:
    if not mask.any():
        return mask
    return mask & ~ndi.binary_erosion(mask, iterations=width, border_value=0)


def render_crop(img, labels, flag: dict, show_others: bool = False):
    """224×224 RGB kırpıntı (PIL.Image).

    merge: nesne kırmızı kontur; split: nesne kırmızı, komşu mavi kontur;
    miss: bölge camgöbeği kutu. bbox etrafında 10 px pay, sonra 224×224'e ölçek.
    """
    from PIL import Image

    rgb = _to_uint8_rgb(img)
    labels = np.asarray(labels)
    H, W = labels.shape
    bbox = tuple(flag["bbox"])
    nb = int(flag.get("neighbor_id", 0) or 0)
    if flag["type"] == "split" and nb:
        # komşu da tam görünsün: pencere = nesne ∪ komşu bbox'ı
        sl = ndi.find_objects((labels == nb).astype(np.int32))
        if sl and sl[0] is not None:
            rs, cs = sl[0]
            bbox = (min(bbox[0], rs.start), min(bbox[1], cs.start),
                    max(bbox[2], rs.stop), max(bbox[3], cs.stop))
    R0, C0, side = _square_window(bbox, H, W)

    crop, valid = _paste(rgb, R0, C0, side)
    lab, _ = _paste(labels, R0, C0, side)

    # görünürlük için yüzdelik germe (renk tonu korunur: kanallar birlikte)
    x = crop.astype(np.float64)
    if valid.any():
        lo, hi = np.percentile(x[valid], (0.5, 99.5))
        if hi - lo > 1e-6:
            x = np.clip((x - lo) / (hi - lo), 0, 1) * 255.0
    x[~valid] = 0

    S = CROP_SIZE
    big = transform.resize(x, (S, S, 3), order=1, preserve_range=True,
                           anti_aliasing=side > S)
    lab = transform.resize(lab, (S, S), order=0, preserve_range=True,
                           anti_aliasing=False).astype(np.int64)
    out = np.clip(big, 0, 255).astype(np.uint8)

    if show_others:
        others = (lab > 0) & (lab != flag.get("obj_id", 0)) & (lab != flag.get("neighbor_id", 0))
        edge = segmentation.find_boundaries(lab * others, mode="inner")
        out[edge] = YELLOW

    t = flag["type"]
    if t in ("merge", "split"):
        out[_outline(lab == flag["obj_id"], LINE_PX)] = RED
        if t == "split" and flag.get("neighbor_id", 0):
            out[_outline(lab == flag["neighbor_id"], LINE_PX)] = BLUE
    elif t == "miss":
        s = S / side
        r0, c0, r1, c1 = flag["bbox"]
        # kutu bölgenin hemen dışına çizilir (bölgeyi örtmesin)
        a0 = int(np.floor((r0 - R0) * s)) - LINE_PX
        b0 = int(np.floor((c0 - C0) * s)) - LINE_PX
        a1 = int(np.ceil((r1 - R0) * s)) + LINE_PX
        b1 = int(np.ceil((c1 - C0) * s)) + LINE_PX
        a0, b0 = max(a0, 0), max(b0, 0)
        a1, b1 = min(a1, S), min(b1, S)
        out[a0:a0 + LINE_PX, b0:b1] = CYAN
        out[a1 - LINE_PX:a1, b0:b1] = CYAN
        out[a0:a1, b0:b0 + LINE_PX] = CYAN
        out[a0:a1, b1 - LINE_PX:b1] = CYAN
    else:
        raise ValueError(f"Bilinmeyen işaret tipi: {t!r}")

    return Image.fromarray(out)   # (S, S, 3) uint8 -> RGB
