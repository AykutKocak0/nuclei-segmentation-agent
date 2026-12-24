"""VLM ve planlayıcı modülü.

Sahibi: Cihat (Yol haritası, bölüm 5: C1, C3, C4).
İmzalar Yol haritası bölüm 6 ile birebir aynıdır; değiştirmeyin:

    vlm_ask(images, prompt, max_new_tokens=16) -> str
    count_nuclei(img) -> int
    verify(img, labels, flags, max_q=8) -> list
    plan(history) -> dict

Arka uç seçimi:
    * Ortam değişkeni VLM_BACKEND=stub ise ya da use_stub() çağrıldıysa sahte arka uç kullanılır.
      Sahte arka uç her soruya "ONE" der; plan() bu durumda kural tabanlı çalışır.
    * Aksi halde ilk vlm_ask çağrısında Qwen3-VL-4B-Instruct float16 olarak GPU'ya yüklenir
      (Colab T4). Elle yüklemek için load_model().

Önbellek: anahtar = sha1(model adı + görüntülerin PNG baytları + prompt + max_new_tokens).
Dosya: ortam değişkeni VLM_CACHE (varsayılan cache/vlm_cache.json). Colab'da Drive'a yönlendirin.
Sahte arka ucun cevapları önbelleğe yazılmaz.
"""
from __future__ import annotations

import atexit
import copy
import hashlib
import io
import json
import logging
import os
import re
import time

import numpy as np
from PIL import Image

log = logging.getLogger("vlm")

# ----------------------------------------------------------------------------- config
try:  # config.py Aykut'un dosyası; henüz yoksa aynı varsayılanlar kullanılır
    import config as _config  # type: ignore
except ImportError:  # pragma: no cover
    _config = None


def _cfg(name, default):
    return getattr(_config, name, default) if _config is not None else default


MODEL_ID = _cfg("VLM_MODEL", "Qwen/Qwen3-VL-4B-Instruct")
PARAM_RANGES = _cfg("PARAM_RANGES", {"sigma": (0.5, 3.0), "min_size": (10, 200),
                                     "min_distance": (3, 25), "thr_scale": (0.7, 1.3)})
MAX_VLM_QUESTIONS = _cfg("MAX_VLM_QUESTIONS", 8)

# B1'de tam görüntü bu piksel sayısının üstündeyse orantılı küçültülür (T4 belleği ve süre için).
FULL_IMAGE_MAX_PIXELS = 1024 * 1024

# Kırpıntı bankasındaki ölçüme göre (C3) VLM'in şans seviyesinde kaldığı tipler buraya yazılır.
# Bu tiplerdeki işaretler VLM'e sorulmaz, istatistikle onaylanmış sayılır.
# split: en iyi soru sınırda (dengeli doğruluk fluo 0.64, he 0.56; results/critic_summary.csv).
# İşaretlerin çoğu tek tek yanlış, ama fazla bölmede sayıları arttığı için döngüde fren görevi görüyor.
STATS_ONLY_TYPES: set = {"split"}
# VLM bu tipte işe yaramıyor VE istatistik işaretlerinin çoğu yanlış alarm ise: bu tipteki işaretler
# sorulmaz ve ONAYLANMAMIŞ sayılır (döngü bu tip yüzünden tekrar denemez).
# miss: VLM ayırt edemiyor (en iyi soru fluo 0.55, he 0.54).
# Bedeli: kaçan çekirdek n_confirmed'e yansımaz.
IGNORED_TYPES: set = {"miss"}

# ----------------------------------------------------------------------------- prompts
_CTX = "This is a zoomed-in crop from a microscopy image of cell nuclei. "

# Her tip için birden fazla soru şablonu: kırpıntı bankasında karşılaştırılır (scripts/critic_accuracy.py).
# "yes": bu cevap gelirse işaret ONAYLANMIŞ sayılır; "no": onaylanmamış.
QUESTION_VARIANTS = {
    "merge": [
        {"prompt": _CTX + "Is the region outlined in red ONE cell nucleus or MORE than one? "
                          "Answer with exactly one word: ONE or MORE.",
         "yes": "MORE", "no": "ONE"},
        {"prompt": _CTX + "Look only at the region outlined in red. Count the separate round nuclei "
                          "inside it. If there is a single nucleus answer ONE, if there are two or more "
                          "touching nuclei answer MORE. Answer with one word.",
         "yes": "MORE", "no": "ONE"},
        # 2: seçenek sırası ters (modelin ilk seçeneğe yatkınlığını sınamak için)
        {"prompt": _CTX + "Does the region outlined in red contain MORE than one nucleus, or only ONE? "
                          "Touching or overlapping nuclei count separately. Answer with exactly one word: MORE or ONE.",
         "yes": "MORE", "no": "ONE"},
        # 3: sayma; 2 ve üstü = onaylandı
        {"prompt": _CTX + "How many separate cell nuclei are inside the red outline? Touching or overlapping "
                          "nuclei count separately. Answer with a single number.",
         "count": "ge2"},
    ],
    "split": [
        {"prompt": _CTX + "Are the red-outlined and blue-outlined regions parts of the SAME nucleus "
                          "or DIFFERENT nuclei? Answer with exactly one word: SAME or DIFFERENT.",
         "yes": "SAME", "no": "DIFFERENT"},
        {"prompt": _CTX + "Two neighbouring regions are outlined, one in red and one in blue. "
                          "Together, do they form one single nucleus that was wrongly cut in two (answer SAME), "
                          "or are they two separate nuclei (answer DIFFERENT)? Answer with one word.",
         "yes": "SAME", "no": "DIFFERENT"},
        # 2: sayma; tam olarak 1 = aynı çekirdek = onaylandı
        {"prompt": _CTX + "Look at the area covered by the red and the blue outlines together. How many separate "
                          "nuclei does it contain? Answer with a single number.",
         "count": "eq1"},
    ],
    "miss": [
        # Miss kırpıntıları show_others=True ile çizilir: zaten bulunmuş çekirdekler ince sarı konturlu.
        {"prompt": _CTX + "Nuclei that were already found have a thin yellow outline. Inside the cyan box, "
                          "is there a nucleus with NO outline? Answer with exactly one word: YES or NO.",
         "yes": "YES", "no": "NO"},
        {"prompt": _CTX + "The cyan box marks a candidate region. Already segmented nuclei are outlined in "
                          "yellow. Does the cyan box contain a stained nucleus that has no yellow outline? "
                          "Answer with one word: YES or NO.",
         "yes": "YES", "no": "NO"},
        # 2: katı; parça, zemin ve konturlu çekirdeklerin parçaları sayılmaz
        {"prompt": _CTX + "Nuclei that were already found have a thin yellow outline. Is there a WHOLE, clearly "
                          "visible nucleus inside the cyan box that has no outline at all? Small fragments, "
                          "background texture, blur and parts of outlined nuclei do NOT count. If unsure, answer NO. "
                          "Answer with exactly one word: YES or NO.",
         "yes": "YES", "no": "NO"},
        # 3: sayma; 1 ve üstü = onaylandı
        {"prompt": _CTX + "Nuclei that were already found have a thin yellow outline. How many whole nuclei inside "
                          "the cyan box have no outline at all? Fragments, background texture and parts of outlined "
                          "nuclei do not count. Answer with a single number.",
         "count": "ge1"},
    ],
}
# Kırpıntı bankasındaki ölçümle seçildi (C3, dev seti). Skor = (yakalama + 1 - yanlış onay) / 2.
# merge 3: fluo 0.83, bf 0.89, he 0.54. split ve miss yukarıdaki ayarlar yüzünden sorulmaz;
# buradaki sıraları yalnızca o tipler yeniden açılırsa kullanılır.
ACTIVE_VARIANT = {"merge": 3, "split": 1, "miss": 0}

COUNT_PROMPT = ("This is a microscopy image of cell nuclei. How many cell nuclei are in this image? "
                "Answer with a single integer only.")

# ----------------------------------------------------------------------------- backend
_BACKEND = None          # callable(images: list[PIL.Image], prompt: str, max_new_tokens: int) -> str
_BACKEND_NAME = None     # "stub", "qwen" ya da testte verilen ad
_STATS = {"calls": 0, "cache_hits": 0, "model_calls": 0, "seconds": 0.0}


def _stub_backend(images, prompt, max_new_tokens):
    return "ONE"


def set_backend(fn, name: str):
    """Arka ucu elle ayarlar (testler ve deneyler için). name önbellek anahtarına girer."""
    global _BACKEND, _BACKEND_NAME
    _BACKEND, _BACKEND_NAME = fn, name


def use_stub():
    set_backend(_stub_backend, "stub")


def is_stub() -> bool:
    _ensure_backend(load=False)
    return _BACKEND_NAME == "stub"


def load_model(model_id: str = MODEL_ID):
    """Qwen3-VL'i GPU'ya float16 olarak yükler ve arka uç yapar. T4: ~9 GB."""
    import torch
    from transformers import AutoProcessor
    try:
        from transformers import Qwen3VLForConditionalGeneration as _M
    except ImportError:  # eski/yeni sürüm farkı
        from transformers import AutoModelForImageTextToText as _M

    if not torch.cuda.is_available():
        raise RuntimeError("GPU yok: Qwen3-VL CPU'da yüklenmez. GPU'suz ortamda VLM_BACKEND=stub kullanın "
                           "(plan() o zaman kural tabanlı çalışır).")
    kw = dict(device_map="cuda")
    try:
        model = _M.from_pretrained(model_id, dtype=torch.float16, **kw)
    except TypeError:  # transformers < 4.56 'torch_dtype' kullanır
        model = _M.from_pretrained(model_id, torch_dtype=torch.float16, **kw)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id)

    @torch.inference_mode()
    def _qwen(images, prompt, max_new_tokens):
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=list(images) if images else None,
                           return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
        trimmed = out[:, inputs["input_ids"].shape[1]:]
        return processor.batch_decode(trimmed, skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)[0].strip()

    set_backend(_qwen, model_id)
    return model, processor


def _ensure_backend(load: bool = True):
    if _BACKEND is not None:
        return
    if os.environ.get("VLM_BACKEND", "").lower() == "stub":
        use_stub()
    elif load:
        load_model()


# ----------------------------------------------------------------------------- cache
_CACHE = None
_CACHE_DIRTY = 0


def _cache_path():
    return os.environ.get("VLM_CACHE", "cache/vlm_cache.json")


def _load_cache():
    global _CACHE
    if _CACHE is None:
        p = _cache_path()
        try:
            with open(p, encoding="utf-8") as f:
                _CACHE = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            _CACHE = {}
    return _CACHE


def flush_cache():
    """Önbelleği diske yazar (atomik). Uzun koşularda periyodik olarak kendisi de çağrılır."""
    global _CACHE_DIRTY
    if _CACHE is None or _CACHE_DIRTY == 0:
        return
    p = _cache_path()
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_CACHE, f, ensure_ascii=False)
    os.replace(tmp, p)
    _CACHE_DIRTY = 0


atexit.register(flush_cache)


def _to_pil(img) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = a.astype(np.float64)
        a = (255 * (a - a.min()) / max(a.max() - a.min(), 1e-9)).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    return Image.fromarray(a[..., :3]).convert("RGB")


def _png_bytes(im: Image.Image) -> bytes:
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def _key(images, prompt, max_new_tokens):
    h = hashlib.sha1()
    h.update(str(_BACKEND_NAME).encode())
    for im in images:
        h.update(hashlib.sha1(_png_bytes(im)).digest())
    h.update(prompt.encode("utf-8"))
    h.update(str(max_new_tokens).encode())
    return h.hexdigest()


def stats() -> dict:
    """Sayaçların kopyası. run_agent deneme başına fark alarak n_vlm_calls ve vlm_cache_hits yazar."""
    return dict(_STATS)


def reset_stats():
    for k in _STATS:
        _STATS[k] = 0.0 if k == "seconds" else 0


# ----------------------------------------------------------------------------- public API
def vlm_ask(images: list, prompt: str, max_new_tokens: int = 16) -> str:
    """Görüntü(ler) + soru -> modelin metin cevabı. Önbellekli. images boş olabilir (sadece metin)."""
    global _CACHE_DIRTY
    _ensure_backend()
    ims = [_to_pil(i) for i in (images or [])]
    _STATS["calls"] += 1
    use_cache = _BACKEND_NAME != "stub"
    k = _key(ims, prompt, max_new_tokens) if use_cache else None
    if use_cache:
        c = _load_cache()
        if k in c:
            _STATS["cache_hits"] += 1
            return c[k]
    t0 = time.time()
    ans = _BACKEND(ims, prompt, max_new_tokens)
    _STATS["seconds"] += time.time() - t0
    _STATS["model_calls"] += 1
    if use_cache:
        _CACHE[k] = ans
        _CACHE_DIRTY += 1
        if _CACHE_DIRTY >= 25:
            flush_cache()
    return ans


def _limit_pixels(im: Image.Image, max_pixels: int) -> Image.Image:
    w, h = im.size
    if w * h <= max_pixels:
        return im
    s = (max_pixels / (w * h)) ** 0.5
    return im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC)


def parse_int(answer: str) -> int:
    m = re.search(r"\d+", answer or "")
    return int(m.group()) if m else -1


def count_nuclei(img) -> int:
    """B1: VLM görüntüye bir kez bakıp çekirdek sayısını söyler. Çözümlenemezse -1."""
    im = _limit_pixels(_to_pil(img), FULL_IMAGE_MAX_PIXELS)
    ans = vlm_ask([im], COUNT_PROMPT, max_new_tokens=16)
    n = parse_int(ans)
    if n < 0:
        log.warning("count_nuclei: cevap sayıya çevrilemedi: %r", ans)
    return n


def question_for(flag_type: str, variant: int | None = None) -> dict:
    v = ACTIVE_VARIANT[flag_type] if variant is None else variant
    return QUESTION_VARIANTS[flag_type][v]


def parse_answer(flag_type: str, answer: str, variant: int | None = None):
    """True = onaylandı, False = onaylanmadı, None = çözümlenemedi (onaylanmamış sayılır)."""
    q = question_for(flag_type, variant)
    if "count" in q:
        n = parse_int(answer)
        if n < 0:
            return None
        return {"ge2": n >= 2, "eq1": n == 1, "ge1": n >= 1}[q["count"]]
    words = re.findall(r"[A-Za-z]+", answer or "")
    if not words:
        return None
    first = words[0].upper()
    if first == q["yes"]:
        return True
    if first == q["no"]:
        return False
    # Model bazen cümleyle cevap verir: ilk kelime değilse cevapta geçen tek anahtar kelimeye bak.
    up = {w.upper() for w in words}
    if q["yes"] in up and q["no"] not in up:
        return True
    if q["no"] in up and q["yes"] not in up:
        return False
    return None


def _get_render():
    try:
        from src.tools import render_crop  # Elif
        return render_crop
    except Exception:  # Elif'in modülü henüz yoksa geçici çizim
        return _fallback_render


def _fallback_render(img, labels, flag, show_others=False):
    """Geçici kırpıntı çizimi (Elif'in render_crop'u gelene kadar). Aynı renk kuralları."""
    from skimage.segmentation import find_boundaries
    im = np.asarray(_to_pil(img)).copy()
    if show_others:
        keep = {flag.get("obj_id", 0), flag.get("neighbor_id", 0), 0}
        others = np.where(np.isin(labels, list(keep)), 0, labels)
        im[find_boundaries(others, mode="inner")] = (255, 220, 0)
    r0, c0, r1, c1 = flag["bbox"]
    H, W = im.shape[:2]
    r0, c0 = max(r0 - 10, 0), max(c0 - 10, 0)
    r1, c1 = min(r1 + 10, H), min(c1 + 10, W)
    if flag["type"] in ("merge", "split") and flag.get("obj_id", 0) > 0:
        im[find_boundaries(labels == flag["obj_id"], mode="inner")] = (255, 0, 0)
    if flag["type"] == "split" and flag.get("neighbor_id", 0) > 0:
        im[find_boundaries(labels == flag["neighbor_id"], mode="inner")] = (0, 90, 255)
    crop = im[r0:r1, c0:c1].copy()
    if flag["type"] == "miss":
        crop[[0, -1], :] = (0, 255, 255)
        crop[:, [0, -1]] = (0, 255, 255)
    return Image.fromarray(crop).resize((224, 224), Image.NEAREST)


def _render(render, img, labels, f):
    """Miss kırpıntılarında diğer nesneler sarı konturla çizilir (Elif'in render_crop show_others seçeneği)."""
    if f["type"] == "miss":
        try:
            return render(img, labels, f, show_others=True)
        except TypeError:  # show_others desteklemeyen eski çizim
            pass
    return render(img, labels, f)


def verify(img, labels, flags: list, max_q: int = MAX_VLM_QUESTIONS, render=None) -> list:
    """İşaretleri VLM'e sorar. flags'in kopyasını döndürür; her öğeye asked, confirmed, vlm_answer ve
    cache_hit (cevap önbellekten mi geldi; ekip kararı K2) eklenir.

    score'a göre azalan sırada ilk max_q işaret sorulur (STATS_ONLY_TYPES hariç).
    STATS_ONLY_TYPES'taki tipler sorulmaz ve onaylanmış sayılır. Sorulmayanlar confirmed=False.
    Çözümlenemeyen cevap onaylanmamış sayılır ve loglanır. Dönen liste girdiyle aynı sıradadır.
    """
    render = render or _get_render()
    out = copy.deepcopy(flags)
    for f in out:
        f["asked"], f["confirmed"], f["vlm_answer"], f["cache_hit"] = False, False, "", False
        if f["type"] in STATS_ONLY_TYPES:
            f["confirmed"] = True
    skip = STATS_ONLY_TYPES | IGNORED_TYPES
    order = sorted((i for i, f in enumerate(out) if f["type"] not in skip),
                   key=lambda i: -float(out[i].get("score", 0.0)))
    for i in order[:max_q]:
        f = out[i]
        q = question_for(f["type"])
        hits0 = _STATS["cache_hits"]
        ans = vlm_ask([_render(render, img, labels, f)], q["prompt"], max_new_tokens=8)
        f["cache_hit"] = _STATS["cache_hits"] > hits0
        res = parse_answer(f["type"], ans)
        if res is None:
            log.warning("verify: çözümlenemeyen cevap (%s, obj %s): %r", f["type"], f.get("obj_id"), ans)
        f["asked"], f["confirmed"], f["vlm_answer"] = True, bool(res), ans
    return out


# ----------------------------------------------------------------------------- planner
_NUMERIC = ("sigma", "min_size", "min_distance", "thr_scale")
_INTS = ("min_size", "min_distance")


def clip_params(p: dict) -> dict:
    """Parametreleri PARAM_RANGES'e kırpar ve yuvarlar."""
    q = dict(p)
    for k in _NUMERIC:
        if k in q and q[k] is not None:
            lo, hi = PARAM_RANGES[k]
            v = min(max(float(q[k]), lo), hi)
            q[k] = int(round(v)) if k in _INTS else round(v, 2)
    if q.get("threshold") not in ("otsu", "adaptive"):
        q["threshold"] = "otsu"
    return q


def _pkey(p: dict):
    q = clip_params(p)
    return tuple(sorted((k, q[k]) for k in q))


def _confirmed(entry: dict) -> dict:
    """Planlayıcının gördüğü hata sayıları: varsa döngünün tahmini ("estimated"), yoksa onaylananlar."""
    c = entry.get("estimated") or entry.get("confirmed") or {}
    return {t: int(round(c.get(t, 0))) for t in ("merge", "split", "miss")}


# Hata tipine göre denenecek hamleler: (parametre değişimleri, modele gösterilen etki). Sıra dev'de ölçüldü.
# LLM serbest sayı üretince merge'de ters yöne gidiyordu (dev: 70 hamlenin 66'sı), bu yüzden kod
# doğru yöndeki seçenekleri listeler, model aralarından seçer ya da durur.
_MOVES = {
    "merge": [({"thr_scale": +0.15, "min_distance": -2}, "higher threshold and closer markers: separates touching nuclei"),
              ({"thr_scale": +0.15}, "higher threshold: opens gaps between touching nuclei"),
              ({"min_distance": -2}, "closer markers: cuts large objects into more nuclei"),
              ({"sigma": -0.25}, "less smoothing: keeps thin gaps between nuclei")],
    "split": [({"min_distance": +3}, "markers further apart: merges fragments of one nucleus"),
              ({"sigma": +0.25}, "more smoothing: merges fragments of one nucleus"),
              ({"min_distance": +6}, "markers much further apart: merges more fragments")],
    "miss": [({"thr_scale": -0.1}, "lower threshold: finds fainter nuclei"),
             ({"threshold": "adaptive"}, "local threshold: finds nuclei in dark areas")],
}
MAX_OPTIONS = 4


def _best_attempt(history: list) -> dict:
    """Şimdiye kadar en az hatalı deneme (eşitlikte en erken); yeni hamleler buradan başlar."""
    return min(history, key=lambda h: sum(_confirmed(h).values()))


def plan_options(history: list) -> list:
    """[(params, etki)]: baskın hatadan başlayarak denenmemiş, aralık içindeki en fazla MAX_OPTIONS seçenek."""
    best = _best_attempt(history)
    c, p = _confirmed(best), clip_params(dict(best["params"]))
    tried = {_pkey(h["params"]) for h in history}
    out = []
    for t in sorted(c, key=lambda t: -c[t]):
        if c[t] == 0:
            continue
        for change, effect in _MOVES[t]:
            if "thr_scale" in change and p["threshold"] != "otsu":
                continue                                    # thr_scale sadece Otsu'da geçerli
            new = clip_params({**p, **{k: v if isinstance(v, str) else p[k] + v for k, v in change.items()}})
            if any(new[k] == p[k] for k in change):         # aralığın sınırı: hamle etkisiz
                continue
            if _pkey(new) not in tried:
                tried.add(_pkey(new))
                out.append((new, effect))
    return out[:MAX_OPTIONS]


PLAN_PROMPT = """You tune a classical nuclei segmentation pipeline. After each attempt, a critic estimated the errors:
- merge: touching nuclei segmented as one object
- split: one nucleus cut into several objects

Attempts so far (oldest first):
{history}

The best attempt so far is attempt {best}. Options for the next attempt, starting from it:
{options}
0: stop, because no option is likely to reduce the errors

Choose the option that is most likely to reduce the total number of errors. Answer with ONLY the option number."""


def _plan_prompt(history, options=None):
    options = plan_options(history) if options is None else options
    rows = [json.dumps({"attempt": h.get("attempt"), "params": clip_params(h["params"]),
                        "n_objects": h.get("n_objects"), "errors": _confirmed(h)}) for h in history]
    best = _best_attempt(history)
    p = clip_params(dict(best["params"]))
    opts = [f"{n}: " + ", ".join(f"{k} {p[k]} -> {q[k]}" for k in q if q[k] != p[k]) + f" ({effect})"
            for n, (q, effect) in enumerate(options, 1)]
    return PLAN_PROMPT.format(history="\n".join(rows), best=best.get("attempt"), options="\n".join(opts))


def plan(history: list, use_llm: bool | None = None) -> dict:
    """Geçmiş denemelere bakıp yeni parametre önerir ya da durur.

    history: run_agent'ın JSONL satırları (en az bir öğe). Seçenekleri plan_options() üretir. use_llm=None
    ise sahte arka uçta ilk seçenek alınır, gerçek modelde seçimi LLM yapar. Geçersiz cevap "stop" sayılır.
    """
    if not history:
        return {"action": "stop", "reason": "geçmiş boş"}
    if sum(_confirmed(history[-1]).values()) == 0:
        return {"action": "stop", "reason": "onaylanmış hata yok"}
    options = plan_options(history)
    if not options:
        return {"action": "stop", "reason": "denenecek yeni parametre kalmadı"}
    if use_llm is None:
        use_llm = not is_stub()
    if not use_llm:
        return {"action": "retry", "params": options[0][0]}
    ans = vlm_ask([], _plan_prompt(history, options), max_new_tokens=8)
    n = parse_int(ans)
    if 1 <= n <= len(options):
        return {"action": "retry", "params": options[n - 1][0], "option": n, "n_options": len(options)}
    reason = "planlayıcı durdurdu" if n == 0 else "geçersiz cevap"
    log.info("plan: stop (%s); ham cevap: %r", reason, ans[:200])
    return {"action": "stop", "reason": reason}
