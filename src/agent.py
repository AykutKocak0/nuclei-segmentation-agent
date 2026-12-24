"""Ajan döngüsü (Aykut, A3). Döngü: yol haritası 1. bölüm; durma/final: 6. bölüm.

Bir görüntü için:
  route → params = DEFAULT_PARAMS → [segment → flag_objects → verify → (dur | plan)] × en fazla max_iter
  Final = en az n_estimated (K7); eşitlikte en düşük flagged_share; o da eşitse en erken deneme.
  Düzelme belirgin değilse ilk deneme kalır (K8).

EKİP KARARLARI (14 Aralık, grupta onaylandı):
  K1. n_vlm_calls = verify'da sorulan (asked=True) öğe sayısı; plan() çağrıları dahil değil.
  K2. vlm_cache_hits = verify öğelerindeki "cache_hit": bool alanlarının toplamı
      (Cihat verify'a ekliyor; alan yoksa 0 sayılır).
  K3. Her denemenin verify çıktısı ayrıca <img_id>_a<k>_flags.json dosyasına yazılır
      (demo ve hata analizi için; JSONL formatını değiştirmez).
  K4. Tip bazında VLM'i kapatma verify() içinde yapılır; döngü bundan etkilenmez.
  K5. Sadece-istatistik ablasyonunda (use_vlm=False) planlayıcı kurallı sürümdür
      (rule_plan; LLM yok, CPU'da çalışır). Eleştirmen ile birlikte planlayıcı da değiştiği
      için bu fark raporda sınırlılık olarak yazılır.
  K6. flag_objects denemenin params'ı GEÇİLMEDEN çağrılır (Elif'in sorusu, Aykut kararı):
      eleştirmen her denemede aynı sabit referansla (DEFAULT_PARAMS) ölçer. Böylece
      denemelerin n_confirmed / flagged_share değerleri karşılaştırılabilir kalır ve
      thr_scale düştükçe miss eşiğinin de düşüp işaretlerin hiç bitmemesi önlenir.
  K7. (23 Aralık) Final seçimi onaylanan sayıya değil tahmine bakar (Cihat'ın önerisi). max_q sınırı
      yüzünden kalabalık görüntülerde n_confirmed 8'de takılıyor, düzelme görünmüyordu.
      Tip başına: estimated = onaylanan + (sorulanlardaki onay oranı) × (sorulmayan sayısı).
      Hiç sorulmayan tipte (ör. vlm.STATS_ONLY_TYPES) estimated = confirmed.
      JSONL'ye iki alan eklenir: "estimated" (confirmed gibi tip başına) ve "n_estimated".
      confirmed / n_confirmed ve durma kuralı değişmez. Sınırlılık: en şüpheli işaretler
      sorulduğu için tahmin gerçek sayıdan biraz yüksek çıkar.
  K8. (23 Aralık) İlk denemeden (DEFAULT_PARAMS, yani B2) ancak belirgin düzelme varsa vazgeçilir:
      n_estimated en az FINAL_MIN_DROP kadar VE FINAL_MIN_RATIO oranında azalmalı. Aksi halde eleştirmenin
      tek bir yanlış cevabı daha kötü bir denemeyi seçtirebiliyordu.

VARSAYIMLAR (yol haritası kural 6):
  V1. plan()'ın döndürdüğü "params" kısmi olabilir: mevcut parametrelerle birleştirilir.
      Bilinmeyen anahtarlar atılır. threshold {"otsu","adaptive"} dışındaysa eski değer kalır.
      Sayısal değerler PARAM_RANGES'e kırpılır; min_size ve min_distance tam sayıya yuvarlanır.
  V2. Kırpma sonrası daha önce denenmiş bir set çıkarsa döngü durur. plan alanına
      "agent_note": "duplicate_after_clip" eklenir.
  V3. Döngü onaylanmış hata 0 olduğu için ya da max_iter'e ulaşıldığı için durursa plan()
      çağrılmaz ve o satırın "plan" alanı null olur.
  V4. out_dir göreli verilirse depo köküne göre çözülür.
  V5. rule_plan adım büyüklükleri (yol haritasında yok): min_distance ±3 sonra ±1,
      sigma ±0.5 sonra ±0.25, thr_scale −0.1 sonra −0.05. Baskın tip = en çok onaylanmış
      hata tipi (eşitlikte merge > split > miss). Baskın tipte geçerli hamle kalmazsa sıradaki
      tipe geçilir; hiç kalmazsa "stop".
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import config
from src.data import load_image

try:  # Elif'in ve Cihat'ın modülleri; testlerde sahte sürümlerle değiştirilir
    from src import tools
except ImportError:  # pragma: no cover
    tools = None
try:
    from src import vlm
except ImportError:  # pragma: no cover
    vlm = None

ROOT = Path(__file__).resolve().parents[1]
FLAG_TYPES = ("merge", "split", "miss")
INT_PARAMS = ("min_size", "min_distance")
THRESHOLDS = ("otsu", "adaptive")


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.ndarray, tuple)):
        return list(o)
    raise TypeError(f"JSON'a çevrilemiyor: {type(o)}")


def resolve_dir(out_dir: str) -> Path:
    p = Path(out_dir)
    return p if p.is_absolute() else ROOT / p


def sanitize_params(current: dict, proposed: dict | None) -> dict:
    """V1: plan'ın önerisini mevcut parametrelerle birleştirip PARAM_RANGES'e kırpar."""
    new = dict(current)
    for k, v in (proposed or {}).items():
        if k == "threshold":
            if v in THRESHOLDS:
                new[k] = v
        elif k in config.PARAM_RANGES:
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            lo, hi = config.PARAM_RANGES[k]
            v = min(max(v, lo), hi)
            new[k] = int(round(v)) if k in INT_PARAMS else round(v, 4)
    return new


_RULE_MOVES = {   # V5: (parametre, değişim) — sırayla denenir
    "merge": [("min_distance", -3), ("sigma", -0.5), ("min_distance", -1), ("sigma", -0.25)],
    "split": [("min_distance", +3), ("sigma", +0.5), ("min_distance", +1), ("sigma", +0.25)],
    "miss": [("thr_scale", -0.1), ("threshold", "adaptive"), ("thr_scale", -0.05)],
}


def rule_plan(history: list) -> dict:
    """Kurallı planlayıcı (K5). plan() ile aynı imza ve dönüş biçimi; LLM kullanmaz.

    Yol haritası 6. bölüm: merge çoksa min_distance/sigma düşür, split çoksa artır,
    miss çoksa thr_scale düşür ya da threshold = "adaptive". En az bir parametre değişir,
    daha önce denenmiş bir set önerilmez, değerler PARAM_RANGES'e kırpılır.
    """
    if not history:
        return {"action": "stop", "reason": "boş geçmiş"}
    last = history[-1]
    current = dict(last["params"])
    tried = [dict(r["params"]) for r in history]
    counts = last.get("confirmed") or {}
    order = sorted((t for t in FLAG_TYPES if counts.get(t, 0) > 0),
                   key=lambda t: (-counts.get(t, 0), FLAG_TYPES.index(t)))
    for t in order:
        for key, delta in _RULE_MOVES[t]:
            if key == "threshold":
                proposal = {"threshold": delta}
            elif key == "thr_scale" and current.get("threshold") != "otsu":
                continue                      # thr_scale sadece Otsu'da geçerli
            else:
                proposal = {key: current[key] + delta}
            new = sanitize_params(current, proposal)
            if new != current and new not in tried:
                return {"action": "retry", "params": new}
    return {"action": "stop", "reason": "geçerli hamle kalmadı"}


def estimate_errors(checked: list) -> dict:
    """K7: verify çıktısından tip başına tahmini gerçek hata sayısı."""
    out = {}
    for t in FLAG_TYPES:
        items = [f for f in checked if f["type"] == t]
        asked = [f for f in items if f.get("asked")]
        rest = [f for f in items if not f.get("asked")]
        est = float(sum(bool(f.get("confirmed")) for f in items))
        if asked:
            rate = sum(bool(f.get("confirmed")) for f in asked) / len(asked)
            # sorulmadan onaylananlar zaten sayıldı; oran sadece kalanlara uygulanır
            est += rate * sum(not f.get("confirmed") for f in rest)
        out[t] = round(est, 2)
    return out


FINAL_MIN_DROP, FINAL_MIN_RATIO = 1, 0.25                                     # K8


def select_final(rows: list) -> int:
    """Final denemenin numarası (attempt). rows: JSONL satırları.

    n_estimated olmayan eski loglarda n_confirmed kullanılır.
    """
    def errors(r):
        return r.get("n_estimated", r["n_confirmed"])

    best = min(rows, key=lambda r: (errors(r), r["flagged_share"], r["attempt"]))
    first = min(rows, key=lambda r: r["attempt"])
    drop = errors(first) - errors(best)
    if drop < FINAL_MIN_DROP or drop < FINAL_MIN_RATIO * errors(first):                 # K8
        best = first
    return int(best["attempt"])


def _count(items, key=None):
    out = {t: 0 for t in FLAG_TYPES}
    for f in items:
        if key is None or f.get(key):
            out[f["type"]] = out.get(f["type"], 0) + 1
    return out


def attempt_paths(out: Path, img_id: str, k: int) -> tuple:
    return out / f"{img_id}_a{k}.npz", out / f"{img_id}_a{k}_flags.json"


def run_agent(img_id: str, use_vlm: bool = True, max_iter: int = 5,
              out_dir: str = "runs/agent", max_q: int = config.MAX_VLM_QUESTIONS,
              plan_fn=None) -> dict:
    """dönüş: {"img_id", "modality", "final_attempt", "n_attempts", "n_vlm_calls", "seconds"}

    use_vlm=False → her işaret confirmed=True sayılır (sadece-istatistik ablasyonu);
    bu durumda çağıran out_dir="runs/agent_statsonly" verir.
    plan_fn: opsiyonel; verilmezse use_vlm=True iken vlm.plan, use_vlm=False iken
    rule_plan kullanılır (K5).
    """
    if tools is None or (use_vlm and vlm is None):
        raise ImportError("src.tools / src.vlm bulunamadı")
    if plan_fn is None:
        plan_fn = vlm.plan if use_vlm else rule_plan

    t_start = time.perf_counter()
    out = resolve_dir(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img = load_image(img_id)
    modality = tools.route(img)
    params = dict(config.DEFAULT_PARAMS)
    tried = [params]
    rows = []
    labels_by_attempt = {}
    jsonl = out / f"{img_id}.jsonl"

    with open(jsonl, "w", encoding="utf-8") as fh:
        for k in range(1, max_iter + 1):
            t0 = time.perf_counter()
            labels = np.asarray(tools.segment(img, modality, params)).astype(np.int32)
            flags = tools.flag_objects(img, labels, modality)
            if not use_vlm:
                checked = [dict(f, asked=False, confirmed=True, vlm_answer="") for f in flags]
            elif flags:
                checked = vlm.verify(img, labels, flags, max_q=max_q)
            else:
                checked = []

            n_objects = int(len(np.unique(labels[labels > 0])))
            confirmed = _count(checked, "confirmed")
            estimated = estimate_errors(checked)                                         # K7
            row = {
                "img_id": img_id, "attempt": k, "modality": modality, "params": dict(params),
                "n_objects": n_objects, "flags": _count(flags), "confirmed": confirmed,
                "n_confirmed": int(sum(confirmed.values())),
                "estimated": estimated, "n_estimated": round(sum(estimated.values()), 2),
                "flagged_share": len(flags) / max(n_objects, 1),
                "n_vlm_calls": int(sum(bool(f.get("asked")) for f in checked)),        # V4
                "vlm_cache_hits": int(sum(bool(f.get("cache_hit")) for f in checked)),  # V4
                "seconds": 0.0, "plan": None,
            }
            npz, flags_json = attempt_paths(out, img_id, k)
            np.savez_compressed(npz, labels=labels)
            flags_json.write_text(json.dumps(checked, default=_jsonable), encoding="utf-8")  # V5
            labels_by_attempt[k] = labels

            stop = row["n_confirmed"] == 0 or k == max_iter                              # V3
            if not stop:
                plan_out = plan_fn(rows + [row])
                row["plan"] = plan_out
                if not isinstance(plan_out, dict) or plan_out.get("action") != "retry":
                    stop = True
                else:
                    new_params = sanitize_params(params, plan_out.get("params"))
                    if new_params in tried:                                                 # V2
                        row["plan"] = dict(plan_out, agent_note="duplicate_after_clip")
                        stop = True
                    else:
                        params = new_params
                        tried.append(params)

            row["seconds"] = round(time.perf_counter() - t0, 3)
            rows.append(row)
            fh.write(json.dumps(row, default=_jsonable) + "\n")
            fh.flush()
            if stop:
                break

    final = select_final(rows)
    np.savez_compressed(out / f"{img_id}_final.npz", labels=labels_by_attempt[final])
    return {"img_id": img_id, "modality": modality, "final_attempt": final,
            "n_attempts": len(rows), "n_vlm_calls": sum(r["n_vlm_calls"] for r in rows),
            "seconds": round(time.perf_counter() - t_start, 3)}


def read_jsonl(path) -> list:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
