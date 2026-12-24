"""Gradio demo (Elif, E7).

    python demo/app.py            # http://127.0.0.1:7860
    python demo/app.py --share    # Colab'da: dışarıdan açılabilen geçici bağlantı

İki mod:
  1. Kayıtlı log (varsayılan): runs/<koşu>/ altındaki logları oynatır. GPU ve internet gerekmez.
  2. Canlı: "Run live" butonu run_agent'ı çağırır. GPU varsa VLM ile, yoksa use_vlm=False
     (sadece istatistik + kurallı plan) ile; hangisi olduğu ekranda yazar.

VARSAYIMLAR (kural 6):
  D1. Canlı koşu runs/demo_live/ altına yazar; runs/agent/ test logları asla değişmez.
  D2. Arayüz İngilizcedir (sunum ve rapor dili).
  D3. GT skoru sadece "Show ground-truth score" açılınca gösterilir; ajan GT'yi görmez.
  D4. Veri seti yoksa görüntüler, runs/agent/ yoksa kayıtlar demo/samples/ altından okunur
      (5 test görüntüsü, seçim kuralı demo/samples/README.md). src/ ve config.py değişmez;
      DATA_DIR sadece bu süreçte örnek klasöre çevrilir, böylece canlı mod da çalışır.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

import config  # noqa: E402
from src import tools  # noqa: E402
from src.agent import attempt_paths, read_jsonl, run_agent, select_final  # noqa: E402
from src import data  # noqa: E402
from src.data import data_dir, list_fixtures, list_image_ids, load_image, load_splits  # noqa: E402
from src.metrics import evaluate  # noqa: E402

RUNS = ROOT / "runs"
SAMPLES = ROOT / "demo" / "samples"
LIVE = "demo_live"
VIEW = 720                                   # overlay'in uzun kenarı (piksel)
GREEN, RED, BLUE, CYAN = (60, 220, 90), (255, 60, 60), (70, 130, 255), (0, 230, 230)
COLORS = {"merge": RED, "split": BLUE, "miss": CYAN}
LEGEND = ("**Overlay:** green = not flagged · red = merge suspect · blue = split suspect · "
          "cyan box = possibly missed nucleus. **Thick** = confirmed error, thin = not confirmed.")


# ---------------------------------------------------------------- veri
def use_samples_if_no_data() -> bool:
    """Veri seti yoksa DATA_DIR'i örnek klasöre çevirir (D4)."""
    if list_image_ids() or not (SAMPLES / "data").is_dir():
        return False
    config.DATA_DIR = str(SAMPLES / "data")
    return True


def sample_notes() -> dict:
    """{img_id: not}; demo/samples/index.json sırasıyla."""
    f = SAMPLES / "index.json"
    return {r["img_id"]: r["note"] for r in json.loads(f.read_text(encoding="utf-8"))} if f.exists() else {}


def run_dir(run: str) -> Path:
    """runs/<run>/; orada kayıt yoksa ve örneği varsa demo/samples/logs/<run>/ (D4)."""
    own, sample = RUNS / run, SAMPLES / "logs" / run
    return sample if sample.is_dir() and not any(own.glob("*.jsonl")) else own


def load_gt(img_id: str) -> np.ndarray:
    f = data_dir() / img_id / "gt.npz"                                              # D4
    return np.load(f)["labels"].astype(np.int32) if f.exists() else data.load_gt(img_id)


def list_runs() -> list:
    """Log içeren koşu klasörleri; 'agent' varsa ilk sırada. '_' ile başlayanlar deneme koşusudur."""
    names = {p.name for root in (RUNS, SAMPLES / "logs") if root.exists() for p in root.iterdir()
             if p.is_dir() and not p.name.startswith("_") and any(p.glob("*.jsonl"))}
    return sorted(names | {LIVE}, key=lambda n: (n != "agent", n == LIVE, n))


def list_images(split: str, run: str) -> list:
    """[(etiket, img_id)]; görüntüsü bulunanlar. Önce örnekler, sonra logu olanlar."""
    sp, fx = load_splits(), set(list_fixtures())
    ids = [i for i in sp[split] if i in fx or (data_dir() / i / "images").is_dir()]
    has = {i: (run_dir(run) / f"{i}_final.npz").exists() for i in ids}
    order, notes = {"fluo": 0, "he": 1, "bf": 2}, sample_notes() if run == "agent" else {}
    rank = {i: k for k, i in enumerate(notes)}
    ids.sort(key=lambda i: (not has[i], rank.get(i, len(rank)), order[sp["modality"][i]], i))
    return [(f"{sp['modality'][i]} · {i[:8]}" + (f" · {notes[i]}" if i in notes else "")
             + ("" if has[i] else "  (no log)"), i) for i in ids]


def load_run(run: str, img_id: str):
    """[{row, labels, flags}] ya da log yoksa/yarımsa None."""
    out = run_dir(run)
    if not img_id or not (out / f"{img_id}_final.npz").exists():
        return None
    items = []
    for row in read_jsonl(out / f"{img_id}.jsonl"):
        npz, fjson = attempt_paths(out, img_id, row["attempt"])
        flags = json.loads(fjson.read_text(encoding="utf-8")) if fjson.exists() else []
        items.append({"row": row, "labels": np.load(npz)["labels"], "flags": flags})
    return items or None


# ---------------------------------------------------------------- çizim
def base_view(img: np.ndarray) -> tuple:
    """(görüntü, ölçek): koyu görüntüler için kontrast germe + VIEW'e ölçekleme."""
    x = img.astype(np.float64)
    lo, hi = np.percentile(x, (0.5, 99.8))
    if hi - lo > 1e-6:
        x = np.clip((x - lo) / (hi - lo), 0, 1) * 255
    s = VIEW / max(img.shape[:2])
    size = (round(img.shape[1] * s), round(img.shape[0] * s))
    return Image.fromarray(x.astype(np.uint8)).resize(size, Image.BILINEAR), s


def overlay(img: np.ndarray, labels: np.ndarray, flags: list) -> Image.Image:
    view, s = base_view(img)
    out = np.array(view)
    lab = np.array(Image.fromarray(labels.astype(np.int32)).resize(view.size, Image.NEAREST))
    edge = find_boundaries(lab, mode="inner")
    n = int(lab.max()) + 1
    color = np.tile(np.array(GREEN, np.uint8), (n, 1))
    thick = np.zeros(n, bool)
    for f in flags:
        if f["type"] != "miss" and 0 < f["obj_id"] < n:
            color[f["obj_id"]] = COLORS[f["type"]]
            thick[f["obj_id"]] = bool(f.get("confirmed"))
    near = (lab > 0) & (ndi.distance_transform_edt(~edge) <= 1)
    out[near] = color[lab[near]]
    bold = lab * thick[lab]
    band = (bold > 0) & (ndi.distance_transform_edt(~edge) <= 3)
    out[band] = color[lab[band]]
    im = Image.fromarray(out)
    d = ImageDraw.Draw(im)
    for f in flags:
        if f["type"] == "miss":
            r0, c0, r1, c1 = f["bbox"]
            d.rectangle((c0 * s, r0 * s, c1 * s, r1 * s), outline=CYAN,
                        width=3 if f.get("confirmed") else 1)
    return im


def crop_gallery(img, labels, flags: list, limit: int = config.MAX_VLM_QUESTIONS) -> list:
    """VLM'e sorulanlar + sorulmadan onaylananlar (split); VLM'siz koşuda en şüpheli `limit` işaret."""
    by_score = sorted(flags, key=lambda f: -f["score"])
    asked = [f for f in by_score if f.get("asked")]
    auto = [f for f in by_score if f.get("confirmed") and not f.get("asked")]
    shown = asked + auto[:limit] if asked else by_score[:limit]
    out = []
    for f in shown:
        crop = tools.render_crop(img, labels, f, show_others=f["type"] == "miss")
        if f.get("asked"):
            verdict = "confirmed error" if f["confirmed"] else "not an error"
            cap = f"{f['type'].upper()}? VLM: {str(f['vlm_answer']).strip() or '(empty)'} → {verdict}"
        else:
            cap = f"{f['type'].upper()}: " + ("confirmed by statistics (not asked)" if asked else f["reason"])
        out.append((crop, cap))
    return out


# ---------------------------------------------------------------- metin / tablo
def stop_reason(rows: list) -> str:
    last = rows[-1]
    plan = last.get("plan") or {}
    if last["n_confirmed"] == 0:
        return "no confirmed errors left"
    if plan.get("agent_note") == "duplicate_after_clip":
        return "planner proposed parameters that were already tried"
    if plan.get("action") == "stop":
        return ("no untried parameter option left" if "parametre kalmadı" in str(plan.get("reason"))
                else "planner decided to stop")
    return f"reached the attempt limit ({len(rows)})"


def attempts_table(items: list, gt=None) -> pd.DataFrame:
    final = select_final([it["row"] for it in items])
    recs = []
    for it in items:
        r, p = it["row"], it["row"]["params"]
        rec = {"attempt": f"{r['attempt']}{' ★' if r['attempt'] == final else ''}"}
        if gt is not None:
            rec["mAP"] = round(evaluate(it["labels"], gt)["map"], 3)
        rec.update({
            "est. errors": r.get("n_estimated", r["n_confirmed"]), "confirmed": r["n_confirmed"],
            "flagged": sum(r["flags"].values()), "nuclei": r["n_objects"], "VLM": r["n_vlm_calls"],
            "min_dist": p["min_distance"], "sigma": p["sigma"],
            "thr_scale": p["thr_scale"] if p["threshold"] == "otsu" else "–",
            "threshold": p["threshold"], "min_size": p["min_size"]})
        recs.append(rec)
    return pd.DataFrame(recs)


def describe_attempt(items: list, k: int) -> str:
    row = items[k - 1]["row"]
    c = row["confirmed"]
    text = (f"### Attempt {k} of {len(items)}\n{row['n_objects']} nuclei, "
            f"{sum(row['flags'].values())} flagged, **{row['n_confirmed']} confirmed errors** "
            f"(merge {c['merge']}, split {c['split']}, miss {c['miss']}).")
    if k < len(items):
        new = items[k]["row"]["params"]
        diff = [f"`{q}` {row['params'][q]} → {new[q]}" for q in new if new[q] != row["params"].get(q)]
        text += "\n\n**Planner:** " + ", ".join(diff)
    else:
        text += f"\n\n**Stopped:** {stop_reason([it['row'] for it in items])}."
    return text


def gpu_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 — torch yoksa ya da bozuksa CPU modu
        return False


# ---------------------------------------------------------------- arayüz
def build_ui():
    import gradio as gr

    samples_only = use_samples_if_no_data()
    gpu = gpu_available()
    live_label = "▶ Run live (with VLM)" if gpu else "▶ Run live (no GPU: statistics only)"
    runs = list_runs()
    images = list_images("test", runs[0])

    def show_attempt(items, img_id, k):
        if not items:
            return None, "", []
        k = min(max(int(k or 1), 1), len(items))
        img, it = load_image(img_id), items[k - 1]
        return (overlay(img, it["labels"], it["flags"]), describe_attempt(items, k),
                crop_gallery(img, it["labels"], it["flags"]))

    def show_image(run, img_id, show_gt, note=""):
        if not img_id:
            return (None, None, None, "No image found. See README for the dataset.", None,
                    gr.update(choices=[], value=None), None, "", [])
        img = load_image(img_id)
        items = load_run(run, img_id)
        if items is None:
            msg = note or f"No saved log for this image in `runs/{run}/`. Press **Run live**."
            return (None, base_view(img)[0], None, msg, None,
                    gr.update(choices=[], value=None), None, "", [])
        gt = None
        if show_gt:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gt = load_gt(img_id)
        rows = [it["row"] for it in items]
        final = select_final(rows)
        head = (f"**Type:** {rows[0]['modality']} · **Attempts:** {len(rows)} · "
                f"**Final:** attempt {final} ({items[final - 1]['row']['n_objects']} nuclei) · "
                f"**VLM questions:** {sum(r['n_vlm_calls'] for r in rows)} · "
                f"source: `{run_dir(run).relative_to(ROOT).as_posix()}/`")
        choices = [r["attempt"] for r in rows]
        return (items, base_view(img)[0], overlay(img, items[final - 1]["labels"], []),
                (note + "\n\n" if note else "") + head, attempts_table(items, gt),
                gr.update(choices=choices, value=1), *show_attempt(items, img_id, 1))

    def refresh_images(split, run, show_gt):
        ims = list_images(split, run)
        first = ims[0][1] if ims else None
        return (gr.update(choices=ims, value=first), *show_image(run, first, show_gt))

    def live(split, img_id, show_gt):
        note = ("Live run with the VLM." if gpu else
                "Live run **without** the VLM (no GPU): every flag counts as confirmed.")
        if img_id:
            try:
                run_agent(img_id, use_vlm=gpu, out_dir=str(RUNS / LIVE))          # D1
            except Exception as e:  # noqa: BLE001 — sunumda arayüz çökmesin
                raise gr.Error(f"Live run failed: {type(e).__name__}: {e}. Use a saved log.") from e
        return (gr.update(choices=list_runs(), value=LIVE),
                gr.update(choices=list_images(split, LIVE), value=img_id),
                *show_image(LIVE, img_id, show_gt, note))

    with gr.Blocks(title="Agentic Nuclei Segmentation") as ui:
        gr.Markdown("# Agentic Nuclei Segmentation\nThe agent segments, flags suspicious nuclei, "
                    "asks a VLM about them, changes the parameters and tries again."
                    + ("\n\n*Dataset not found: showing the 5 bundled test images.*" if samples_only else ""))
        items = gr.State(None)
        with gr.Row():
            split = gr.Radio(["dev", "test"], value="test", label="Split", scale=1)
            run = gr.Dropdown(runs, value=runs[0], label="Saved run", scale=1)
            image = gr.Dropdown(images, value=images[0][1] if images else None, label="Image", scale=2)
            with gr.Column(scale=1):
                show_gt = gr.Checkbox(False, label="Show ground-truth score")
                live_btn = gr.Button(live_label, variant="primary")
        head = gr.Markdown()
        with gr.Row():
            original = gr.Image(label="Input", interactive=False)
            attempt_im = gr.Image(label="Selected attempt", interactive=False)
            final_im = gr.Image(label="Final result", interactive=False)
        gr.Markdown(LEGEND)
        with gr.Row():
            with gr.Column(scale=1):
                attempt = gr.Radio([], label="Attempt")
                attempt_md = gr.Markdown()
            with gr.Column(scale=2):
                table = gr.Dataframe(label="All attempts (★ = final, chosen by estimated errors)", interactive=False)
        gallery = gr.Gallery(label="Suspicious objects and VLM answers", columns=4, height=640,
                             object_fit="contain")

        view = [items, original, final_im, head, table, attempt, attempt_im, attempt_md, gallery]
        for c in (split, run):
            c.input(refresh_images, [split, run, show_gt], [image, *view])
        image.input(show_image, [run, image, show_gt], view)
        show_gt.input(show_image, [run, image, show_gt], view)
        attempt.input(show_attempt, [items, image, attempt], [attempt_im, attempt_md, gallery])
        live_btn.click(live, [split, image, show_gt], [run, image, *view])
        ui.load(show_image, [run, image, show_gt], view)
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="geçici genel bağlantı (Colab için)")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build_ui().launch(share=a.share, server_port=a.port, inbrowser=not a.share)


if __name__ == "__main__":
    main()
