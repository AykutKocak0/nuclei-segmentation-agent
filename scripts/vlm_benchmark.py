"""Karar 1 için süre ve bellek ölçümü (Cihat, C1). Colab T4'te çalıştırın.

Kullanım:
    python scripts/vlm_benchmark.py                   # data/fixtures/ varsa onu, yoksa sentetik görüntü kullanır
    python scripts/vlm_benchmark.py --n_test 120

Ölçülen: 224x224 kırpıntıyla 20 çağrı, tam görüntüyle 5 çağrı (önbellek kapalı), GPU bellek tepe değeri.
Karar 1 kuralı (Yol haritası bölüm 4):
    tahmini süre = n_test × 3 (ortalama deneme) × MAX_VLM_QUESTIONS × saniye/çağrı
    > 6 saat ise önce MAX_VLM_QUESTIONS = 5; hâlâ fazlaysa test seti 80 görüntü.
"""
import argparse
import glob
import os
import time

import numpy as np
from PIL import Image

from _common import ROOT  # noqa: F401  (sys.path)


def sample_images(data_dir=None, n=8):
    if data_dir and os.path.isdir(data_dir):  # gerçek görüntüler (stage1_train), sabit seed ile
        paths = sorted(glob.glob(os.path.join(data_dir, "*", "images", "*.png")))
        rng = np.random.default_rng(0)
        pick = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
        out = []
        for i in pick:
            a = np.asarray(Image.open(paths[i]))
            out.append(np.stack([a] * 3, -1) if a.ndim == 2 else np.ascontiguousarray(a[..., :3]))
        return out
    fx = sorted(glob.glob("data/fixtures/*_img.npy"))
    if fx:
        return [np.load(p) for p in fx]
    rng = np.random.default_rng(0)
    from skimage import draw, filters
    a = np.zeros((520, 696))
    for _ in range(40):
        rr, cc = draw.ellipse(rng.uniform(20, 500), rng.uniform(20, 676), rng.uniform(8, 14), rng.uniform(8, 14),
                              shape=a.shape)
        a[rr, cc] = rng.uniform(0.5, 1)
    a = filters.gaussian(a, 1.2) + 0.05 * rng.normal(size=a.shape)
    a = (255 * np.clip(a, 0, 1)).astype(np.uint8)
    return [np.stack([a] * 3, -1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_test", type=int, default=120)
    ap.add_argument("--crops", type=int, default=20)
    ap.add_argument("--full", type=int, default=5)
    ap.add_argument("--data", default="data/stage1_train", help="gerçek görüntü klasörü (yoksa fixtures/sentetik)")
    a = ap.parse_args()
    os.environ["VLM_CACHE"] = "/tmp/vlm_bench_cache.json"  # ölçüm önbellekten etkilenmesin
    if os.path.exists(os.environ["VLM_CACHE"]):
        os.remove(os.environ["VLM_CACHE"])

    import torch
    from src import vlm

    t = time.time()
    vlm.load_model()
    print(f"model yükleme: {time.time() - t:.0f} sn, GPU bellek: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    imgs = sample_images(a.data)
    print(f"{len(imgs)} örnek görüntü")
    rng = np.random.default_rng(0)
    torch.cuda.reset_peak_memory_stats()

    q = vlm.question_for("merge")["prompt"]
    crop_t = []
    for i in range(a.crops):
        im = imgs[i % len(imgs)]
        r, c = rng.integers(0, im.shape[0] - 64), rng.integers(0, im.shape[1] - 64)
        crop = Image.fromarray(im[r:r + 64, c:c + 64]).resize((224, 224))
        t = time.time()
        ans = vlm.vlm_ask([crop], q + f" (#{i})", max_new_tokens=8)  # sayaç: her prompt farklı, önbellek devre dışı
        crop_t.append(time.time() - t)
    full_t = []
    for i in range(a.full):
        im = vlm._limit_pixels(vlm._to_pil(imgs[i % len(imgs)]), vlm.FULL_IMAGE_MAX_PIXELS)
        t = time.time()
        ans = vlm.vlm_ask([im], vlm.COUNT_PROMPT + f" (#{i})", 16)
        full_t.append(time.time() - t)
        if i == 0:
            print(f"örnek B1 cevabı: {ans!r} -> {vlm.parse_int(ans)}")
    peak = torch.cuda.max_memory_allocated() / 1e9
    sc = float(np.median(crop_t[1:] if len(crop_t) > 1 else crop_t))
    sf = float(np.median(full_t))
    print(f"kırpıntı çağrısı: medyan {sc:.2f} sn  |  tam görüntü çağrısı: medyan {sf:.2f} sn  |  tepe bellek {peak:.1f} GB")
    for q_max in (8, 5):
        hours = a.n_test * 3 * q_max * sc / 3600
        print(f"tahmini test süresi (n_test={a.n_test}, MAX_VLM_QUESTIONS={q_max}): {hours:.1f} saat")
    print(f"B1, 664 görüntünün tamamı için tahmini süre: {664 * sf / 60:.0f} dk")
    print("Karar 1: 8 soruyla 6 saati geçiyorsa MAX_VLM_QUESTIONS = 5; hâlâ geçiyorsa test seti 80.")


if __name__ == "__main__":
    main()
