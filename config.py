# ---------------- config.py (Aykut oluşturur, Gün 1; DEFAULT_PARAMS'ı Elif günceller, Gün 2)
# lopuhin düzeltmeli sürüm. Yapı: <img_id>/images/<img_id>.png ve <img_id>/masks/*.png
DATA_DIR = "data/stage1_train"
PARAM_RANGES = {"sigma": (0.5, 3.0), "min_size": (10, 200),
                "min_distance": (3, 25), "thr_scale": (0.7, 1.3)}
DEFAULT_PARAMS = {"threshold": "otsu", "thr_scale": 0.85, "sigma": 0.5,
                  "min_size": 40, "min_distance": 8}      # dev grid'i, results/dev_grid.csv
# Seçim: ana sonuç fluo olduğu için fluo'da en iyi set (0.502). Bütün dev'de thr_scale 1.0 ile neredeyse eşit (0.411 / 0.413).
MAX_ITER = 5
MAX_VLM_QUESTIONS = 8
VLM_MODEL = "Qwen/Qwen3-VL-4B-Instruct"                    # torch.float16, Colab T4

# --- Ek sabitler (yol haritasında adı geçen değerler; imzaları etkilemez) ---
SEED = 0                                  # 7. bölüm: bütün betiklerde seed = 0
SPLITS_PATH = "data/splits.json"
FIXTURES_DIR = "data/fixtures"
N_DEV = 40                                # 2. bölüm: dev 40 görüntü
N_TEST = 120                              # 2. bölüm: test 120 görüntü (Karar 1'e göre 80 olabilir)
MIN_RARE_DEV = 6                          # bf ve he'den dev'de (varsa) en az 6'şar
