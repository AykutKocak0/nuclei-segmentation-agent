# VLM ve planlayıcı (Cihat)

`src/vlm.py` Yol haritası bölüm 6'daki dört fonksiyonu sağlar: `vlm_ask`, `count_nuclei`, `verify`, `plan`.

**Arka uç.** `VLM_BACKEND=stub` ortam değişkeniyle sahte arka uç kullanılır (her soruya "ONE" der, `plan` kural tabanlı çalışır). GPU'suz geliştirme ve testler için. Aksi halde ilk çağrıda `Qwen/Qwen3-VL-4B-Instruct` float16 olarak yüklenir (Colab T4, ~9 GB). Elle yüklemek için `vlm.load_model()`.

**Önbellek.** Anahtar: model adı + görüntülerin PNG baytları + prompt + `max_new_tokens`. Dosya: `VLM_CACHE` (varsayılan `cache/vlm_cache.json`; Colab'da Drive'a yönlendirin). Her 25 yeni cevapta ve çıkışta diske yazılır; uzun koşularda `vlm.flush_cache()` çağırın.

**Diğer modüller için notlar.**
- `verify` her öğeye `asked`, `confirmed`, `vlm_answer` ve `cache_hit` ekler (ekip kararı K2). `run_agent` `n_vlm_calls` ve `vlm_cache_hits` değerlerini bunlardan sayar. `vlm.stats()` toplam sayaçları verir.
- `verify` kırpıntıları `src.tools.render_crop` (Elif) ile çizer. Miss işaretlerinde `show_others=True` geçer (diğer çekirdekler ince sarı konturlu), merge ve split'te geçmez. Elif'in modülü yoksa aynı kurallarla geçici bir çizim kullanılır.
- Tip bazında VLM'i kapatma `verify` içinde yapılır (`STATS_ONLY_TYPES`); ajan döngüsü bundan etkilenmez.
- GPU olmayan ortamda `VLM_BACKEND=stub` zorunludur; aksi halde `load_model` hata verir (model CPU'ya yüklenmez).
- `verify` ve `plan` imzadaki parametrelere ek olarak varsayılanlı opsiyonel parametre alır (`render`, `use_llm`); çağıranların bunları vermesi gerekmez.
- `plan`, sahte arka uçta kural tabanlı, gerçek modelde LLM ile çalışır. LLM çıktısı geçersizse, hiçbir parametre değişmemişse ya da daha önce denenmiş bir set önerilmişse `{"action": "stop", ...}` döner. Değerler `PARAM_RANGES`'e kırpılır.

**Ayar noktaları (sadece dev / kırpıntı bankası).** `QUESTION_VARIANTS` (tip başına soru şablonları), `ACTIVE_VARIANT` (seçilen şablon), `STATS_ONLY_TYPES` (VLM'in şans seviyesinde kaldığı tipler: sorulmaz, istatistikle onaylanmış sayılır). Değişiklikler raporda belirtilir.

**Sadece-istatistik ablasyonu.** Ekip kararı K5: `use_vlm=False` iken `run_agent` kurallı planlayıcıyı (`rule_plan`) kullanır, CPU'da çalışır. Eleştirmenle birlikte planlayıcı da değiştiği için raporda sınırlılık olarak yazılır.

**Yedek kırpıntı bankası.** `scripts/build_crop_bank_dev.py`, Elif'in E3 yöntemiyle aynı formatta bir bankayı dev setinden `data/crop_bank_cihat/` klasörüne üretir. Elif'in bankası gelince `critic_accuracy.py --bank data/crop_bank` kullanılır.

**Betikler.** `scripts/vlm_benchmark.py` (Karar 1), `scripts/run_b1_all.py` (B1 ön koşusu, 664 görüntü, splits.json gerekmez), `scripts/run_b1.py` (B1), `scripts/critic_accuracy.py` (eleştirmen doğruluğu), `scripts/error_analysis.py` (hata analizi). Colab'da adım adım: `notebooks/colab_run.ipynb`.

**Testler.** `python -m pytest tests/test_vlm.py -q` (GPU gerekmez).
