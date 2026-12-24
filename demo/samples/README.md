# Demo örnekleri

Veri seti (`data/stage1_train/`) ve koşu kayıtları (`runs/`) git'te olmadığı için demo temiz bir
kurulumda bu klasörü kullanır. Beş test görüntüsü ve dondurulmuş kodla yapılan test koşusunun değiştirilmemiş kayıtları
vardır. Görüntüler BBBC038v1'den (CC0), maskeler düzeltilmiş sürümdendir.

Seçim kuralı (`results/agent.csv` ve `results/b2.csv`, mAP farkı = ajan − B2):

| Görüntü | Neden seçildi |
| --- | --- |
| `5c235b94` | floresanda en büyük kazanç |
| `e5a7b8a9` | floresanda en büyük kayıp |
| `6aa7dd0c` | tek denemede biten floresanlar içinde mAP'i floresan medyanına en yakın olan |
| `af6b6173` | H&E içinde ortanca fark |
| `8d05fb18` | brightfield içinde ortanca fark (3 görüntü) |

İlk ikisi uç örneklerdir, tipik sonuç değildir.

- `data/<img_id>/images/<img_id>.png`: görüntü; `data/<img_id>/gt.npz`: doğru maskeler
- `logs/agent/`: `runs/agent/` ile aynı format
- `index.json`: demodaki sıra ve etiketler
