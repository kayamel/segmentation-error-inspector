# segmentation-error-inspector

[English Documentation](README.md)

Tek bir ortalama Dice veya IoU skoru, bir segmentasyon modelinin nerede hata yaptığını göstermez. Küçük lezyonların hepsini kaçıran bir model, nesne sınırlarını olduğundan geniş çizen bir model ve boş arka planda hayalet lekeler üreten bir model aynı skoru alabilir. Nesnelerin küçük, arka planın büyük olduğu tıbbi ve uydu görüntülerinde bu durum sık görülür.

Bu araç, ikili bir tahmin maskesini referans (ground truth) maskesiyle karşılaştırır. Her pikseli TP, FP, FN ve TN bölgelerine ayırır, Dice, IoU, Precision ve Recall değerlerini hesaplar, baskın hata tipini belirten beş teşhis etiketinden birini atar ve hataların yerini görebilmen için renkli bir hata katmanı (overlay) üretir.

Yalnızca standart kütüphane, `numpy` ve `Pillow` kullanır.

![Segmentasyon Hata Senaryoları](docs/error_scenarios.png)

## Hata Teşhis Kategorileri

`gt_area = TP + FN` ve `pred_area = TP + FP` olsun. Kurallar bu sırayla kontrol edilir:

| Etiket | Tetiklenme koşulu |
| --- | --- |
| `missed_foreground` | Referansta pozitif piksel var ve tahmin tamamen boş, ya da Recall 0.5'in altında. |
| `spurious_prediction` | Referans tamamen boş ve tahminde pozitif piksel var, ya da Precision 0.5'in altında. |
| `boundary_overreach` | Recall ve Precision kabul edilebilir, `max(FP, FN) / gt_area >= 0.1` ve `FP > FN`. Model nesneyi olduğundan geniş çiziyor. |
| `boundary_underreach` | Yukarıdakiyle aynı, ancak `FN >= FP`. Model nesneyi olduğundan dar çiziyor. |
| `balanced` | İki maske de boş, ya da `max(FP, FN) / gt_area < 0.1`. |

Recall ve Precision'ın ikisi de 0.5'in altındaysa, `missed_foreground` ile `spurious_prediction` arasında düşük olan karar verir.

Eşikler (0.5, 0.5, 0.1) `src/analysis.py` dosyasının başında sabit olarak durur; kalibre edilmiş değerler değil, başlangıç noktalarıdır. Kendi verine göre ayarla.

Uç durumlar: iki maske de boşsa Dice, IoU, Precision ve Recall 1.0 döner. Yalnızca tahmin boşsa Precision 1.0 olur (yanlış bir şey tahmin edilmedi); yalnızca referans boşsa Recall 1.0 olur (kaçırılacak bir şey yoktu).

## Görsel Hata Katmanı (Overlay)

`render_error_overlay(ground_truth, prediction, background=None)` bir RGB `PIL.Image` döndürür:

| Renk | Anlamı |
| --- | --- |
| Yeşil | TP: tahmin edilmiş ve referansta var |
| Kırmızı | FP: tahmin edilmiş ama referansta yok |
| Mavi | FN: referansta var ama tahmin edilmemiş |
| Siyah | Arka plan (TN). `background` verilirse onun yerine o görünür. |

## Proje Yapısı

```
.
├── cli.py              komut satırı girişi (dosya modu ve demo modu)
├── requirements.txt    numpy, Pillow
├── pytest.ini          pytest ayarı (proje kökünü import yoluna ekler)
├── src/
│   ├── analysis.py     doğrulama, karışıklık sayıları, metrikler, teşhis
│   └── overlay.py      hata katmanı çizimi
└── tests/
    ├── test_analysis.py
    └── test_overlay.py overlay ve CLI dosya modu testleri
```

## Kurulum ve Çalıştırma

```
pip install -r requirements.txt
pytest
```

Diskteki iki maske görüntüsünü karşılaştırıp hata katmanını yazmak için:

```
python cli.py --gt ground_truth.png --pred prediction.png --out overlay.png
```

Dört sentetik hata senaryosu üreten, maskeleri ve hata katmanlarını verilen dizine kaydeden demo için:

```
python cli.py --demo --out-dir output
```

Komutları proje kök dizininden çalıştır; aksi halde `src` import edilemez.

## Örnek Demo Çıktısı

`python cli.py --demo --out-dir output` komutunun çıktısı:

```
1_missed_lesion        dice=0.000 iou=0.000 precision=1.000 recall=0.000 tp=0 fp=0 fn=49 tn=16335 diagnosis=missed_foreground
2_spurious_blob        dice=0.000 iou=0.000 precision=0.000 recall=1.000 tp=0 fp=253 fn=0 tn=16131 diagnosis=spurious_prediction
3_boundary_overreach   dice=0.821 iou=0.696 precision=0.696 recall=1.000 tp=2821 fp=1232 fn=0 tn=12331 diagnosis=boundary_overreach
4_balanced             dice=0.978 iou=0.958 precision=0.978 recall=0.978 tp=2760 fp=61 fn=61 tn=13502 diagnosis=balanced
```

Demo her senaryo için `<ad>_gt.png`, `<ad>_pred.png` ve `<ad>_overlay.png` dosyalarını yazar.

## Mevcut Sınırlar

- Yalnızca `0/1` veya `0/255` değerli ikili 2B maskeler kabul edilir. Başka her şey (ara gri tonlar, 3 kanallı diziler, farklı şekiller) `ValueError` fırlatır.
- Çok sınıflı maskeler ve olasılık haritaları senin yerine eşiklenmez. Önce ikili maskeye çevirmen gerekir.
- Bağlı bileşen (connected-component) analizi yoktur. Araç lezyonları saymaz, kaç ayrı nesnenin kaçırıldığını raporlamaz; on lezyondan birini bulan bir tahmin yalnızca piksel toplamlarına göre değerlendirilir.
- Teşhis, global piksel sayılarına dayanarak görüntü başına tek bir etiket döndürür. Hem kaçırılmış bir lezyon hem de hayalet bir leke içeren görüntüde önce hangi kural tetiklenirse o etiket çıkar.

Copyright (c) 2026 Melisa Kaya. All rights reserved.
