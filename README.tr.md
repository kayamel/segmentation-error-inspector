# segmentation-error-inspector

[English Documentation](README.md)

Tek bir ortalama Dice veya IoU skoru, bir segmentasyon modelinin nerede hata yaptÄ±ÄŸÄ±nÄ± gÃ¶stermez. KÃ¼Ã§Ã¼k lezyonlarÄ±n hepsini kaÃ§Ä±ran bir model, nesne sÄ±nÄ±rlarÄ±nÄ± olduÄŸundan geniÅŸ Ã§izen bir model ve boÅŸ arka planda hayalet lekeler Ã¼reten bir model aynÄ± skoru alabilir. Nesnelerin kÃ¼Ã§Ã¼k, arka planÄ±n bÃ¼yÃ¼k olduÄŸu tÄ±bbi ve uydu gÃ¶rÃ¼ntÃ¼lerinde bu durum sÄ±k gÃ¶rÃ¼lÃ¼r.

Bu araÃ§, ikili bir tahmin maskesini referans (ground truth) maskesiyle karÅŸÄ±laÅŸtÄ±rÄ±r. Her pikseli TP, FP, FN ve TN bÃ¶lgelerine ayÄ±rÄ±r, Dice, IoU, Precision ve Recall deÄŸerlerini hesaplar, baskÄ±n hata tipini belirten beÅŸ teÅŸhis etiketinden birini atar ve hatalarÄ±n yerini gÃ¶rebilmen iÃ§in renkli bir hata katmanÄ± (overlay) Ã¼retir.

YalnÄ±zca standart kÃ¼tÃ¼phane, `numpy` ve `Pillow` kullanÄ±r.

![Segmentasyon Hata SenaryolarÄ±](docs/error_scenarios.png)

## Hata TeÅŸhis Kategorileri

`gt_area = TP + FN` ve `pred_area = TP + FP` olsun. Kurallar bu sÄ±rayla kontrol edilir:

| Etiket | Tetiklenme koÅŸulu |
| --- | --- |
| `missed_foreground` | Referansta pozitif piksel var ve tahmin tamamen boÅŸ, ya da Recall 0.5'in altÄ±nda. |
| `spurious_prediction` | Referans tamamen boÅŸ ve tahminde pozitif piksel var, ya da Precision 0.5'in altÄ±nda. |
| `boundary_overreach` | Recall ve Precision kabul edilebilir, `max(FP, FN) / gt_area >= 0.1` ve `FP > FN`. Model nesneyi olduÄŸundan geniÅŸ Ã§iziyor. |
| `boundary_underreach` | YukarÄ±dakiyle aynÄ±, ancak `FN >= FP`. Model nesneyi olduÄŸundan dar Ã§iziyor. |
| `balanced` | Ä°ki maske de boÅŸ, ya da `max(FP, FN) / gt_area < 0.1`. |

Recall ve Precision'Ä±n ikisi de 0.5'in altÄ±ndaysa, `missed_foreground` ile `spurious_prediction` arasÄ±nda dÃ¼ÅŸÃ¼k olan karar verir.

EÅŸikler (0.5, 0.5, 0.1) `src/analysis.py` dosyasÄ±nÄ±n baÅŸÄ±nda sabit olarak durur; kalibre edilmiÅŸ deÄŸerler deÄŸil, baÅŸlangÄ±Ã§ noktalarÄ±dÄ±r. Kendi verine gÃ¶re ayarla.

UÃ§ durumlar: iki maske de boÅŸsa Dice, IoU, Precision ve Recall 1.0 dÃ¶ner. YalnÄ±zca tahmin boÅŸsa Precision 1.0 olur (yanlÄ±ÅŸ bir ÅŸey tahmin edilmedi); yalnÄ±zca referans boÅŸsa Recall 1.0 olur (kaÃ§Ä±rÄ±lacak bir ÅŸey yoktu).

## GÃ¶rsel Hata KatmanÄ± (Overlay)

`render_error_overlay(ground_truth, prediction, background=None)` bir RGB `PIL.Image` dÃ¶ndÃ¼rÃ¼r:

| Renk | AnlamÄ± |
| --- | --- |
| YeÅŸil | TP: tahmin edilmiÅŸ ve referansta var |
| KÄ±rmÄ±zÄ± | FP: tahmin edilmiÅŸ ama referansta yok |
| Mavi | FN: referansta var ama tahmin edilmemiÅŸ |
| Siyah | Arka plan (TN). `background` verilirse onun yerine o gÃ¶rÃ¼nÃ¼r. |

## Proje YapÄ±sÄ±

```
.
â”œâ”€â”€ cli.py              komut satÄ±rÄ± giriÅŸi (dosya modu ve demo modu)
â”œâ”€â”€ requirements.txt    numpy, Pillow
â”œâ”€â”€ pytest.ini          pytest ayarÄ± (proje kÃ¶kÃ¼nÃ¼ import yoluna ekler)
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ analysis.py     doÄŸrulama, karÄ±ÅŸÄ±klÄ±k sayÄ±larÄ±, metrikler, teÅŸhis
â”‚   â””â”€â”€ overlay.py      hata katmanÄ± Ã§izimi
â””â”€â”€ tests/
    â”œâ”€â”€ test_analysis.py
    â””â”€â”€ test_overlay.py overlay ve CLI dosya modu testleri
```

## Kurulum ve Ã‡alÄ±ÅŸtÄ±rma

```
pip install -r requirements.txt
pytest
```

Diskteki iki maske gÃ¶rÃ¼ntÃ¼sÃ¼nÃ¼ karÅŸÄ±laÅŸtÄ±rÄ±p hata katmanÄ±nÄ± yazmak iÃ§in:

```
python cli.py --gt ground_truth.png --pred prediction.png --out overlay.png
```

DÃ¶rt sentetik hata senaryosu Ã¼reten, maskeleri ve hata katmanlarÄ±nÄ± verilen dizine kaydeden demo iÃ§in:

```
python cli.py --demo --out-dir output
```

KomutlarÄ± proje kÃ¶k dizininden Ã§alÄ±ÅŸtÄ±r; aksi halde `src` import edilemez.

## Ã–rnek Demo Ã‡Ä±ktÄ±sÄ±

`python cli.py --demo --out-dir output` komutunun Ã§Ä±ktÄ±sÄ±:

```
1_missed_lesion        dice=0.000 iou=0.000 precision=1.000 recall=0.000 tp=0 fp=0 fn=49 tn=16335 diagnosis=missed_foreground
2_spurious_blob        dice=0.000 iou=0.000 precision=0.000 recall=1.000 tp=0 fp=253 fn=0 tn=16131 diagnosis=spurious_prediction
3_boundary_overreach   dice=0.821 iou=0.696 precision=0.696 recall=1.000 tp=2821 fp=1232 fn=0 tn=12331 diagnosis=boundary_overreach
4_balanced             dice=0.978 iou=0.958 precision=0.978 recall=0.978 tp=2760 fp=61 fn=61 tn=13502 diagnosis=balanced
```

Demo her senaryo iÃ§in `<ad>_gt.png`, `<ad>_pred.png` ve `<ad>_overlay.png` dosyalarÄ±nÄ± yazar.

## Mevcut SÄ±nÄ±rlar

- YalnÄ±zca `0/1` veya `0/255` deÄŸerli ikili 2B maskeler kabul edilir. BaÅŸka her ÅŸey (ara gri tonlar, 3 kanallÄ± diziler, farklÄ± ÅŸekiller) `ValueError` fÄ±rlatÄ±r.
- Ã‡ok sÄ±nÄ±flÄ± maskeler ve olasÄ±lÄ±k haritalarÄ± senin yerine eÅŸiklenmez. Ã–nce ikili maskeye Ã§evirmen gerekir.
- BaÄŸlÄ± bileÅŸen (connected-component) analizi yoktur. AraÃ§ lezyonlarÄ± saymaz, kaÃ§ ayrÄ± nesnenin kaÃ§Ä±rÄ±ldÄ±ÄŸÄ±nÄ± raporlamaz; on lezyondan birini bulan bir tahmin yalnÄ±zca piksel toplamlarÄ±na gÃ¶re deÄŸerlendirilir.
- TeÅŸhis, global piksel sayÄ±larÄ±na dayanarak gÃ¶rÃ¼ntÃ¼ baÅŸÄ±na tek bir etiket dÃ¶ndÃ¼rÃ¼r. Hem kaÃ§Ä±rÄ±lmÄ±ÅŸ bir lezyon hem de hayalet bir leke iÃ§eren gÃ¶rÃ¼ntÃ¼de Ã¶nce hangi kural tetiklenirse o etiket Ã§Ä±kar.

Licensed under the [MIT License](LICENSE).
