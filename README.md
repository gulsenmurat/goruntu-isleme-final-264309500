# Görüntü İşleme Final Projesi

**Murat Gülşen** — 264309500  
**Dönem:** 2026–2027 Güz  
**Seed:** 11526 (öğrenci numarasının son beş hanesi olan 09500 + 2026)

## Çalışmanın kapsamı

Bu proje, ara sınavda geliştirdiğim hücre sayımı çalışmasının devamıdır. Fluo-N2DH-GOWT1 veri setindeki 01 ve 02 numaralı görüntü sekansları üzerinde iki segmentasyon yöntemini karşılaştırıyorum. A yöntemi ara sınavda seçilen **E15_open3** işlem zinciridir. B yöntemi ise ders kapsamında verilen başlangıç koduyla, önceden eğitilmiş ağırlık kullanmadan eğitilen **U-Net** modelidir.

İki yöntemin maskelerinden her çekirdek için sekiz yoğunluk, sekiz şekil ve sekiz doku özniteliği çıkarılıyor. Bu ölçülerle önce tek bir çekirdeğin, ardından görüntüdeki çekirdeklerin tamamından hareketle bir karenin hangi sekansa ait olduğu tahmin ediliyor. A ve B için D01–D16 deneyleri ayrı uygulandığından toplam 32 ana sınıflandırma deneyi bulunuyor.

Sekans 01 ve 02 birer kayıt etiketidir; sonuçlar hücre tipi veya hastalık tanısı olarak değerlendirilmemelidir.

## Veri seti ve zaman blokları

Veri: [Cell Tracking Challenge — Fluo-N2DH-GOWT1](https://celltrackingchallenge.net/2d-datasets/)  
[Resmî eğitim arşivi](https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip)

| Grup | Her sekanstaki kareler | İki sekans toplamı |
|---|---|---:|
| Test | 000–016 | 34 |
| Tampon (kullanılmıyor) | 017–021 | 10 |
| Doğrulama | 022–037 | 32 |
| Tampon (kullanılmıyor) | 038–042 | 10 |
| Geliştirme | 043–091 | 98 |

Aynı `outputs/split.csv` iki yöntem için de kullanılmıştır. U-Net eğitimi ve doğrulamasında **ST/SEG** maskeleri esas alınmıştır. **GT/TRA** sayım ve iz kimlikleri için ayrılmıştır; sınırlı kapsamlı **GT/SEG** anotasyonları tüm kareyi temsil ediyormuş gibi değerlendirilmez. Görüntü bölünmesinin ayrıntıları `outputs/annotation_coverage.csv` ve `outputs/midterm_overlap.csv` dosyalarındadır.

## Uygulanan yöntemler

**A — Klasik segmentasyon:** Kontrast germe, 3×3 Gaussian filtre, Otsu eşikleme ve 3×3 opening. Alan eşiği ve diğer parametreler `docs/vize_final_pipeline.json` ile `outputs/config.json` içinde kayıtlıdır.

**B — U-Net:** Tek kanallı 2B model, 256×256 piksellik yamalar, Adam (öğrenme oranı 0,001), batch size 8, BCEWithLogits + Dice kaybı. Nihai çalışmada `PILOT=False` kullanıldı. Eğitim **Tesla T4** üzerinde 16 epoch sürdü; en iyi doğrulama ST Dice değeri **0,9636** ile 11. epoch'ta elde edildi. Eğitim süresi kayıtta **351,56 saniye**. Ayrıntılar `outputs/training.csv`, `outputs/unet_training_config.json` ve `figures/curves.png` dosyalarındadır.

Öznitelik hesabında yalnızca çekirdek maskesi içindeki pikseller dikkate alındı. Doku için çekirdek içinde kalan komşu çiftleriyle GLCM oluşturuldu. 16/32 gri düzeyi ve 1/2 piksel uzaklık karşılaştırması `outputs/glcm_pilot.csv` dosyasında bulunur. Ana deneylerde ortak 32 gri düzeyi ve 1 piksel uzaklık kullanıldı. Özellik seçiminde Fisher puanı ve Spearman korelasyonu dikkate alındı. D15 çekirdek içi normalize edilmiş doku ve şekil özellikleriyle; D16, D15 kararlarının kare içindeki çoğunluk oyuyla hesaplandı.

## Doğrulama sonuçlarından birkaç örnek

| Deney | Klasik yöntem A | U-Net B |
|---|---:|---:|
| D07 (24 öznitelik, çekirdek) | 0,7894 | 0,6643 |
| D15 (şekil + normalize doku, çekirdek) | 0,7629 | 0,6264 |
| D16 (D15 oyuyla kare) | 1,0000 | 1,0000 |

Tablodaki değerler **doğrulama dengeli doğruluğudur**. Çekirdek düzeyinde A yönteminde 914, B yönteminde 806 nesne değerlendirilmiştir. İki yöntemin saptadığı nesneler birebir aynı değildir. Daha ayrıntılı sonuçlar `outputs/validation_metrics.csv` ve [doğrulama notlarında](dogrulama_bulgulari.md) verilmiştir. Bu sayılar bağımsız test başarısı değildir.

## Dosyalar

- `UNet_Starter.ipynb`: Dersin sağladığı eğitim kodunun proje içinde kullanılan sürümü.
- `UNet_Final_264309500.ipynb`: Nihai U-Net eğitimini ve maske üretimini yapan Colab defteri.
- `main.ipynb`: A ve B maskelerini kullanarak öznitelikleri, 32 deneyin tahminlerini ve ilk aşama kayıtlarını üretir.
- `Test_Degerlendirme_264309500.ipynb`: Test tahminleri GitHub'da sabitlendikten sonra kullanılacak değerlendirme defteri.
- `src/`: Segmentasyon, öznitelik çıkarma, deneyler, kontrol analizleri, görseller ve rapor oluşturma kodları.
- `docs/`: Ara sınavdan aktarılan klasik yöntem ayarları ve kare seçim kaydı.
- `outputs/`: Sabit veri bölünmesi, eğitim bilgileri, öznitelikler, seçim tabloları ve sınıflandırma tahminleri.
- `figures/curves.png`: U-Net eğitim/doğrulama eğrileri.
- `requirements.txt`: Kullanılan Python kütüphaneleri.

## Çalıştırma ve yeniden üretim

Kodlar Google Colab veya uygun bir Python/Jupyter ortamında çalıştırılabilir. Yerel Jupyter kurulumu zorunlu değildir. Gerekli paketler `requirements.txt` içinde yer alır. Eğitim arşivinin yukarıdaki resmî bağlantıdan indirilmesi gerekir. Orijinal TIFF görüntüleri, referans maskeleri ve U-Net model ağırlıkları GitHub deposuna konulmaz.

İşlem sırası: U-Net eğitimi ve maskelerin kaydedilmesi → `main.ipynb` ile A/B özelliklerinin ve test tahminlerinin üretilmesi → tahminlerin ilk Git commit'inde saklanması → `Test_Degerlendirme_264309500.ipynb` ile bağımsız testin ölçülmesi → test metriklerinin sonraki commit'te kaydedilmesi. Bağımsız test değerlendirmesi 27ab67f kodlu kilitli tahmin commit’i oluşturulduktan sonra yapılmıştır. Test ölçütleri sonraki commit ile paylaşılmıştır.

`outputs/lock_manifest.json` dosyası ilk aşamada sabitlenen dosyaların SHA256 özetlerini içerir. Test sonuçları görüldükten sonra yöntem veya parametre değiştirilmemelidir.

Veri ve modele ait hassas boyutlu dosyalar ayrı tutulmuştur: `best_model.pth` ve orijinal maskeler dersin özel teslim ortamında paylaşılır. GitHub'a aktarılan notebook'larda ham görüntü çıktıları bulunmaz.

## Bağımsız testten elde edilen sonuçlar

| Ölçüt | Klasik A | U-Net B |
|---|---:|---:|
| Test Dice (ST maskeleri, 34 kare) | 0,7652 | 0,9585 |
| Hücre sayımı MAE (TRA, hücre/kare) | 9,53 | 2,12 |
| D07 dengeli doğruluk (çekirdek) | 0,7835 | 0,6258 |
| D15 dengeli doğruluk (çekirdek) | 0,7890 | 0,6287 |
| D16 dengeli doğruluk (kare) | 1,0000 | 1,0000 |

U-Net, ST referans maskelerine göre segmentasyonda ve TRA referansıyla sayımda daha düşük hata verdi. Çekirdek düzeyinde sekans sınıflandırması ise klasik maskelerden çıkarılan özniteliklerde daha başarılıdır. Kare düzeyindeki sonuçlar iki sekansla ve zamansal olarak ilişkili görüntülerle sınırlıdır. Ham veriler, uzman maskeleri ve `best_model.pth` GitHub'a eklenmez.

Test çıktıları: `outputs/metrics.csv`, `outputs/segmentation.csv`, `outputs/segmentation_summary.csv`, `outputs/controls_preprocessing_metrics.csv`, `outputs/controls_gt_matches.csv`, `outputs/controls_boundary_error.csv`, `outputs/trace_overlap.csv`.
