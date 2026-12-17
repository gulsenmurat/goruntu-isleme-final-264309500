# Doğrulama bulguları

**Öğrenci numarası:** 264309500  
**Seed:** 11526

## U-Net eğitim kaydı

U-Net, `PILOT=False` ayarıyla Tesla T4 üzerinde eğitildi. Erken durdurma 16. epoch sonunda gerçekleşti. En iyi doğrulama ST Dice değeri **0,963623** ile **11. epoch** sonunda kaydedildi; toplam eğitim süresi **351,56 saniye** oldu. Eğitim süreci `outputs/training.csv` içinde, modelin ayarları ise `outputs/unet_training_config.json` içinde bulunmaktadır.

## İki yöntemin doğrulama karşılaştırması

| Yöntem | Deney | Karar birimi | Örnek sayısı | Dengeli doğruluk | F1 |
|---|---|---|---:|---:|---:|
| A | D07 | Çekirdek | 914 | 0,7894 | 0,8553 |
| A | D12 | Kare | 32 | 1,0000 | 1,0000 |
| A | D15 | Çekirdek | 914 | 0,7629 | 0,7684 |
| A | D16 | Kare | 32 | 1,0000 | 1,0000 |
| B | D07 | Çekirdek | 806 | 0,6643 | 0,6904 |
| B | D12 | Kare | 32 | 1,0000 | 1,0000 |
| B | D15 | Çekirdek | 806 | 0,6264 | 0,6216 |
| B | D16 | Kare | 32 | 1,0000 | 1,0000 |

Doğrulama karelerinde çekirdek düzeyinde A yöntemi daha yüksek dengeli doğruluk vermiştir. Bununla birlikte A ve B'nin saptadığı çekirdek sayıları farklı olduğu için sonuçları aynı nesneler üzerinde yapılmış birebir bir karşılaştırma gibi ele almamak gerekir. D16'da iki yöntemin de 32 doğrulama karesini doğru sınıflandırması dikkat çekicidir; ancak yalnızca iki sekans kullanıldığı için bu durum yeni kayıtlarda aynı başarıyı garanti etmez.

Doku ölçüleri için 16/32 gri düzeyi ve 1/2 piksel uzaklık kombinasyonları karşılaştırıldı; sonuçlar `outputs/glcm_pilot.csv` dosyasındadır. D07'nin ham yoğunluk, min–maks ve CLAHE sürümlerine ait tahminler de `outputs/controls_preprocessing_predictions_locked.csv` içinde saklanmıştır.

Bu notlar yalnızca **geliştirme ve doğrulama aşamasını** kapsar. Test görüntülerine ilişkin tahminler ayrı olarak sabitlenmiş, bağımsız test metrikleri henüz bu kayıtlara eklenmemiştir.
