# Bağımsız test bulguları

İlk tahmin kaydı: `27ab67f` (17 Aralık 2026). Bu aşamada test ölçütleri, daha önce sabitlenen tahminlerden üretildi.

ST referansına göre U-Net’in test Dice ortalaması 0,9585, klasik yöntemin 0,7652’dir. TRA kimlikleri üzerinden hesaplanan hücre sayımı MAE değerleri sırasıyla 2,12 ve 9,53 hücre/karedir. Klasik yöntem 01 sekansında eksik, 02 sekansında fazla saymaya daha eğilimlidir.

D15 çekirdek sınıflandırmasında klasik yöntem 0,7890, U-Net 0,6287 dengeli doğruluğa ulaştı. Buna karşılık D16 kare oylamasında iki yöntem de 34 test karesini doğru sınıflandırdı. Farklı sayıda çekirdek saptayan iki yöntemin çekirdek düzeyi sonuçları aynı örneklerin birebir karşılaştırması değildir.

D07 ön işleme deneyinde ham görüntüden çıkarılan öznitelikler, min–maks ve CLAHE sürümlerinden daha iyi ayırıcı performans sağladı. Bunun sekanslara özgü görüntüleme koşullarından kaynaklanma olasılığı vardır.

TRA iz kimliği kontrolünde geliştirme ile test grupları arasında 01 sekansında 22, 02 sekansında 21 ortak iz saptandı. Test zamanı farklı olsa da aynı çekirdeğin görülmesi mümkündür. Bu nedenle sonuçlar iki sekansın dışındaki yeni kayıtlara genelleme iddiası taşımaz.

GT/SEG kapsamı tüm karelerde yeterli olmadığından yalnızca ST ile tam kare piksel karşılaştırması yapıldı; GT nesne eşleştirmelerinde kısmi kapsama sınırı korundu. Görsel tahmin denemesi öğrencinin kişisel değerlendirmesiyle tamamlanmalıdır.
