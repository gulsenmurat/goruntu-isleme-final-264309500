"""Deneylerin kaydedilmiş CSV sonuçlarından teknik rapor oluşturur."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_SECTION_START
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

NAME='Murat Gülşen';STUDENT='264309500';REPO='[FİNAL PROJESİNİN GITHUB BAĞLANTISI TESLİM ÖNCESİ EKLENECEK]'


def text(doc,t,bold=False):
    p=doc.add_paragraph();r=p.add_run(t);r.bold=bold;return p


def heading(doc,t,level=1):doc.add_heading(t,level)


def table(doc,headers,rows):
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.style='Table Grid'
    for i,h in enumerate(headers):
        c=t.rows[0].cells[i];c.text=str(h)
        for run in c.paragraphs[0].runs:run.bold=True
    for rr in rows:
        cels=t.add_row().cells
        for i,v in enumerate(rr):cels[i].text='' if v is None else str(v)
    for rno,rr in enumerate(t.rows):
        trPr=rr._tr.get_or_add_trPr()
        cant=OxmlElement('w:cantSplit');trPr.append(cant)
        if rno==0:
            header=OxmlElement('w:tblHeader');header.set(qn('w:val'),'true');trPr.append(header)
    doc.add_paragraph()
    return t


def fmt(x,dec=3):
    try:
        if not np.isfinite(float(x)):return 'NA'
        return f'{float(x):.{dec}f}'.replace('.',',')
    except (TypeError,ValueError):return '—'


def image_or_note(doc,path,caption,width=15):
    p=doc.add_paragraph();p.style='Normal'
    if path.exists():
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path),width=Cm(width))
    else:
        p.add_run('[Bu şekil, gerçek U-Net eğitimi ve deneyler çalıştırıldığında oluşacaktır.]').italic=True
    text(doc,caption)


def records(path):
    try:return pd.read_csv(path)
    except (OSError,pd.errors.EmptyDataError):return None


def build(project,dest):
    project=Path(project);dest=Path(dest)
    out=project/'outputs';fig=project/'figures'/'numeric';private=project/'figures'/'private'
    split=records(out/'split.csv');training=records(project/'final'/'11526'/'training.csv')
    vm=records(out/'validation_metrics.csv');tm=records(out/'metrics.csv')
    seg=records(out/'segmentation_summary.csv');select=records(out/'selection.csv')
    controls=records(out/'controls_preprocessing_metrics.csv')
    d=Document();sec=d.sections[0];sec.page_height=Cm(29.7);sec.page_width=Cm(21)
    sec.top_margin=sec.bottom_margin=Cm(2.25);sec.left_margin=sec.right_margin=Cm(2.6)
    st=d.styles['Normal'];st.font.name='Times New Roman';st.font.size=Pt(11)
    st.paragraph_format.space_after=Pt(5);st.paragraph_format.line_spacing=1.2
    for s,size in [('Title',16),('Heading 1',12.5),('Heading 2',11.5)]:
        d.styles[s].font.name='Times New Roman';d.styles[s].font.size=Pt(size)
        d.styles[s].font.color.rgb=RGBColor(0,0,0);d.styles[s].font.bold=True
    foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER
    foot.add_run('Görüntü İşleme Final Projesi  •  '+STUDENT+'  •  ')
    fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');foot._p.append(fld)
    # Kapak
    p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.space_before=Pt(65)
    r=p.add_run('ÜSKÜDAR ÜNİVERSİTESİ');r.bold=True;r.font.size=Pt(14)
    p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.add_run('GÖRÜNTÜ İŞLEME DERSİ\nFİNAL PROJESİ').bold=True
    p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.space_before=Pt(45)
    r=p.add_run('Klasik Görüntü İşleme ve U-Net ile Hücre Çekirdeği Segmentasyonu,\nÖznitelik Analizi ve Sekans Sınıflandırması');r.bold=True;r.font.size=Pt(13)
    p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.space_before=Pt(55)
    p.add_run(f'Öğrenci: {NAME}\nÖğrenci Numarası: {STUDENT}\nDönem: 2026–2027 Güz')
    p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.space_before=Pt(35)
    p.add_run('Kod ve deney dosyaları: '+REPO)
    p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.space_before=Pt(40)
    p.add_run('Çalışma durumu: '+'GERÇEK EĞİTİM / TEST SONUÇLARI EKLENMEDİ' if tm is None else 'Çalışma durumu: deney sonuçları işlenmiş sürüm').italic=True
    d.add_page_break()
    heading(d,'Özet')
    text(d,'Bu çalışmada Fluo-N2DH-GOWT1 veri setindeki 01 ve 02 numaralı zaman serilerinden elde edilen hücre çekirdeklerinin görüntü işleme ve sınıflandırma açısından nasıl ayrıştığı araştırılmaktadır. İlk yöntem, ara sınavda doğrulama sonucuna göre seçilen klasik segmentasyon zinciridir. İkinci yöntem, öğretim elemanının sağladığı başlangıç defterinden hareketle sıfırdan eğitilen U-Net modelidir. Her iki yöntem aynı zaman bloklarında çalışır ve elde edilen maskelerden aynı tanımlara sahip yoğunluk, şekil ve doku öznitelikleri çıkarılır.')
    text(d,'İnceleme iki farklı karar düzeyine ayrılmıştır: tek bir çekirdeğin 01 veya 02 sekansından hangisine ait olduğu ve aynı karedeki çekirdeklerden hareketle görüntünün sekansının ne olduğu. Önce görüntü bölünmesinin ve anotasyon kapsamının doğruluğu kontrol edilir; sonra segmentasyon, öznitelik seçimi ve 32 sınıflandırma deneyi değerlendirilir. Böylece daha iyi bir maskenin her zaman daha iyi sekans tahmini sağlayıp sağlamadığı da sorgulanabilir.')
    text(d,'Bu sürümde bağımsız test sonuçları henüz bulunmadığından test tabloları boş bırakılmıştır. U-Net eğitim bilgileri kaydedilmiş olsa da test başarısı doğrulama sonuçlarından çıkarılamaz.' if tm is None else 'Bu sürümdeki sayısal alanlar deney CSV dosyalarından alınmıştır. Modelin farklı sekanslara genelleştiği iddia edilmemektedir.')
    heading(d,'1. Giriş ve araştırma sorusu')
    text(d,'Mikroskobik görüntülerde çekirdekleri birbirinden ayırmak çoğu zaman eşikleme ve basit bağlı bileşen analiziyle tamamen çözülememektedir. Parlaklığı değişen bölgeler, yakın duran çekirdekler ve düzensiz sınırlar hem nesne sayısını hem de nesnelerden çıkarılan özellikleri etkiler. Ara sınavda yalnızca hücre sayımı üzerinde durulmuştu. Bu final çalışmasında önceki yöntemin çıktıları korunarak farklı bir soruya geçilmektedir: bir çekirdeğin veya bir karenin hangi görüntü sekansından geldiği hesaplanabilir mi?')
    text(d,'Özellikle sekans etiketinin biyolojik bir tanı olarak yorumlanmaması gerekir. Buradaki 01 ve 02, iki kayıt dizisinin adıdır. Dolayısıyla sınıflandırma sonuçları bir hastalığın teşhisini, hücre tipini ya da mikroskop cihazı tespitini ifade etmez. Araştırma sorusu, görüntüden ölçülen niteliklerin iki kayıt arasındaki farkı ne kadar yansıtabildiğiyle sınırlıdır.')
    heading(d,'2. Veri seti ve örneklerin ayrılması')
    text(d,'Cell Tracking Challenge kapsamındaki Fluo-N2DH-GOWT1 eğitim arşivi kullanılmıştır. Her iki sekans 92 kareden oluşur; kareler 1024 × 1024 piksel büyüklüğünde tek kanallı görüntülerdir. Ham görüntüler 01 ve 02 klasörlerinde, bilgisayar destekli ST segmentasyonları ilgili ST/SEG klasörlerinde, sınırlı kapsamlı uzman GT/SEG anotasyonları ilgili GT/SEG klasörlerinde bulunur. GT/TRA ise çekirdek sayımı ve iz kontrolü için kullanılır.')
    table(d,['Grup','Kare aralığı (iki sekans)','Toplam kare','Kullanım'],[
        ['Test','000–016',34,'En son değerlendirme'],['Tampon','017–021',10,'Kullanılmaz'],
        ['Doğrulama','022–037',32,'Model ve karar seçimi'],['Tampon','038–042',10,'Kullanılmaz'],
        ['Geliştirme','043–091',98,'Eğitim ve özellik seçimi']])
    if split is not None:
        g=split.groupby(['group','sequence']).agg(n=('frame','size'),gt=('gt_exists','sum'),st=('st_exists','sum')).reset_index()
        table(d,['Grup','Sekans','Kare','GT/SEG','ST/SEG'],[[r.group,str(r.sequence).zfill(2),r.n,r.gt,r.st] for r in g.itertuples()])
    text(d,'Bu bölünme final yönergesindeki sabit zaman bloklarına göre hazırlanmıştır. Ara sınavdaki 30 karelik rastgele seçim final veri bölünmesi olarak kullanılmaz. Her sekansın tampon kareleri model eğitimine veya değerlendirmeye alınmaz. Çekirdekler, kareler ayrıldıktan sonra çıkarıldığı için tek karedeki nesneler farklı gruplara dağılmaz. Seed hesabı 09500 + 2026 = 11526 biçimindedir.')
    text(d,'Uzman GT/SEG maskeleri tüm karelerde bulunmadığından eksik anotasyonları boş arka plan saymıyorum. ST ile hesaplanan tam kare segmentasyon ölçümleri ayrıca belirtilir; GT’nin tam görüntüyü kapsadığı doğrulanmadıkça tam kare GT Dice verilmez. TRA maskelerindeki iz kimlikleri de yeni hücre sınıfı olarak değil, tekrar eden nesnelerin varlığını incelemek için kullanılır.')
    image_or_note(d,fig/'pipeline_overview.png','Şekil 1. İki yöntemin ortak verilerle karşılaştırılma düzeni.')
    heading(d,'3. Klasik yöntem ve U-Net')
    heading(d,'3.1. Ara sınavdan devralınan yöntem A',2)
    text(d,'Ara sınavda doğrulama performansı dikkate alınarak E15_open3 işlem zinciri seçilmiştir. Bu işlem sırasında görüntüdeki yoğunluklar gerilir; ardından 3 × 3 Gaussian filtre, Otsu eşikleme ve 3 × 3 opening uygulanır. Minimum bileşen alanı 40 pikseldir. Önceki çalışmadaki parametreleri sabit tutmak, yeni yöntemi karşılaştırırken ilave bir test ayarı yapılmasını engeller. Çekirdek sınırları üzerinde son işlemin olası etkisi ayrıca incelenir.')
    text(d,'Ara sınavda seçilen yöntemin test sonuçlarının başlangıç yönteminden kötü olması, burada özellikle korunması gereken bir bulgudur: doğrulamada iyi olan bir düzen, farklı görüntülerde beklenen başarıyı göstermeyebilir. Finalde bu yöntemi sonuçlara göre değiştirmek yerine aynı ayarlarla kullanmak, karşılaştırmanın izlenebilirliğini sağlar.')
    heading(d,'3.2. Öğretim elemanının sağladığı U-Net (yöntem B)',2)
    text(d,'U-Net tek kanallı 2B giriş alır. Kodlayıcıda 16, 32, 64, 128 filtre ve darboğazda 256 filtre bulunur. 256 × 256 piksellik örtüşmesiz yamalar ile çalışılır. Her yama hem görüntüden hem de ST maskesinden aynı konumda kesilir. İki sekansın geliştirme kareleri ortak bir modelde kullanılır. Maskede sıfırın üzerindeki etiketler ön plan olarak kabul edilir.')
    text(d,'Ağırlıklar rastgele başlatılır. Adam optimizasyonu, 0,001 öğrenme hızı, batch size 8 ve BCEWithLogits + Dice kaybı kullanılır. Eğitim en çok 30 epoch sürer. Doğrulama Dice değeri artmadığında 5 epoch sonunda erken durdurma yapılır. Model seçimi en yüksek ortalama kare Dice üzerinden yapılır ve ağırlıklar best_model.pth dosyasına kaydedilir. Nihai eğitimde PILOT=False kullanılması zorunludur. Önceden eğitilmiş bir model kullanılmaz.')
    text(d,'U-Net yalnızca iki sınıflı bir piksel maskesi verir; her çekirdeği ayrı kimliklendirmez. Bu nedenle tam kare yeniden kurulduktan sonra küçük nesneler temizlenir, 8 komşulukla bağlı bileşenler ayrılır ve her çekirdeğe kimlik atanır. Her iki yöntem için ortak nesne işleme kuralı uygulanır. Modelin eğitim süresi, görüntü başına tahmin süresinden ayrı değerlendirilmelidir.')
    image_or_note(d,fig/'training_curves.png','Şekil 2. U-Net eğitim ve doğrulama eğrileri (Colab eğitimi sonrası oluşturulur).')
    heading(d,'4. Segmentasyon değerlendirmesi')
    text(d,'Piksel düzeyinde Dice, IoU, kesinlik ve duyarlılık; kare düzeyinde ise TRA referansından türetilen sayıma göre MAE, RMSE, işaretli hata ve tam eşleşme oranı hesaplanacaktır. Her iki yöntem aynı kareler ve aynı referanslar üzerinde değerlendirilir. Süre bilgisi milisaniye/kare olarak kaydedilir. U-Net eğitim süresini bir görüntünün işlenme süresiymiş gibi göstermemek gerekir.')
    if seg is not None:
        s=seg[(seg.group=='test')]
        table(d,['Yöntem','Sekans','ST Dice','ST IoU','Sayım MAE','RMSE'],[[r.method,str(r.sequence).zfill(2),fmt(r.dice),fmt(r.iou),fmt(r.mae),fmt(r.rmse)] for r in s.itertuples()])
    else:
        table(d,['Yöntem','Sekans','ST Dice','ST IoU','Sayım MAE','RMSE'],[[m,seq,'—','—','—','—'] for m in ['A','B'] for seq in ['01','02']])
    image_or_note(d,private/'mask_comparison_01.png','Şekil 3. Sekans 01 için ham kare, ST referansı ve A/B maskeleri.')
    image_or_note(d,private/'mask_comparison_02.png','Şekil 4. Sekans 02 için karşılaştırmalı maske örneği.')
    heading(d,'5. Hücre çekirdeklerinin öznitelikleri')
    text(d,'Her tespit edilen çekirdek bir gözlem olarak alınır. Aynı çekirdeğin sonraki karede yeniden görülmesi yeni bir kare gözlemidir; bu nedenle tek tek çekirdek sayıları birbirinden tamamen bağımsız biyolojik örnekler gibi değerlendirilmez. Çekirdek maskesi dışındaki siyah alanlar yoğunluk histogramına katılmaz. Kimlik, sekans ve kare numarası gibi alanlar sınıflandırıcıya öznitelik olarak verilmez.')
    table(d,['Yoğunluk (8)','Şekil (8)','Doku (8)'],[
       ['Ortalama','Alan','Kontrast'],['Medyan','Çevre','Farklılık'],['Standart sapma','Dairesellik','Homojenlik'],
       ['Minimum','Dış merkezlik','Enerji'],['Maksimum','Doluluk','ASM'],['Çarpıklık','Büyük eksen','Korelasyon'],
       ['Basıklık','Küçük eksen','Ortak entropi'],['Entropi','Eksen oranı','En yüksek olasılık']])
    text(d,'Yoğunluk ölçüleri çekirdek içindeki ham piksellerle hesaplanır; dağılım entropisinde 256 histogram kutusu kullanılır. Alan piksel kare, uzunluklar piksel birimindedir. Dairesellik 4πA/P², eksen oranı büyük eksen/küçük eksen olarak belirlenir. Doku için yalnızca iki ucu da çekirdek içinde kalan piksel çiftlerinden simetrik, normalize edilmiş GLCM oluşturulur. Ana analizde 32 gri düzey, 1 piksel uzaklık ve 0°, 45°, 90°, 135° yönlerinin geçerli sonuç ortalaması kullanılır.')
    text(d,'D15 deneyinde çekirdek içindeki yoğunluklar o çekirdeğin minimum ve maksimumuna göre [0,1] aralığına dönüştürülür. Ardından yalnızca sekiz şekil ve sekiz yeni doku özelliği kullanılır. Sabit parlaklığa sahip çekirdeğin tanımsız doku değerleri geliştirme medyanıyla doldurulur; o çekirdeğe sekans etiketine göre ayrı bir düzeltme yapılmaz.')
    image_or_note(d,fig/'feature_boxplots.png','Şekil 5. Her iki yöntem için yoğunluk, alan ve kontrast dağılımları.')
    heading(d,'6. Öznitelik analizi ve seçimi')
    text(d,'İstatistikler önce geliştirme grubunda hesaplanır. Tamamen boş veya sabit sütunlar ayıklanır; kalan eksik değerler yalnızca geliştirmeden hesaplanan medyanlarla tamamlanır. Her öznitelik için Fisher puanı ve Cohen d hesaplanır. Sıralamada güçlü ama birbirinin tekrarına yakın bilgileri azaltmak amacıyla mutlak Spearman korelasyonu 0,90 veya daha yüksek olan ikinci sütun ertelenir. Sonra 10, 5, 3 ve 1 öznitelikli seçenekler oluşturulur.')
    text(d,'Sınıflandırma için geliştirmenin ortalaması ve popülasyon standart sapmasıyla z standardizasyonu yapılır. Yalnızca geliştirme etiketlerinden iki sınıf merkezi hesaplanır. Yeni çekirdeğin standartlaştırılmış vektörü merkezlerden hangisine Öklid uzaklığı bakımından daha yakınsa o sekansa atanır. Eşitliklerde 01 sınıfı seçilir. Kare tabanlı 72 öznitelik için seçme işlemi ayrıca tekrarlanır.')
    if select is not None:
        for method in ['A','B']:
            r=select[(select.method==method)&(select.unit=='cell')].sort_values('rank').head(10)
            table(d,[f'{method}: Sıra','Öznitelik','Fisher','Cohen d'],[[i+1,row.feature,fmt(row.fisher),fmt(row.cohen_d)] for i,row in enumerate(r.itertuples())])
    else:text(d,'Seçilen ilk 10 öznitelik, geliştirme ölçümleri tamamlandığında selection.csv dosyasından eklenecektir.')
    image_or_note(d,fig/'top10_rankings.png','Şekil 6. A ve B yöntemlerinde Fisher sıralamasındaki ilk 10 özellik.')
    heading(d,'7. Sınıflandırma deneyleri')
    text(d,'D01–D07 deneylerinde öznitelik grupları tek tek veya birlikte kullanılır. D08–D10, geliştirmede seçilen 10, 5 ve 3 özelliği kullanır. D11, en yüksek Fisher puanlı tek özellik üzerinde sınıf ortalamalarının ortasına kurulan eşik ile karar verir. D12, D08–D10 adaylarını doğrulama sonuçlarına göre seçip aynı karedeki çekirdek oylarını birleştirir. D13–D14 kare düzeyinde 72 ve seçilmiş 10 özet özelliğe dayanır. D15 çekirdek içi normalizasyonu, D16 ise D15 sonuçlarının kare oylamasını ölçer.')
    text(d,'D12 seçiminde doğrulama dengeli doğruluğu esas alınır. Eşitlik durumunda daha az öznitelik tercih edilir. D16’da oylarda eşitlik varsa çekirdeklerin iki sınıf merkezine ortalama uzaklığına bakılır; bunlar da eşitse sınıf 01 seçilir. Hiç çekirdek saptanmayan kareler “karar yok” olarak kalır ve değerlendirmede doğru kabul edilmez.')
    def find_metric(df,method,expt):
        if df is None:return '—'
        r=df[(df.method==method)&(df.experiment==expt)]
        return fmt(r.iloc[0].balanced_accuracy) if len(r) else '—'
    table(d,['Deney','A doğrulama','B doğrulama','A test','B test'],[[f'D{i:02}',find_metric(vm,'A',f'D{i:02}'),find_metric(vm,'B',f'D{i:02}'),find_metric(tm,'A',f'D{i:02}'),find_metric(tm,'B',f'D{i:02}')] for i in range(1,17)])
    image_or_note(d,fig/'confusion_matrices_test.png','Şekil 7. D06, D07, D12, D14, D15 ve D16 test karışıklık matrisleri (A/B).')
    heading(d,'8. Kontrol deneyleri ve hata incelemesi')
    heading(d,'8.1. Kör görsel tahmin',2)
    text(d,'Doğrulama sekanslarından seçilen beşer kareyi dosya adlarını göstermeden karışık sırayla incelemek için ayrı görsel deneme klasörü hazırlanmıştır. Burada on kişisel tahmin, gerçek sınıflar açıklanmadan öğrenci tarafından kaydedilecektir. Ardından doğru sınıflarla ve D12 kare kararlarıyla karşılaştırılacaktır. Bu kontrolün otomatik olarak doldurulması uygun değildir; kişisel gözlemler ve yanlış tahminler ayrıca not edilmelidir.')
    heading(d,'8.2. Ön işlemenin etkisi',2)
    text(d,'D07 için aynı maskeler korunarak üç görüntü sürümü karşılaştırılır: ham yoğunluk, kare bazlı min–maks normalizasyon ve clipLimit=2.0, tileGridSize=(8,8) ayarlı CLAHE. İkinci ve üçüncü sürümde histogram ve GLCM yoğunluk aralığı [0,1] olur. Her sürümde özellikler yeniden çıkarılır, merkezler yalnızca geliştirmede yeniden hesaplanır. Bu inceleme görüntü yoğunluğunu dönüştürmenin çekirdek ayrımına katkısını sınar.')
    if controls is not None:
        table(d,['Yöntem','Sürüm','Grup','Dengeli doğruluk','F1'],[[r.method,r.variant,r.group,fmt(r.balanced_accuracy),fmt(r.f1)] for r in controls.itertuples()])
    heading(d,'8.3. Sınır hatalarının etkisi',2)
    text(d,'GT/SEG anotasyonu bulunan ve kapsamı doğrulanabilen çekirdekler için tahmin nesneleri en az 0,50 IoU ile bire bir eşleştirilir. Her iki yöntem tarafından eşlenen ortak çekirdeklerde alan, çevre, dairesellik, ortalama yoğunluk, kontrast ve entropinin GT’ye göre mutlak farkları karşılaştırılır. Eşleşemeyen nesneler ayrıca raporlanır. Kısmi GT maskesindeki anotasyonsuz alanlar yanlış pozitif değerlendirmesine sokulmaz.')
    heading(d,'9. Sonuçların yorumlanması ve sınırlılıklar')
    text(d,'İki yöntem için birinci sorum segmentasyonun ne kadar tutarlı olduğudur. Daha yüksek Dice değerinin mutlaka daha iyi çekirdek sayımı veya sekans sınıflandırması anlamına gelmediğini göz önünde bulundurmak gerekir. Örneğin birleşik bir çekirdek maskesi piksel düzeyinde geniş bir alanı doğru gösterebilir; ancak iki ayrı çekirdeği tek nesneye indirgediğinde şekil ölçüleri ve karedeki oy sayısı değişir.')
    text(d,'İkinci soru hangi özniteliklerin karar üzerinde daha etkili olduğudur. Yoğunluk ölçüleri iki kaydın genel aydınlatma farkına hassas olabilir; D15 ile parlaklık bilgisi bilinçli biçimde zayıflatıldığında şekil ve doku özelliklerinin katkısı daha açık görülür. Bu nedenle D06, D07 ve D15’in aynı nesneler üzerinde karşılaştırılması gerekir. Kare oylaması D16 ise tek çekirdekten gelen kararsızlığın toplu kararda azalıp azalmadığını gösterecektir.')
    text(d,'Son olarak iki sekansın aynı görüntüleme düzenine veya benzer biyolojik koşullara sahip olabileceği ve çekirdek izlerinin farklı zaman bloklarında tekrar edebileceği unutulmamalıdır. Başarılı bir iki-sınıf sonucunu yeni sekanslara genellenebilir bir biyolojik sınıflandırıcı olarak yorumlamak doğru olmaz. Nihai değerlendirmede hatalı kare örnekleri, eksik GT kapsamı ve tekrar eden izlerin etkisi açıkça belirtilmelidir.')
    if tm is None:
        text(d,'Test değerlendirmesi tamamlanmadığından bağımsız test karşılaştırma tabloları henüz bulunmamaktadır. Mevcut eğitim ve doğrulama kayıtları ayrı olarak saklanmıştır.',bold=True)
    else:
        text(d,'Not: Sayısal tablolar, kayıtlı deney CSV dosyalarından otomatik aktarılmıştır. Nihai yorumlar, öğrencinin maskeleri ve hata örneklerini incelemesiyle gözden geçirilmelidir.')
    heading(d,'Kaynakça')
    for item in [
        'Cell Tracking Challenge. Fluo-N2DH-GOWT1 training dataset. https://celltrackingchallenge.net/2d-datasets/',
        'Üsküdar Üniversitesi. Görüntü İşleme Yüksek Lisans Final Ödevi, 2026–2027 Güz (19 sayfa).',
        'Ders öğretim elemanı. UNet_Starter_v2.ipynb, U-Net başlangıç eğitim kodu.',
        'Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI.',
        'Haralick, R. M., Shanmugam, K., Dinstein, I. (1973). Textural Features for Image Classification. IEEE Transactions on Systems, Man, and Cybernetics.',
        'Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms. IEEE Transactions on Systems, Man, and Cybernetics.',
    ]:text(d,item)
    heading(d,'Ek A. Tekrarlanabilirlik bilgileri')
    text(d,'Öğrenci no: 264309500; son beş hane: 09500; seed: 11526. U-Net ağırlıkları rastgele başlatılır ve iki sekansın geliştirme kareleri birlikte kullanılır. Resmî yarışma test arşivi kullanılmaz. Nihai tahminlerin test metriklerinden önce ayrı bir Git commit olarak saklanması gerekir. GitHub deposunda ham mikroskop görüntüleri, referans maskeleri, U-Net ağırlıkları veya bunları içeren notebook çıktıları paylaşılmaz.')
    text(d,'Çalıştırma sırası: (1) Colab U-Net pilotu, (2) PILOT=False nihai eğitim ve maske çıktıları, (3) klasik yöntem ve 32 deneyin test tahminleri, (4) tahminlerin ilk commit ile kilitlenmesi, (5) test ölçütleri ve kontrol analizleri, (6) ikinci commit ve raporun tamamlanması.')
    heading(d,'Ek B. Kullanılan 24 ölçünün hesaplama notları')
    text(d,'Aşağıdaki açıklamalar her iki yöntem için de geçerlidir. Yoğunluk özellikleri ham karede yalnızca ilgili çekirdeğin piksellerinden, doku özellikleri ise çekirdeğin içindeki geçerli komşu piksel çiftlerinden hesaplanır. Böylece siyah kırpma arka planı ölçümleri aşağı çekmez.')
    table(d,['Grup','Öznitelik','Ölçüm / açıklama'],[
       ['Yoğunluk','Ortalama','Maskenin içindeki piksel değerlerinin aritmetik ortalaması'],
       ['Yoğunluk','Medyan','Maskelenmiş piksel değerlerinin ortanca değeri'],
       ['Yoğunluk','Standart sapma','Popülasyon sapması, ddof = 0'],
       ['Yoğunluk','Minimum','Çekirdek içindeki en küçük ham değer'],
       ['Yoğunluk','Maksimum','Çekirdek içindeki en büyük ham değer'],
       ['Yoğunluk','Çarpıklık','scipy.stats.skew, bias = False'],
       ['Yoğunluk','Basıklık','scipy.stats.kurtosis, fisher = True, bias = False'],
       ['Yoğunluk','Entropi','256 kutuda −Σ p log₂(p), p = 0 terimleri dışlanır'],
       ['Şekil','Alan','Maskelenmiş piksel sayısı (piksel²)'],
       ['Şekil','Çevre','skimage.measure.regionprops perimeter (piksel)'],
       ['Şekil','Dairesellik','4π × alan / çevre²'],
       ['Şekil','Dış merkezlik','regionprops eccentricity, 0–1'],
       ['Şekil','Doluluk','Alan / konveks zarf alanı'],
       ['Şekil','Büyük eksen','regionprops axis_major_length'],
       ['Şekil','Küçük eksen','regionprops axis_minor_length'],
       ['Şekil','Eksen oranı','Büyük eksen / küçük eksen; sıfıra bölünme NA'],
       ['Doku','Kontrast','Σ (i−j)² P(i,j)'],
       ['Doku','Farklılık','Σ |i−j| P(i,j)'],
       ['Doku','Homojenlik','Σ P(i,j) / [1+(i−j)²]'],
       ['Doku','Enerji','√Σ P(i,j)²'],
       ['Doku','ASM','Σ P(i,j)²'],
       ['Doku','Korelasyon','Ortak dağılımın standartlaştırılmış kovaryansı'],
       ['Doku','Ortak entropi','−Σ P(i,j) log₂ P(i,j)'],
       ['Doku','En yüksek olasılık','max P(i,j)']])
    heading(d,'Ek C. D01–D16 deneylerinin uygulanma biçimi')
    table(d,['Deney','Girdi / öznitelik boyutu','Karar düzeyi'],[
       ['D01','8 yoğunluk','Çekirdek, en yakın merkez'],
       ['D02','8 şekil','Çekirdek, en yakın merkez'],
       ['D03','8 doku','Çekirdek, en yakın merkez'],
       ['D04','16 yoğunluk + şekil','Çekirdek, en yakın merkez'],
       ['D05','16 yoğunluk + doku','Çekirdek, en yakın merkez'],
       ['D06','16 şekil + doku','Çekirdek, en yakın merkez'],
       ['D07','24 öznitelik','Çekirdek, en yakın merkez'],
       ['D08','Seçilen 10','Çekirdek, en yakın merkez'],
       ['D09','Seçilen 5','Çekirdek, en yakın merkez'],
       ['D10','Seçilen 3','Çekirdek, en yakın merkez'],
       ['D11','En yüksek Fisher puanlı 1','Çekirdek, tek eşik'],
       ['D12','D08, D09 veya D10','Kare, çoğunluk oyu'],
       ['D13','72 kare özeti','Kare, en yakın merkez'],
       ['D14','Seçilen 10 kare özeti','Kare, en yakın merkez'],
       ['D15','8 şekil + 8 normalize doku','Çekirdek, en yakın merkez'],
       ['D16','D15 tahminleri','Kare, çoğunluk oyu']])
    text(d,'Her deneyin A ve B sürümleri vardır. Böylece on altı deneyi iki yöntemle çalıştırınca toplam otuz iki ana deney elde edilir. D15 sonuçlarının D06 ile karşılaştırılması, yoğunluk normalizasyonunun şekil ve dokudan alınan karara etkisini; D16 ise tek çekirdek kararlarından görüntü kararı oluşturmaya geçişi gösterir.')
    heading(d,'Ek D. Eksik veri ve hataların kaydedilmesi')
    text(d,'Bir özellik tanımsızsa bu durum doğrudan sıfır kabul edilmez. İlk olarak eksik değer NA biçiminde saklanır. Geliştirme tablosunda tamamen boş veya bütün örneklerde aynı olan bir özellikten model kurulmaz. Diğer eksik değerler yalnızca geliştirmenin medyanıyla doldurulur. Bu kural, doğrulama veya test verilerinden bilgi taşıyarak başarıyı yanlış biçimde yükseltmeyi engeller.')
    text(d,'Boş bir kare, çekirdek oyu hesaplanırken sınıf 0 olarak atanmaz; sonuç “karar yok” olarak saklanır ve değerlendirmeye hata olarak girer. Karar kapsamı, tek tek sınıfların duyarlılıkları ve toplam dengeli doğruluk birlikte raporlanır. Farklı yöntemler farklı sayıda çekirdek üretebildiği için çekirdek metriklerinin örnek sayıları da yazılır. Kare metriklerinde ise iki yöntemin ortak kareler üzerindeki farkına dikkat edilir.')
    text(d,'Kısmi GT anotasyonlarının olduğu bir görüntüde anotasyon yapılmamış alan, yanlışlıkla tam arka plan olarak kullanılmaz. Bu nedenle GT karşılaştırması öncelikle IoU ile eşleşen işaretli çekirdekler üzerinden yapılır; tam kare referans ölçümleri için ST ve GT ayrımı açık tutulur. Yöntemlerin farklı sonuç vermesi, yalnızca birinin hatalı olması değil, karşılaştırılan nesne örneklerinin farklılaşması anlamına da gelebilir.')
    dest.parent.mkdir(parents=True,exist_ok=True);d.save(dest)
    print(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--out',default='report/Final_Rapor_Taslak_264309500.docx');a=p.parse_args()
    build(a.project,a.out)
