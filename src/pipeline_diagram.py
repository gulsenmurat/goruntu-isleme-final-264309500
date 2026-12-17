"""Klasik yöntem ve U-Net'in aynı görüntülerde izlendiği sade akış şeması."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

def make(path):
    fig,ax=plt.subplots(figsize=(10,4.7));ax.set_xlim(0,12);ax.set_ylim(0,6.1);ax.axis('off')
    def node(x,y,w,h,t):
        a=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',ec='black',fc='white',lw=1)
        ax.add_patch(a);ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9)
    def arr(x0,y0,x1,y1):ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='->',mutation_scale=12,lw=1))
    node(3.8,5,4.4,.65,'Ortak 01/02 sekansları ve zaman blokları')
    arr(6,5,6,4.65);arr(6,4.65,2.8,4.25);arr(6,4.65,9.2,4.25)
    node(.7,3.45,4.2,.8,'A: Vize E15_open3\nKlasik segmentasyon')
    node(7.1,3.45,4.2,.8,'B: Öğrencinin eğiteceği U-Net\nTek model, ST maskeleri')
    arr(2.8,3.45,2.8,3.03);arr(9.2,3.45,9.2,3.03)
    node(.7,2.26,4.2,.75,'Maske temizliği ve 8-komşu etiketleme')
    node(7.1,2.26,4.2,.75,'Maske temizliği ve 8-komşu etiketleme')
    arr(2.8,2.26,2.8,1.87);arr(9.2,2.26,9.2,1.87)
    node(.7,1.08,4.2,.75,'24 özellik + D15 normalizasyonu')
    node(7.1,1.08,4.2,.75,'24 özellik + D15 normalizasyonu')
    arr(2.8,1.08,6,.72);arr(9.2,1.08,6,.72)
    node(3.95,.1,4.1,.58,'D01–D16: çekirdek ve kare sınıflandırması')
    ax.set_title('Şekil: İki segmentasyon yönteminin paralel işleyişi',fontsize=11)
    fig.savefig(path,dpi=160,bbox_inches='tight');plt.close(fig)

if __name__=='__main__':
    p=Path('figures/numeric/pipeline_overview.png');p.parent.mkdir(parents=True,exist_ok=True);make(p)
