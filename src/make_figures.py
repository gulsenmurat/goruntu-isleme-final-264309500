"""Deney sonuçlarından (stage2 tamamlandıktan sonra) rapor görselleri üretir.
Ham görüntü/maskeleri içeren figures/private dosyaları GitHub'a yüklenmez.
"""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from final_core import image,path_for,data_root,classic_mask,postprocess,FEATURES,SHAPE,INTENSITY,TEXTURE


def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.tight_layout();fig.savefig(path,dpi=155,bbox_inches='tight');plt.close(fig)


def figures(out,unet,root):
    out=Path(out);unet=Path(unet);root=data_root(root)
    pub=out.parent/'figures'/'numeric';private=out.parent/'figures'/'private'
    pub.mkdir(parents=True,exist_ok=True);private.mkdir(parents=True,exist_ok=True)
    trainfile=unet/'training.csv'
    if trainfile.exists():
        df=pd.read_csv(trainfile);fig,axes=plt.subplots(1,2,figsize=(9,3.5))
        for ax,a,b,name in zip(axes,['train_loss','train_dice'],['val_loss','val_dice'],['Kayıp','Dice']):
            ax.plot(df.epoch,df[a],'o-',label='Eğitim',markersize=3)
            ax.plot(df.epoch,df[b],'s-',label='Doğrulama',markersize=3)
            ax.set(title=name,xlabel='Epoch');ax.legend();ax.grid(alpha=.15)
        save(fig,pub/'training_curves.png')
    cells=pd.read_csv(out/'cells.csv',dtype={'sequence':str})
    data=cells[cells.group=='development'];fields=['mean','area','contrast']
    fig,axes=plt.subplots(2,3,figsize=(11,6.5))
    for r,method in enumerate(['A','B']):
        dd=data[data.method==method]
        for c,field in enumerate(fields):
            ax=axes[r,c]
            vectors=[dd.loc[dd.class_label==k,field].dropna().to_numpy() for k in (0,1)]
            ax.boxplot(vectors,labels=['01','02'],showfliers=False)
            ax.set(title=f'{method}: {field}',xlabel='Sekans');ax.grid(alpha=.12)
    save(fig,pub/'feature_boxplots.png')
    for method in ['A','B']:
        dd=data[data.method==method]
        usable=[f for f in FEATURES if dd[f].notna().sum()>10]
        corr=dd[usable].corr(method='spearman').to_numpy()
        fig,ax=plt.subplots(figsize=(9,7))
        heat=ax.imshow(corr,interpolation='nearest',vmin=-1,vmax=1,cmap='coolwarm')
        ax.set(xticks=range(len(usable)),yticks=range(len(usable)),xticklabels=usable,yticklabels=usable,
               title=f'{method} - Spearman korelasyonları')
        plt.setp(ax.get_xticklabels(),rotation=80,ha='right',fontsize=7)
        plt.setp(ax.get_yticklabels(),fontsize=7)
        fig.colorbar(heat,ax=ax,fraction=.04)
        save(fig,pub/f'correlations_{method}.png')
        fig,ax=plt.subplots(figsize=(5.8,4.4))
        for k,s in [(0,'01'),(1,'02')]:
            part=dd[dd.class_label==k]
            ax.scatter(part['mean'],part['area'],alpha=.4,s=12,label=s)
        ax.set(xlabel='Ortalama yoğunluk',ylabel='Alan (piksel²)',title=f'{method} - iki özellik birlikte')
        ax.legend();save(fig,pub/f'scatter_{method}.png')
    ranked=pd.read_csv(out/'selection.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,method in zip(axes,['A','B']):
        r=ranked[(ranked.method==method)&(ranked.unit=='cell')].sort_values('rank').head(10)
        ax.barh(r.feature.iloc[::-1],r.fisher.iloc[::-1]);ax.set(title=f'{method} - en iyi 10 (Fisher)',xlabel='Fisher puanı')
    save(fig,pub/'top10_rankings.png')
    seg=pd.read_csv(out/'segmentation.csv',dtype={'sequence':str})
    for seq in ['01','02']:
        dd=seg[(seg.sequence==seq)&(seg.group=='test')].sort_values('frame')
        fig,ax=plt.subplots(figsize=(9,3.5))
        for method in ['A','B']:
            sub=dd[dd.method==method]
            ax.plot(sub.frame,sub.pred_count,'o-',label=f'{method} tahmin',markersize=3)
        truth=dd[dd.method=='A'];ax.plot(truth.frame,truth.tra_count,'k--',label='TRA referans',lw=1.4)
        ax.set(title=f'Sekans {seq} - test sayım değişimi',xlabel='Kare',ylabel='Çekirdek sayısı');ax.legend();ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        save(fig,pub/f'count_sequence_{seq}.png')
        f=2 if seq=='01' else 1
        x=image(path_for(root,seq,f));ref=image(path_for(root,seq,f,'ST'))>0
        a=postprocess(classic_mask(x))>0
        b=postprocess(image(unet/'binary'/seq/f't{f:03}.png')>0)>0
        fig,axes=plt.subplots(1,4,figsize=(12,3.6))
        for ax,mask,title in zip(axes,[x,ref,a,b],['Ham','ST (referans)','A - klasik','B - U-Net']):
            ax.imshow(mask,cmap='gray');ax.set_title(title);ax.axis('off')
        save(fig,private/f'mask_comparison_{seq}.png')
    preds=pd.read_csv(out/'predictions_locked.csv',dtype={'sequence':str})
    show=['D06','D07','D12','D14','D15','D16']
    fig,axes=plt.subplots(4,3,figsize=(11,11))
    for mi,method in enumerate(['A','B']):
        for j,expt in enumerate(show):
            d=preds[(preds.method==method)&(preds.experiment==expt)&(preds.group=='test')]
            m=np.array([[(np.array(d.actual_class.eq(a))&np.array(d.predicted_class.eq(b))).sum() for b in [0,1,-1]] for a in [0,1]],dtype=int)
            ax=axes[2*mi+j//3,j%3];ax.imshow(m,cmap='Greys')
            for a in range(2):
                for b in range(3):ax.text(b,a,str(m[a,b]),ha='center',va='center',color='red' if m[a,b]>m.max()/2 else 'black')
            ax.set(xticks=[0,1,2],yticks=[0,1],xticklabels=['0','1','Karar yok'],yticklabels=['0','1'],
                   xlabel='Tahmin',ylabel='Gerçek',title=f'{method}-{expt}')
    save(fig,pub/'confusion_matrices_test.png')
    print('Rapor grafikleri hazır. figures/private dosyaları GitHub’a yüklenmeyecek.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',default='Fluo-N2DH-GOWT1');p.add_argument('--unet',default='final/11526');p.add_argument('--out',default='outputs');a=p.parse_args()
    figures(a.out,a.unet,a.dataset)
