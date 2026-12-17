"""Görüntü İşleme finali, 264309500. Eğitim dışındaki klasik analiz işlemleri.

Kullanım: python src/final_core.py inventory --dataset ... --out outputs
         python src/final_core.py stage1 --dataset ... --unet ... --out outputs
         python src/final_core.py stage2 --dataset ... --out outputs --locked-commit <commit>

Stage1 test ST/GT/TRA dosyalarını AÇMAZ. Test sonuçları stage2'de hesaplanır.
"""
from __future__ import annotations
import argparse, json, csv, hashlib, math, os, platform, time, warnings
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from scipy import stats, ndimage as ndi
from skimage.measure import regionprops
from skimage.morphology import remove_small_objects
from sklearn.metrics import confusion_matrix
try:
    from . import analysis_core as midterm
except ImportError:
    import analysis_core as midterm

SEED=11526
STUDENT='264309500'
GROUPS={'test':range(0,17),'validation':range(22,38),'development':range(43,92)}
IDX=list(range(92))
INTENSITY=['mean','median','std','min','max','skew','kurtosis','entropy']
SHAPE=['area','perimeter','circularity','eccentricity','solidity','major_axis','minor_axis','axis_ratio']
TEXTURE=['contrast','dissimilarity','homogeneity','energy','asm','correlation','joint_entropy','max_probability']
FEATURES=INTENSITY+SHAPE+TEXTURE
NOR_TEXTURE=['norm_'+x for x in TEXTURE]
D15=SHAPE+NOR_TEXTURE
DIRECTIONS=[(0,1),(-1,1),(-1,0),(-1,-1)]
EPS=1e-12
CLASSIC=json.loads((Path(__file__).resolve().parent.parent/'docs'/'vize_final_pipeline.json').read_text(encoding='utf-8'))['config']


def data_root(path):
    p=Path(path).expanduser()
    if (p/'Fluo-N2DH-GOWT1'/'01').exists(): p=p/'Fluo-N2DH-GOWT1'
    if not (p/'01').is_dir() or not (p/'02').is_dir():
        raise FileNotFoundError(f'Fluo-N2DH-GOWT1/01 ve 02 dizinleri yok: {p}')
    return p


def image(path):
    with Image.open(path) as im:
        return np.asarray(im).copy()


def path_for(root,seq,frame,kind='img'):
    if kind=='img': return root/seq/f't{int(frame):03}.tif'
    if kind=='ST': return root/(seq+'_ST')/'SEG'/f'man_seg{int(frame):03}.tif'
    if kind=='GT': return root/(seq+'_GT')/'SEG'/f'man_seg{int(frame):03}.tif'
    if kind=='TRA': return root/(seq+'_GT')/'TRA'/f'man_track{int(frame):03}.tif'
    raise ValueError(kind)


def split_of(frame):
    if frame<=16:return 'test'
    if 22<=frame<=37:return 'validation'
    if frame>=43:return 'development'
    return 'buffer'


def safe_csv(df,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(path,index=False,encoding='utf-8-sig')


def inventory(root,out):
    root=data_root(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for s in ('01','02'):
        for f in IDX:
            src=path_for(root,s,f)
            if not src.exists(): raise FileNotFoundError(src)
            x=image(src)
            rows.append(dict(sequence=s,frame=f,frame_id=f'{s}-t{f:03}',group=split_of(f),
                label=int(s=='02'),filename=f'{s}/t{f:03}.tif',height=x.shape[0],width=x.shape[1],
                dtype=str(x.dtype),min=int(x.min()),max=int(x.max()),
                st_exists=int(path_for(root,s,f,'ST').exists()),gt_exists=int(path_for(root,s,f,'GT').exists()),
                tra_exists=int(path_for(root,s,f,'TRA').exists()),seed=SEED))
    df=pd.DataFrame(rows)
    assert df.groupby('group').size().to_dict()=={'buffer':20,'development':98,'test':34,'validation':32}
    safe_csv(df,out/'split.csv')
    counts=df.groupby(['group','sequence']).agg(frames=('frame','size'),gt=('gt_exists','sum'),st=('st_exists','sum'),tra=('tra_exists','sum')).reset_index()
    safe_csv(counts,out/'annotation_coverage.csv')
    # Vize karelerinin hangi zaman bloklarında olduğunu sayıyoruz; model girdisi değildir.
    vize=Path(__file__).resolve().parent.parent/'docs'/'vize_selected_frames.csv'
    if vize.exists():
        mid=pd.read_csv(vize,dtype={'sequence':str})
        merged=mid.merge(df[['sequence','frame','group']],on=['sequence','frame'],how='left')
        safe_csv(merged,out/'midterm_overlap.csv')
    return df


def classic_mask(img):
    _,steps=midterm.process(img,CLASSIC,want_steps=True)
    return np.asarray(steps['labels'])>0


def postprocess(binary, min_area=40):
    """A ve B için aynı 8-komşu bileşen/alan eşiği; yama birleşimi tamamlandıktan sonra."""
    cleaned=remove_small_objects(np.asarray(binary,dtype=bool),min_size=min_area,connectivity=2)
    labels,n=ndi.label(cleaned,structure=np.ones((3,3),dtype=np.uint8))
    return labels.astype(np.int32)


def quantize(vals,lo,hi,levels=32):
    z=np.clip((np.asarray(vals,dtype=np.float64)-lo)/max(hi-lo,EPS),0,1)
    return np.minimum(levels-1,np.floor(levels*z).astype(np.int16))


def masked_glcm(gray,mask,lo,hi,levels=32,dist=1):
    """Yalnızca her iki ucu maske içinde olan piksel çiftleri.
    0/45/90/135 derece, simetrik matris, her yönün eşit ağırlıklı ortalaması.
    """
    q=quantize(gray,lo,hi,levels);results=[]
    h,w=q.shape
    for dr,dc in DIRECTIONS:
        dr*=dist;dc*=dist
        r0=max(0,-dr);r1=min(h,h-dr);c0=max(0,-dc);c1=min(w,w-dc)
        if r1<=r0 or c1<=c0: continue
        a=q[r0:r1,c0:c1]; b=q[r0+dr:r1+dr,c0+dc:c1+dc]
        va=mask[r0:r1,c0:c1]&mask[r0+dr:r1+dr,c0+dc:c1+dc]
        if not va.any():continue
        ix=a[va]*levels+b[va];m=np.bincount(ix,minlength=levels*levels).reshape(levels,levels).astype(float)
        m=m+m.T;m/=m.sum()
        I,J=np.indices(m.shape);diff=np.abs(I-J)
        contrast=float((m*diff**2).sum())
        diss=float((m*diff).sum())
        homo=float((m/(1+diff**2)).sum())
        asm=float((m*m).sum()); energy=float(np.sqrt(asm))
        p=m.sum(axis=1);qj=m.sum(axis=0); mi=float((p*np.arange(levels)).sum());mj=float((qj*np.arange(levels)).sum())
        vi=float((p*(np.arange(levels)-mi)**2).sum());vj=float((qj*(np.arange(levels)-mj)**2).sum())
        corr=float((m*(I-mi)*(J-mj)).sum()/np.sqrt(vi*vj)) if vi>EPS and vj>EPS else float('nan')
        nz=m[m>0]; entr=float(-(nz*np.log2(nz)).sum())
        results.append([contrast,diss,homo,energy,asm,corr,entr,float(m.max())])
    if not results:return {k:float('nan') for k in TEXTURE}
    v=np.asarray(results)
    return {k:float(np.nanmean(v[:,i])) if np.isfinite(v[:,i]).any() else float('nan') for i,k in enumerate(TEXTURE)}


def intensity_stats(pixels,global_min,global_max):
    p=np.asarray(pixels,dtype=float)
    hist,_=np.histogram(np.clip(p,global_min,global_max),bins=256,range=(global_min, max(global_max,global_min+1)))
    probs=hist[hist>0]/max(hist.sum(),1)
    return dict(mean=float(p.mean()), median=float(np.median(p)),std=float(p.std(ddof=0)),
        min=float(p.min()),max=float(p.max()),
        skew=float(stats.skew(p,bias=False)) if p.size>=3 and p.std()>0 else np.nan,
        kurtosis=float(stats.kurtosis(p,fisher=True,bias=False)) if p.size>=4 and p.std()>0 else np.nan,
        entropy=float(-(probs*np.log2(probs)).sum()))


def features_one(x,region,global_min,global_max):
    # region.image: nesne sınırları içinde maske; x kesiti konumla eşleşir.
    mask=region.image; rr,cc=region.bbox[0],region.bbox[1]
    cut=x[rr:region.bbox[2],cc:region.bbox[3]].astype(float)
    pix=cut[mask]
    stat=intensity_stats(pix,global_min,global_max)
    perimeter=float(region.perimeter)
    maj=float(region.axis_major_length);minor=float(region.axis_minor_length)
    stat.update(dict(area=float(region.area),perimeter=perimeter,
        circularity=float(4*np.pi*region.area/(perimeter**2)) if perimeter>0 else np.nan,
        eccentricity=float(region.eccentricity),solidity=float(region.solidity),major_axis=maj,minor_axis=minor,
        axis_ratio=maj/minor if minor>0 else np.nan))
    stat.update(masked_glcm(cut,mask,global_min,global_max))
    m,M=float(pix.min()),float(pix.max())
    if M<=m: stat.update({'norm_'+k:np.nan for k in TEXTURE})
    else: stat.update({'norm_'+k:v for k,v in masked_glcm(cut,mask,m,M).items()})
    return stat


def feature_table(root,unet,out,split):
    root=data_root(root);unet=Path(unet);out=Path(out)
    train=split.loc[split.group=='development']
    gmin,gmax=int(train['min'].min()),int(train['max'].max())
    if gmax<=gmin:raise ValueError('Geliştirme yoğunluk aralığı geçersiz')
    records=[];mask_records=[];seqrows=[]
    for _,rec in split[split.group!='buffer'].iterrows():
        seq=str(rec.sequence);f=int(rec.frame);x=image(path_for(root,seq,f)); base=f'{seq}-t{f:03}'
        um=unet/'binary'/seq/f't{f:03}.png'
        if not um.exists():raise FileNotFoundError(f'U-Net çıktı maskesi bulunamadı: {um}. Colab final çalışma ZIP dosyasını çıkarın.')
        ub=image(um)>0
        if ub.shape!=x.shape:raise ValueError(f'Maske boyutu eşleşmedi: {um}')
        for method in ('A','B'):
            tick=time.perf_counter();raw=classic_mask(x) if method=='A' else ub
            labels=postprocess(raw)
            dt=(time.perf_counter()-tick)*1000 # U-Net GPU inference süresi burada YOK, training.csv ayrı tutulur.
            mask_records.append(dict(method=method,sequence=seq,frame=f,group=rec.group,raw_pixels=int(raw.sum()),
                post_pixels=int((labels>0).sum()),prediction_count=int(labels.max()),postprocessing_ms=round(dt,3)))
            regions=regionprops(labels)
            for region in regions:
                obj=f'{method}-{seq}-t{f:03}-c{int(region.label):04}'
                vals=features_one(x,region,gmin,gmax)
                records.append(dict(method=method,frame_id=base,cell_id=obj,sequence=seq,frame=f,
                    group=rec.group,class_label=int(seq=='02'),**vals))
        seqrows.append(dict(sequence=seq,frame=f,group=rec.group))
        print(f'Feature extraction: {seq} t{f:03} ({rec.group})', flush=True)
    cells=pd.DataFrame(records)
    safe_csv(cells,out/'cells.csv');safe_csv(pd.DataFrame(mask_records),out/'mask_counts_locked.csv')
    return cells,pd.DataFrame(mask_records)


def frame_features(cells,split):
    rows=[]
    for method in ['A','B']:
        for _,rec in split[split.group!='buffer'].iterrows():
            seq=str(rec.sequence);fr=int(rec.frame);frameid=f'{seq}-t{fr:03}'
            sub=cells[(cells.method==method)&(cells.frame_id==frameid)]
            row=dict(method=method,sequence=seq,frame=fr,frame_id=frameid,group=rec.group,
                     class_label=int(seq=='02'),cell_count=len(sub))
            for k in FEATURES:
                values=pd.to_numeric(sub[k],errors='coerce').to_numpy(dtype=float)
                valid=values[np.isfinite(values)]
                row[k+'_mean']=float(valid.mean()) if len(valid) else np.nan
                row[k+'_std']=float(valid.std(ddof=0)) if len(valid) else np.nan
                row[k+'_median']=float(np.median(valid)) if len(valid) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def safe_metric(y_true,y_pred):
    a=np.asarray(y_true,dtype=int);b=np.asarray(y_pred,dtype=int)
    if not len(a):return dict(n=0,accuracy=np.nan,balanced_accuracy=np.nan,precision=np.nan,recall=np.nan,f1=np.nan,coverage=np.nan,n0=0,n1=0,no_decision=0)
    n0=int((a==0).sum());n1=int((a==1).sum());no=int((b<0).sum())
    tp=int(((a==1)&(b==1)).sum());fp=int(((a==0)&(b==1)).sum());fn=int(((a==1)&(b!=1)).sum())
    r1=tp/(tp+fn) if tp+fn else np.nan
    r0=float(((a==0)&(b==0)).sum()/n0) if n0 else np.nan
    precision=tp/(tp+fp) if tp+fp else 0.
    recall=r1 if np.isfinite(r1) else np.nan
    f1=2*precision*recall/(precision+recall) if np.isfinite(recall) and (precision+recall)>0 else 0.
    return dict(n=len(a),n0=n0,n1=n1,no_decision=no,coverage=float(1-no/len(a)),
        accuracy=float((a==b).mean()),balanced_accuracy=float(np.nanmean([r0,r1])),
        precision=float(precision),recall=float(recall),f1=float(f1))


class Centroid:
    def __init__(self, columns):self.columns=list(columns)
    def fit(self,dev):
        mat=dev[self.columns].replace([np.inf,-np.inf],np.nan)
        self.medians=mat.median().fillna(0)
        matrix=mat.fillna(self.medians).to_numpy(dtype=float)
        self.mu=matrix.mean(axis=0);self.std=matrix.std(axis=0,ddof=0);self.std=np.where(self.std>EPS,self.std,1)
        z=(matrix-self.mu)/self.std
        labels=dev['class_label'].to_numpy(dtype=int)
        if not ((labels==0).any() and (labels==1).any()):raise ValueError('Geliştirmede iki sınıf gerekir')
        self.centers=np.stack([z[labels==0].mean(axis=0),z[labels==1].mean(axis=0)])
        return self
    def predict(self,items):
        if not len(items):return np.empty((0,2)),np.empty((0,),dtype=int)
        z=(items[self.columns].replace([np.inf,-np.inf],np.nan).fillna(self.medians).to_numpy(dtype=float)-self.mu)/self.std
        dist=np.sqrt(((z[:,None,:]-self.centers[None,:,:])**2).sum(axis=2))
        return dist,np.argmin(dist,axis=1).astype(int)


def rank_features(dev,cols):
    tmp=dev[list(cols)].replace([np.inf,-np.inf],np.nan)
    # Tamamen boş ve sabit sütun dışlanır.
    usable=[k for k in cols if tmp[k].notna().any() and tmp[k].dropna().nunique()>1]
    med=tmp[usable].median();x=tmp[usable].fillna(med)
    y=dev['class_label'].to_numpy(dtype=int);scores=[]
    for k in usable:
        x0=x.loc[y==0,k].to_numpy();x1=x.loc[y==1,k].to_numpy()
        if not len(x0) or not len(x1):continue
        m0=float(x0.mean());m1=float(x1.mean());s0=float(x0.std(ddof=1)) if len(x0)>1 else 0.
        s1=float(x1.std(ddof=1)) if len(x1)>1 else 0.
        fisher=(m1-m0)**2/(s0**2+s1**2+EPS)
        pooled=np.sqrt(((len(x0)-1)*s0**2+(len(x1)-1)*s1**2)/max(len(x0)+len(x1)-2,1))
        cd=(m1-m0)/pooled if pooled>EPS else np.nan
        scores.append(dict(feature=k,n0=int(len(x0)),n1=int(len(x1)),mean0=m0,mean1=m1,
            sd0=s0,sd1=s1,median0=float(np.median(x0)),median1=float(np.median(x1)),fisher=fisher,cohen_d=cd,
            missing=int(tmp[k].isna().sum())))
    score=pd.DataFrame(scores).sort_values('fisher',ascending=False,kind='stable')
    selected=[];postponed=[]
    for k in score.feature:
        too_similar=False
        for old in selected:
            corr=x[[k,old]].corr(method='spearman').iloc[0,1]
            if np.isfinite(corr) and abs(corr)>=.9:too_similar=True;break
        (postponed if too_similar else selected).append(k)
    ordered=selected+postponed
    score['rank']=score.feature.map({n:i+1 for i,n in enumerate(ordered)})
    score['postponed_high_correlation']=score.feature.isin(postponed)
    return ordered,score


def record_predictions(predictions,method,expt,unit,rows,dist,pred):
    if not len(rows):return
    for i,(_,r) in enumerate(rows.iterrows()):
        predictions.append(dict(method=method,experiment=expt,unit=unit,group=r.group,
            sequence=r.sequence,frame=int(r.frame),frame_id=r.frame_id,
            sample_id=r.cell_id if unit=='cell' else r.frame_id,
            actual_class=int(r.class_label),predicted_class=int(pred[i]),
            distance0=float(dist[i,0]),distance1=float(dist[i,1]),
            vote0='',vote1='',decision_reason='no_decision' if pred[i]<0 else 'nearest_centroid'))


def class_predictions(method,cells,frames,split):
    cc=cells[cells.method==method].copy();ff=frames[frames.method==method].copy()
    dev=cc[cc.group=='development'];val=cc[cc.group=='validation']
    if not len(dev):raise ValueError(f'{method} için geliştirme çekirdeği yok')
    ranked,sel=rank_features(dev,FEATURES)
    ranked72,sel72=rank_features(ff[ff.group=='development'],[k for k in ff.columns if k.endswith(('_mean','_std','_median'))])
    defs={
        'D01':INTENSITY,'D02':SHAPE,'D03':TEXTURE,
        'D04':INTENSITY+SHAPE,'D05':INTENSITY+TEXTURE,'D06':SHAPE+TEXTURE,
        'D07':FEATURES,'D08':ranked[:10],'D09':ranked[:5],'D10':ranked[:3],
        'D13':[k for k in ff.columns if k.endswith(('_mean','_std','_median'))],
        'D14':ranked72[:10], 'D15':D15}
    preds=[]
    fitted={}
    for expt,columns in defs.items():
        if expt not in ('D13','D14') and not columns: continue
        unit='frame' if expt in ('D13','D14') else 'cell'; dat=ff if unit=='frame' else cc
        c=Centroid(columns).fit(dat[dat.group=='development']);fitted[expt]=c
        for grp in ('validation','test'):
            sub=dat[dat.group==grp];dist,pred=c.predict(sub)
            if unit=='frame' and len(sub):
                empty=sub.cell_count.to_numpy()==0
                pred[empty]=-1;dist[empty,:]=np.nan
            record_predictions(preds,method,expt,unit,sub,dist,pred)
    # D11: tek özellik (en yüksek Fisher), eşiği geliştirme sınıf ortalamalarının ortası.
    f=ranked[0]
    d=dev[[f,'class_label']].replace([np.inf,-np.inf],np.nan);med=float(d[f].median())
    m0=float(d[d.class_label==0][f].fillna(med).mean());m1=float(d[d.class_label==1][f].fillna(med).mean());cut=(m0+m1)/2
    for group in ['validation','test']:
        rows=cc[cc.group==group];v=rows[f].replace([np.inf,-np.inf],np.nan).fillna(med).to_numpy()
        pred=((v>cut) if m1>=m0 else (v<cut)).astype(int)
        for (_,r),value,cl in zip(rows.iterrows(),v,pred):
            preds.append(dict(method=method,experiment='D11',unit='cell',group=group,
                sequence=r.sequence,frame=int(r.frame),frame_id=r.frame_id,sample_id=r.cell_id,
                actual_class=int(r.class_label),predicted_class=int(cl),distance0=abs(value-m0),distance1=abs(value-m1),
                vote0='',vote1='',decision_reason='single_threshold:'+f))
    # D12: D08, D09, D10 kare oyu; doğrulamada dengeli doğruluğu en yüksek, eşitlikte daha az özellik.
    temp=pd.DataFrame(preds)
    candidates=[]
    for expt,size in [('D08',10),('D09',5),('D10',3)]:
        subset=temp[(temp.experiment==expt)&(temp.group=='validation')]
        predmap={}
        for frame_id,part in subset.groupby('frame_id'):
            predmap[frame_id]=majority(part)[0]
        valframe=ff[ff.group=='validation']
        m=safe_metric(valframe.class_label.to_numpy(),valframe.frame_id.map(lambda s:predmap.get(s,-1)).to_numpy())
        candidates.append((m['balanced_accuracy'], -size, expt))
    winner=max(candidates)[2]
    # D12, D16 votes. No decision for frames with no detections.
    for expt,src in [('D12',winner),('D16','D15')]:
        for group in ['validation','test']:
            subpred=temp[(temp.experiment==src)&(temp.group==group)]
            for _,frame in ff[ff.group==group].iterrows():
                grp=subpred[subpred.frame_id==frame.frame_id]
                if len(grp):outcome,n0,n1,dist0,dist1,why=majority(grp)
                else:outcome,n0,n1,dist0,dist1,why=-1,0,0,np.nan,np.nan,'no_decision'
                preds.append(dict(method=method,experiment=expt,unit='frame',group=group,
                    sequence=frame.sequence,frame=int(frame.frame),frame_id=frame.frame_id,
                    sample_id=frame.frame_id,actual_class=int(frame.class_label),predicted_class=int(outcome),
                    distance0=dist0,distance1=dist1,vote0=n0,vote1=n1,decision_reason=why+';source='+src))
    result=pd.DataFrame(preds)
    # in case degenerate images: all 16 experiment names should still appear (D12, D16 appended).
    assert set(result.experiment.unique())=={f'D{i:02}' for i in range(1,17)}
    sel['method']=method;sel['unit']='cell';sel72['method']=method;sel72['unit']='frame'
    return result,pd.concat([sel,sel72],ignore_index=True),dict(D12_source=winner,features={k:v for k,v in defs.items()},d11_feature=f,
        chosen_cell_features=ranked[:10],chosen_frame_features=ranked72[:10])


def majority(part):
    n0=int((part.predicted_class==0).sum());n1=int((part.predicted_class==1).sum())
    d0=float(part.distance0.mean());d1=float(part.distance1.mean())
    if n0>n1:return 0,n0,n1,d0,d1,'majority'
    if n1>n0:return 1,n0,n1,d0,d1,'majority'
    return (int(d1<d0),n0,n1,d0,d1,'distance_tiebreak')


def validate_metrics(pred,groups=('validation',)):
    rows=[]
    for (method,expt,group),df in pred[pred.group.isin(groups)].groupby(['method','experiment','group'],sort=True):
        row=safe_metric(df.actual_class,df.predicted_class)
        rows.append(dict(method=method,experiment=expt,unit=df.unit.iloc[0],group=group,**row))
    return pd.DataFrame(rows)


def stage1(root,unet,out):
    root=data_root(root);out=Path(out);out.mkdir(exist_ok=True,parents=True)
    split=inventory(root,out)
    cells,post=feature_table(root,unet,out,split)
    frames=frame_features(cells,split);safe_csv(frames,out/'frames.csv')
    predictions=[];ranks=[];cfg={}
    for method in ['A','B']:
        a,b,c=class_predictions(method,cells,frames,split);predictions.append(a);ranks.append(b);cfg[method]=c
    predictions=pd.concat(predictions,ignore_index=True)
    # Bütün metrikler sadece validation grubunda. Test satırlarına bakarak seçim yapılmaz.
    safe_csv(predictions,out/'predictions_locked.csv')
    # Yönergedeki sabit isim; kilitli tahminlerin aynı içeriği.
    safe_csv(predictions,out/'predictions.csv')
    unet=Path(unet)
    if not (unet/'training.csv').exists():
        raise FileNotFoundError('U-Net training.csv bulunamadı. PILOT=False eğitim tamamlanmış olmalı.')
    import shutil
    shutil.copy2(unet/'training.csv',out/'training.csv')
    if (unet/'config.json').exists():shutil.copy2(unet/'config.json',out/'unet_training_config.json')
    safe_csv(pd.concat(ranks,ignore_index=True),out/'selection.csv')
    val=validate_metrics(predictions)
    safe_csv(val,out/'validation_metrics.csv')
    config=dict(student=STUDENT,seed=SEED,unet_source='UNet_Starter_v2.ipynb',classic_experiment='E15_open3',
        classic=CLASSIC,postprocessing={'connectivity':8,'min_area':40},
        train_only_global_intensity_range=[int(split.loc[split.group=='development','min'].min()),int(split.loc[split.group=='development','max'].max())],
        glcm={'levels':32,'distance':1,'angles':[0,45,90,135],'symmetric':True,'masked_pairs':True},
        d12_by_method={a:cfg[a]['D12_source'] for a in cfg},
        features=cfg,unet_inference_time='not included in postprocessing_ms; provide GPU inference timing separately',
        stage='locked_before_test_references')
    (out/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    lockfiles=['config.json','split.csv','cells.csv','frames.csv','selection.csv','predictions_locked.csv','predictions.csv',
               'mask_counts_locked.csv','training.csv']
    if (out/'unet_training_config.json').exists():lockfiles.append('unet_training_config.json')
    hashes={f:hashlib.sha256((out/f).read_bytes()).hexdigest() for f in lockfiles}
    (out/'lock_manifest.json').write_text(json.dumps({'sha256':hashes,'commit_required_before_stage2':True},indent=2),encoding='utf-8')
    print('AŞAMA 1: yalnızca dosyalar hazır. TEST METRİKLERİ HENÜZ HESAPLANMADI. Git commit oluşturun.')
    return config


def check_lock(out):
    saved=json.loads((out/'lock_manifest.json').read_text())['sha256']
    for fname,digest in saved.items():
        if hashlib.sha256((out/fname).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'Kilitlenmiş dosya değişmiş: {fname}')


def count_labels(label):
    return int(np.count_nonzero(np.unique(label)))


def segmentation_metrics(pred,ref):
    p=np.asarray(pred,dtype=bool);r=np.asarray(ref,dtype=bool)
    if p.shape!=r.shape:raise ValueError('Maske boyutu eşleşmiyor')
    tp=int((p&r).sum());fp=int((p&~r).sum());fn=int((~p&r).sum())
    total=(2*tp+fp+fn)
    return dict(dice=2*tp/total if total else np.nan,iou=tp/(tp+fp+fn) if tp+fp+fn else np.nan,
                precision=tp/(tp+fp) if tp+fp else np.nan,recall=tp/(tp+fn) if tp+fn else np.nan)


def stage2(root,out,locked_commit):
    if not locked_commit or len(locked_commit.strip())<7:raise RuntimeError('Önce GitHub ilk commit SHA kodunu belirtin (>=7 karakter)')
    root=data_root(root);out=Path(out);check_lock(out)
    split=pd.read_csv(out/'split.csv',dtype={'sequence':str})
    counts=pd.read_csv(out/'mask_counts_locked.csv',dtype={'sequence':str})
    preds=pd.read_csv(out/'predictions_locked.csv',dtype={'sequence':str})
    testmetric=validate_metrics(preds,groups=('test',));safe_csv(testmetric,out/'metrics.csv')
    coverage=[];segrows=[];overlaps=[]
    ufile=Path(json.loads((out/'unet_location.json').read_text())['path'])
    if not ufile.exists():
        ufile=out.resolve().parent/'final'/'11526'
    tpath=ufile/'inference_times.csv'
    tframe=pd.read_csv(tpath,dtype={'sequence':str}) if tpath.exists() else pd.DataFrame(columns=['sequence','frame','inference_ms'])
    for seq in ['01','02']:
        idsets={}
        for grp in ['development','validation','test']:
            # TRA kimlikleri yalnızca bu DEĞERLENDİRME aşamasında açılır.
            ids=set()
            for f in split[(split.sequence==seq)&(split.group==grp)].frame:
                tra=path_for(root,seq,f,'TRA')
                if tra.exists():ids.update(map(int,np.unique(image(tra))))
            ids.discard(0);idsets[grp]=ids
        overlaps.append(dict(sequence=seq,dev_val=len(idsets['development']&idsets['validation']),
             dev_test=len(idsets['development']&idsets['test']),val_test=len(idsets['validation']&idsets['test']),
             test_unique=len(idsets['test'])))
    for _,rec in split[split.group!='buffer'].iterrows():
        seq=str(rec.sequence);f=int(rec.frame);sub=counts[(counts.sequence==seq)&(counts.frame==f)]
        # ST test masks are accessed only after locked commit parameter.
        st=path_for(root,seq,f,'ST');gt=path_for(root,seq,f,'GT');tra=path_for(root,seq,f,'TRA')
        ref_st=image(st)>0 if st.exists() else None
        ref_gt=image(gt) if gt.exists() else None
        gt_coverage='not_verified_partial_possible' if ref_gt is not None else 'absent'
        count_gt=count_labels(image(tra)) if tra.exists() else np.nan
        coverage.append(dict(sequence=seq,frame=f,group=rec.group,st_exists=int(ref_st is not None),
                             gt_exists=int(ref_gt is not None),gt_full_coverage_verified=0,gt_coverage=gt_coverage))
        x=image(path_for(root,seq,f))
        for _,row in sub.iterrows():
            method=str(row.method)
            if method=='A':raw=classic_mask(x)
            else:raw=image(Path(out).parent/'final'/'11526'/'binary'/seq/f't{f:03}.png')>0 if (Path(out).parent/'final'/'11526'/'binary'/seq/f't{f:03}.png').exists() else None
            # We store the actual B path in config after stage1; use --unet via CLI if elsewhere.
            if method=='B' and raw is None:
                unet_path=json.loads((out/'unet_location.json').read_text())['path']
                raw=image(Path(unet_path)/'binary'/seq/f't{f:03}.png')>0
            mask=postprocess(raw)>0
            score=segmentation_metrics(mask,ref_st) if ref_st is not None else {'dice':np.nan,'iou':np.nan,'precision':np.nan,'recall':np.nan}
            match=tframe[(tframe.sequence==seq)&(tframe.frame==f)] if method=='B' else pd.DataFrame()
            gpu_ms=float(match.iloc[0].inference_ms) if len(match) else np.nan
            total_ms=float(row.postprocessing_ms)+(gpu_ms if method=='B' else 0)
            if method=='B' and not np.isfinite(gpu_ms):total_ms=np.nan
            error=float(row.prediction_count-count_gt) if np.isfinite(count_gt) else np.nan
            segrows.append(dict(method=method,sequence=seq,frame=f,group=rec.group,reference='ST_full_frame',
                reference_frame_count=int(ref_st is not None),gt_seg_exists=int(ref_gt is not None),
                gt_full_dice='NA',gt_coverage=gt_coverage,
                pred_count=int(row.prediction_count),tra_count=count_gt,count_error=error,
                absolute_error=abs(error) if np.isfinite(error) else np.nan,
                postprocessing_ms=float(row.postprocessing_ms),unet_inference_ms=gpu_ms,total_ms=total_ms,**score))
    seg=pd.DataFrame(segrows);safe_csv(seg,out/'segmentation.csv');safe_csv(pd.DataFrame(coverage),out/'reference_coverage.csv')
    safe_csv(pd.DataFrame(overlaps),out/'trace_overlap.csv')
    summaries=[]
    for (method,group,seq),df in seg.groupby(['method','group','sequence']):
        summaries.append(dict(method=method,group=group,sequence=seq,reference='ST_pixel_and_TRA_count',
              n_frames=len(df),n_st=int(df.dice.notna().sum()),n_tra=int(df.tra_count.notna().sum()),
              dice=float(df.dice.mean()),iou=float(df.iou.mean()),
              mae=float(df.absolute_error.mean()),rmse=float(np.sqrt(np.mean(df.count_error**2))),
              bias=float(df.count_error.mean()),exact=float((df.count_error==0).mean()),
              postprocessing_ms=float(df.postprocessing_ms.mean()),
              mean_total_ms=float(df.total_ms.mean())))
    safe_csv(pd.DataFrame(summaries),out/'segmentation_summary.csv')
    (out/'stage2_metadata.json').write_text(json.dumps({'stage1_locked_commit':locked_commit,'stage':'test_evaluation',
           'annotation_warning':'GT/SEG FULL FRAME Dice intentionally NA unless full coverage verified',
           'ST_not_GT':'ST and GT not conflated'},indent=2),encoding='utf-8')
    print('AŞAMA 2 TAMAMLANDI. Bu dosyaları ikinci commit olarak kaydedin.')


def cli():
    ap=argparse.ArgumentParser(description='264309500 final görüntü işleme; iki-aşamalı test koruması')
    ap.add_argument('phase',choices=['inventory','stage1','stage2'])
    ap.add_argument('--dataset',default='Fluo-N2DH-GOWT1')
    ap.add_argument('--unet',default='final/11526')
    ap.add_argument('--out',default='outputs')
    ap.add_argument('--locked-commit',default='')
    args=ap.parse_args()
    if args.phase=='inventory':inventory(args.dataset,args.out)
    elif args.phase=='stage1':
        stage1(args.dataset,args.unet,args.out)
        (Path(args.out)/'unet_location.json').write_text(json.dumps({'path':str(Path(args.unet).resolve())}))
    else:stage2(args.dataset,args.out,args.locked_commit)

if __name__=='__main__':cli()
