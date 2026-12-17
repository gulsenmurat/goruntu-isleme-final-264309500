"""Zorunlu üç kontrol: kör görsel tahmin, D07 ön işleme ve sınır hatası.

Görsel tahmini öğrenci bizzat işaretler. Test GT/TRA yalnızca ikinci aşamada açılır.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import cv2
from skimage.measure import regionprops
from skimage import exposure
from PIL import Image
from final_core import (data_root,image,path_for,postprocess,classic_mask,features_one,FEATURES,Centroid,
                        safe_csv,rank_features,masked_glcm,SEED,split_of,safe_metric,segmentation_metrics)


def blind_exercise(root,out):
    """Gerçek sınıf bilgisi resim adında gösterilmez; yanıt dosyasına otomatik yazılmaz."""
    root=data_root(root);out=Path(out); qdir=out/'visual_quiz';qdir.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(SEED)
    keys=[(s,int(i)) for s in ['01','02'] for i in rng.choice(list(range(22,38)),size=5,replace=False)]
    rng.shuffle(keys)
    records=[];secret=[]
    for ix,(s,f) in enumerate(keys,1):
        name=f'Goruntu_{ix:02}.png'
        raw=image(path_for(root,s,f));
        Image.fromarray(raw).save(qdir/name)
        records.append(dict(display_name=name,your_prediction='',notes=''))
        secret.append(dict(display_name=name,sequence=s,frame=f,actual_class=int(s=='02')))
    safe_csv(pd.DataFrame(records),out/'visual_manual_answers.csv')
    safe_csv(pd.DataFrame(secret),out/'visual_quiz_answer_key_PRIVATE.csv')
    (out/'VISUAL_QUIZ_README.txt').write_text(
        'ÖNCE 10 görüntüye kendiniz bakın, yanıtları visual_manual_answers.csv içine 0 veya 1 olarak kaydedin.\n'
        '0=Sekans 01, 1=Sekans 02. Yanıtlarınızı kaydetmeden PRIVATE cevap anahtarını AÇMAYIN.\n'
        'Geliştirme örneği olarak 01/t043 ve 02/t043 görüntülerini etiketleriyle inceleyebilirsiniz.\n'
        'PNG ham mikroskop görüntülerini GitHub üzerinde paylaşmayın.\n',encoding='utf-8')
    print('Kör görsel deneme hazır. Kişisel tahmini kullanıcı doldurmalı.')


def evaluate_blind(out):
    out=Path(out);a=pd.read_csv(out/'visual_manual_answers.csv');key=pd.read_csv(out/'visual_quiz_answer_key_PRIVATE.csv')
    if a.your_prediction.isna().any():raise RuntimeError('Önce 10 görsel için 0/1 tahminlerini doldurun.')
    r=a.merge(key,on='display_name',validate='one_to_one')
    r['correct']=(r.your_prediction.astype(int)==r.actual_class.astype(int))
    safe_csv(r,out/'visual_personal_results_PRIVATE.csv')
    print('Kişisel doğruluk',r.correct.mean(),'— algoritma sonucuyla kıyaslamak için stage1 D12 dosyasına bakın.')


def normalize_frame(x,mode):
    x=x.astype(np.float32)
    m,M=float(x.min()),float(x.max());norm=(x-m)/max(M-m,1e-12) if M>m else np.zeros_like(x,dtype=np.float32)
    if mode=='minmax':return norm
    if mode=='clahe':
        byte=np.rint(norm*255).astype('uint8')
        return cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(byte).astype(np.float32)/255
    raise ValueError(mode)


def preprocessing_control_stage1(root,unet,out):
    """A/B maskeleri sabit; ham D07 esas çalışma, iki yeni sürüm oluşturulur."""
    root=data_root(root);unet=Path(unet);out=Path(out)
    split=pd.read_csv(out/'split.csv',dtype={'sequence':str});original=pd.read_csv(out/'cells.csv',dtype={'sequence':str})
    result=[];summary=[]
    for variant in ['minmax','clahe']:
        feature_rows=[]
        for _,r in split[split.group!='buffer'].iterrows():
            seq=str(r.sequence);f=int(r.frame);fid=f'{seq}-t{f:03}'
            print(f'Ön işleme: {variant}, {seq} t{f:03}', flush=True)
            raw=image(path_for(root,seq,f))
            xp=normalize_frame(raw,variant)
            for method in ['A','B']:
                mask=(classic_mask(raw) if method=='A' else (image(unet/'binary'/seq/f't{f:03}.png')>0))
                lab=postprocess(mask)
                for region in regionprops(lab):
                    vals=features_one(xp,region,0,1)
                    feature_rows.append(dict(method=method,sequence=seq,frame=f,frame_id=fid,group=r.group,
                        class_label=int(seq=='02'),cell_id=f'{method}-{seq}-t{f:03}-c{int(region.label):04}',**vals))
        feat=pd.DataFrame(feature_rows)
        for method in ['A','B']:
            own=feat[feat.method==method]
            cl=Centroid(FEATURES).fit(own[own.group=='development'])
            for grp in ['validation','test']:
                part=own[own.group==grp];d,pred=cl.predict(part)
                for i,(_,r) in enumerate(part.iterrows()):
                    result.append(dict(method=method,variant=variant,group=grp,frame_id=r.frame_id,
                          cell_id=r.cell_id,actual_class=int(r.class_label),predicted_class=int(pred[i]),
                          distance0=float(d[i,0]),distance1=float(d[i,1])))
    tab=pd.DataFrame(result);safe_csv(tab,out/'controls_preprocessing_predictions_locked.csv')
    # Kilit manifesti güncelle: yeni dosya henüz ilk commit öncesi hazırlandı.
    manifest=json.loads((out/'lock_manifest.json').read_text())
    import hashlib
    fname='controls_preprocessing_predictions_locked.csv'
    manifest['sha256'][fname]=hashlib.sha256((out/fname).read_bytes()).hexdigest()
    (out/'lock_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('D07 ham/minmax/CLAHE kontrol tahminleri kaydedildi. Test metrikleri hesaplanmadı.')


def preprocessing_control_stage2(out):
    out=Path(out);p=pd.read_csv(out/'controls_preprocessing_predictions_locked.csv')
    rows=[]
    for (m,v,g),df in p.groupby(['method','variant','group']):
        rows.append(dict(method=m,variant=v,group=g,**safe_metric(df.actual_class,df.predicted_class)))
    # Ham D07 çıktısı stage1 kilit tahminlerinden (tekrar hesaplanmaz).
    orig=pd.read_csv(out/'predictions_locked.csv')
    for (m,g),df in orig[orig.experiment=='D07'].groupby(['method','group']):
        rows.append(dict(method=m,variant='raw',group=g,**safe_metric(df.actual_class,df.predicted_class)))
    safe_csv(pd.DataFrame(rows),out/'controls_preprocessing_metrics.csv')


def match_to_gt(ref,labels):
    """IoU>=0.5; en yüksek IoU ile tekil GT↔tahmin eşleştirmesi."""
    valid=(ref>0)&(labels>0)
    ref_counts=np.bincount(ref.ravel().astype(int));pred_counts=np.bincount(labels.ravel().astype(int))
    gtids,prids=np.unique(ref[valid],return_inverse=False),np.unique(labels[valid])
    pairs=np.column_stack([ref[valid],labels[valid]]).astype(int)
    if not len(pairs):return {},0
    paircounts=pd.DataFrame(pairs,columns=['gt','pred']).value_counts().reset_index(name='intersection')
    proposals=[]
    for _,r in paircounts.iterrows():
        a=int(r['gt']);b=int(r['pred']);inter=int(r['intersection'])
        iou=inter/max(1,int(ref_counts[a])+int(pred_counts[b])-inter)
        if iou>=.5:proposals.append((iou,a,b))
    used_gt=set();used_pred=set();matching={}
    for val,a,b in sorted(proposals,reverse=True):
        if a not in used_gt and b not in used_pred:
            matching[a]=(b,val);used_gt.add(a);used_pred.add(b)
    return matching,len(np.unique(ref))-1


def boundary_analysis_stage2(root,unet,out):
    root=data_root(root);unet=Path(unet);out=Path(out)
    split=pd.read_csv(out/'split.csv',dtype={'sequence':str})
    rows=[]; missing=[]
    for _,frow in split[(split.group!='buffer')&(split.gt_exists==1)].iterrows():
        s=str(frow.sequence);f=int(frow.frame)
        # Yalnızca mevcut GT/SEG anotasyonları; eksik alan arka plan kabul edilmez.
        raw=image(path_for(root,s,f));gt=image(path_for(root,s,f,'GT'))
        a=postprocess(classic_mask(raw));b=postprocess(image(unet/'binary'/s/f't{f:03}.png')>0)
        ma,ng=match_to_gt(gt,a);mb,_=match_to_gt(gt,b)
        agree=set(ma)&set(mb)
        missing.append(dict(sequence=s,frame=f,gt_objects=ng,matched_A=len(ma),matched_B=len(mb),matched_both=len(agree),
             gt_annotation_coverage='partial_possible'))
        gprops={r.label:r for r in regionprops(gt)}
        aprops={r.label:r for r in regionprops(a)};bprops={r.label:r for r in regionprops(b)}
        lo,hi=float(raw.min()),float(raw.max())
        for gt_id in agree:
            gtfeatures=features_one(raw,gprops[gt_id],lo,hi)
            for method,propm,reg in [('A',ma,aprops),('B',mb,bprops)]:
                predid,iou=propm[gt_id]
                feats=features_one(raw,reg[predid],lo,hi)
                for key in ['area','perimeter','circularity','mean','contrast','entropy']:
                    rows.append(dict(method=method,sequence=s,frame=f,group=frow.group,
                        reference_id=gt_id,predicted_id=predid,iou=iou,feature=key,
                        absolute_difference=abs(feats[key]-gtfeatures[key]),gt_coverage='partial_possible'))
    if rows:safe_csv(pd.DataFrame(rows),out/'controls_boundary_error.csv')
    safe_csv(pd.DataFrame(missing),out/'controls_gt_matches.csv')


def cli():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['blind','blind-score','preproc-stage1','preproc-stage2','boundary-stage2'])
    p.add_argument('--dataset',default='Fluo-N2DH-GOWT1');p.add_argument('--unet',default='final/11526');p.add_argument('--out',default='outputs')
    a=p.parse_args()
    if a.mode=='blind':blind_exercise(a.dataset,a.out)
    if a.mode=='blind-score':evaluate_blind(a.out)
    if a.mode=='preproc-stage1':preprocessing_control_stage1(a.dataset,a.unet,a.out)
    if a.mode=='preproc-stage2':preprocessing_control_stage2(a.out)
    if a.mode=='boundary-stage2':boundary_analysis_stage2(a.dataset,a.unet,a.out)

if __name__=='__main__':cli()
