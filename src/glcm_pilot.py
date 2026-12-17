"""Dört GLCM ayarını geliştirmedeki aynı kare ve çekirdeklerde karşılaştırır.
16/32 seviye × 1/2 piksel uzaklık; yönler 0,45,90,135 derece.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np,pandas as pd
from skimage.measure import regionprops
from final_core import (data_root,image,path_for,classic_mask,postprocess,
                        masked_glcm,safe_csv,SEED)


def pilot(root,unet,out):
    root=data_root(root);unet=Path(unet);out=Path(out)
    split=pd.read_csv(out/'split.csv',dtype={'sequence':str})
    subset=split[(split.group=='development')&(split.frame.isin([43,44,45,46,47,48]))]
    train=split[split.group=='development'];global_min=int(train['min'].min());global_max=int(train['max'].max())
    result=[]
    for _,rec in subset.iterrows():
        s=str(rec.sequence);f=int(rec.frame)
        raw=image(path_for(root,s,f))
        for m in ['A','B']:
            binary=classic_mask(raw) if m=='A' else (image(unet/'binary'/s/f't{f:03}.png')>0)
            lab=postprocess(binary)
            for obj in regionprops(lab):
                y0,x0,y1,x1=obj.bbox;patch=raw[y0:y1,x0:x1]
                for L in [16,32]:
                    for distance in [1,2]:
                        fts=masked_glcm(patch,obj.image,global_min,global_max,L,distance)
                        result.append(dict(method=m,sequence=s,frame=f,object_id=int(obj.label),
                                          levels=L,distance=distance,contrast=fts['contrast'],
                                          homogeneity=fts['homogeneity'],valid=int(np.isfinite(fts['contrast']))))
    df=pd.DataFrame(result);safe_csv(df,out/'glcm_pilot.csv')
    grouped=df.groupby(['method','levels','distance']).agg(n_objects=('valid','size'),valid_objects=('valid','sum'),
       mean_contrast=('contrast','mean'),mean_homogeneity=('homogeneity','mean')).reset_index()
    safe_csv(grouped,out/'glcm_pilot_summary.csv')
    manifest_path=out/'lock_manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        for fname in ['glcm_pilot.csv','glcm_pilot_summary.csv']:
            manifest['sha256'][fname]=hashlib.sha256((out/fname).read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest,indent=2))
    print('GLCM dört ayar tamamlandı. Ana deneylerde ortak ayar L=32, d=1 olarak sabit.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',default='Fluo-N2DH-GOWT1');p.add_argument('--unet',default='final/11526');p.add_argument('--out',default='outputs');a=p.parse_args()
    pilot(a.dataset,a.unet,a.out)
