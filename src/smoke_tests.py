"""Eğitim yapmadan veri yolları, yöntem ve sınıflandırma yardımcılarını kontrol eder."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from skimage.measure import regionprops
from final_core import (data_root,path_for,image,classic_mask,postprocess,features_one,masked_glcm,
                        safe_metric,rank_features,Centroid,FEATURES,D15,SEED)


def run(root):
    root=data_root(root)
    x=image(path_for(root,'01',43));assert x.shape==(1024,1024)
    labels=postprocess(classic_mask(x));assert labels.shape==x.shape and labels.max()>0
    reg=regionprops(labels)[0]
    feat=features_one(x,reg,0,255)
    assert len(feat)==32 and len(D15)==16 and len(FEATURES)==24
    assert np.isfinite(feat['area'])
    assert np.isfinite(feat['mean'])
    assert np.isfinite(feat['contrast'])
    q=np.zeros((4,4)); mask=np.zeros((4,4),bool);mask[1:3,1:3]=True
    texture=masked_glcm(q,mask,0,1)
    assert abs(texture['contrast'])<1e-8
    s=safe_metric([0,1,0,1],[0,-1,1,1]);assert s['no_decision']==1 and s['coverage']==.75
    data=pd.DataFrame(np.random.default_rng(SEED).normal(size=(20,len(FEATURES))),columns=FEATURES)
    data['class_label']=[0]*10+[1]*10
    ordered,selection=rank_features(data,FEATURES)
    model=Centroid(ordered[:5]).fit(data);dist,pred=model.predict(data)
    assert dist.shape==(20,2) and pred.shape==(20,)
    print('Birim kontrolleri başarılı: 24 öznitelik, D15, sayım, yakın merkez, boş karar.')

if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'Fluo-N2DH-GOWT1')
