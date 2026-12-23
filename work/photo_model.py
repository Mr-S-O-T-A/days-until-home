import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
D='data/'; W='work/'
paw=pd.read_csv(D+'petfinder-pawpularity-score/train.csv'); y=paw.Pawpularity.values.astype(float)
X=np.load(W+'emb_paw.npy'); F=paw.drop(columns=['Id','Pawpularity']).values
kf=KFold(5,shuffle=True,random_state=0); rmse=lambda a,b: np.sqrt(np.mean((a-b)**2))
res={}
for name,(XX,alpha) in {'mean only':(None,0),'12 composition flags':(F,1.0)}.items():
    p=np.zeros(len(y))
    for tr,te in kf.split(y): p[te]=y[tr].mean() if XX is None else Ridge(alpha).fit(XX[tr],y[tr]).predict(XX[te])
    res[name]=(rmse(p,y),spearmanr(p,y)[0] if XX is not None else 0)
for a in [10,30,100,300]:
    p=np.zeros(len(y))
    for tr,te in kf.split(y): p[te]=Ridge(a).fit(X[tr],y[tr]).predict(X[te])
    res[f'image features, ridge a={a}']=(rmse(p,y),spearmanr(p,y)[0]); 
for k,v in res.items(): print(f'{k:32s} RMSE {v[0]:.2f}  rank r {v[1]:.3f}')
