import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import GroupKFold
from sklearn.metrics import cohen_kappa_score, log_loss
D='data/'; W='work/'
paw=pd.read_csv(D+'petfinder-pawpularity-score/train.csv')
ph=Ridge(1000).fit(np.load(W+'emb_paw.npy'),paw.Pawpularity.values.astype(float))
ad=pd.read_csv(D+'petfinder-adoption-prediction/train/train.csv')
idx=np.load(W+'emb_adopt_idx.npy'); ad['photo_score']=np.nan; ad.loc[ad.index[idx],'photo_score']=ph.predict(np.load(W+'emb_adopt.npy'))
ad['desc_len']=ad.Description.fillna('').str.split().str.len(); ad['has_name']=ad.Name.notna().astype(int)
ad['pure_breed']=((ad.Breed1!=307)&(ad.Breed2==0)).astype(int)
BASE=['Type','Age','Breed1','Gender','Color1','Color2','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','Quantity','Fee','State','VideoAmt','PhotoAmt','desc_len','has_name','pure_breed']
y=ad.AdoptionSpeed.values; g=ad.RescuerID.values; gkf=GroupKFold(5)
def cv(cols):
    P=np.zeros((len(y),5))
    for tr,te in gkf.split(ad,y,g):
        m=HGB(max_iter=300,learning_rate=0.05,max_leaf_nodes=31,l2_regularization=1.0,categorical_features=[c in('Breed1','State','Color1') for c in cols],random_state=0)
        P[te]=m.fit(ad[cols].iloc[tr],y[tr]).predict_proba(ad[cols].iloc[te])
    return P
prior=np.bincount(y)/len(y)
print('class shares',np.round(prior,3))
for name,cols in [('pet details only',BASE),('pet details + photo score',BASE+['photo_score'])]:
    P=cv(cols); ev=P@np.arange(5)
    # QWK uses thresholds on expected class fitted out of fold: simple fixed quantile mapping to the class shares
    cut=np.quantile(ev,np.cumsum(prior)[:-1]); pred=np.digitize(ev,cut)
    print(f'{name:28s} logloss {log_loss(y,P):.4f} (prior {log_loss(y,np.tile(prior,(len(y),1))):.4f})  QWK {cohen_kappa_score(y,pred,weights="quadratic"):.3f}  AUC(long wait) ',end='')
    from sklearn.metrics import roc_auc_score; print(round(roc_auc_score(y==4,P[:,4]),3))
    np.save(W+('oof_full.npy' if 'photo' in name else 'oof_base.npy'),P)
ad[['PetID','RescuerID','AdoptionSpeed','photo_score']].to_csv(W+'adopt_photo_scores.csv',index=False)
