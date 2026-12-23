import json, numpy as np, pandas as pd, torch, torchvision as tv
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
exec(open('work/wait_model.py').read().split("y=ad.AdoptionSpeed")[0])
COLS=BASE+['photo_score']; y=ad.AdoptionSpeed.values
m=HGB(max_iter=300,learning_rate=0.05,max_leaf_nodes=31,l2_regularization=1.0,random_state=0).fit(ad[COLS],y)
trees=[]
for it in m._predictors:
    row=[]
    for t in it:
        n=t.nodes; row.append({k:np.nan_to_num(n[k].astype(float) if k in ('value','num_threshold') else n[k],nan=0.0,posinf=1e300,neginf=-1e300).tolist() for k in ['value','feature_idx','num_threshold','missing_go_to_left','left','right','is_leaf']})
    trees.append(row)
json.dump({'cols':COLS,'baseline':m._baseline_prediction.ravel().tolist(),'trees':trees},open('site/model/wait.json','w'),separators=(',',':'))
# test vectors for parity check
T=ad[COLS].sample(200,random_state=1); T.to_json('work/parity_in.json',orient='values',double_precision=15); np.save('work/parity_out.npy',m.predict_proba(T))
# photo model: backbone + ridge head -> one ONNX graph
w=tv.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
net=tv.models.mobilenet_v3_large(weights=w); net.classifier=torch.nn.Sequential(net.classifier[0],torch.nn.Hardswish())
head=torch.nn.Linear(1280,1); head.weight.data=torch.tensor(ph.coef_,dtype=torch.float32)[None]; head.bias.data=torch.tensor([ph.intercept_],dtype=torch.float32)
class Both(torch.nn.Module):
    def __init__(s,a,b): super().__init__(); s.a=a; s.b=b
    def forward(s,x):
        e=s.a(x); return s.b(e), e/torch.linalg.vector_norm(e,dim=1,keepdim=True)
both=Both(net,head).eval()
torch.onnx.export(both,torch.zeros(1,3,224,224),'site/model/photo.onnx',input_names=['image'],output_names=['score','embedding'],opset_version=17,dynamo=False)
print('saved; ridge on',len(ph.coef_),'features')
