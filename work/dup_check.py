import io, numpy as np, pandas as pd, torch, torchvision as tv
from PIL import Image, ImageEnhance, ImageOps
D='data/'; W='work/'
dev='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
m=tv.models.mobilenet_v3_large(weights=tv.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2); m.classifier=torch.nn.Sequential(m.classifier[0],torch.nn.Hardswish()); m=m.eval().to(dev)
tf=tv.transforms.Compose([tv.transforms.Resize((224,224)),tv.transforms.ToTensor(),tv.transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
def emb(ims):
    with torch.no_grad(): e=m(torch.stack([tf(i) for i in ims]).to(dev)).float().cpu().numpy()
    return e/np.linalg.norm(e,axis=1,keepdims=True)
def jpeg(i,q): b=io.BytesIO(); i.save(b,'JPEG',quality=q); return Image.open(io.BytesIO(b.getvalue())).convert('RGB')
EDITS={'crop 85%':lambda i:i.crop((int(i.width*.075),int(i.height*.075),int(i.width*.925),int(i.height*.925))),
 'resize + JPEG 50':lambda i:jpeg(i.resize((i.width//2,i.height//2)),50),'brighter 25%':lambda i:ImageEnhance.Brightness(i).enhance(1.25),
 'mirror':ImageOps.mirror,'crop + JPEG + brighter':lambda i:ImageEnhance.Brightness(jpeg(i.crop((int(i.width*.1),0,i.width,int(i.height*.9))),60)).enhance(1.15)}
ad=pd.read_csv(D+'petfinder-adoption-prediction/train/train.csv'); idx=np.load(W+'emb_adopt_idx.npy')
rng=np.random.default_rng(0); S=rng.choice(idx,400,replace=False); P=D+'petfinder-adoption-prediction/train_images/'
ims=[Image.open(P+f'{ad.PetID[i]}-1.jpg').convert('RGB') for i in S]; base=emb(ims)
rows=[]
for name,f in EDITS.items():
    e=emb([f(i) for i in ims]); rows.append((name,np.sum(e*base,1)))
# same animal, a different photo (-2): not a reused photo, shouldn't be held
two=[k for k,i in enumerate(S) if ad.PhotoAmt[i]>=2]; e2=emb([Image.open(P+f'{ad.PetID[S[k]]}-2.jpg').convert('RGB') for k in two]); same_pet=np.sum(e2*base[two],1)
E=np.load(W+'emb_adopt.npy'); E=E/np.linalg.norm(E,axis=1,keepdims=True)
# different pets: each of 400 photos against all 14,652 listings, keep its closest other listing (the worst case for a false alarm)
pos={i:k for k,i in enumerate(idx)}; sims=base@E.T
for k,i in enumerate(S): sims[k,pos[i]]=-1
nearest_other=sims.max(1)
print('similarity to the original listing photo (share >= threshold)')
for t in [0.85,0.88,0.90,0.92]:
    print(f'threshold {t}: '+', '.join(f'{n} {np.mean(s>=t):.0%}' for n,s in rows)+f' | same pet, other photo {np.mean(same_pet>=t):.0%} | closest different listing {np.mean(nearest_other>=t):.1%}')
pd.DataFrame({n:s for n,s in rows}).describe().round(3).to_csv(W+'dup_edits.csv'); print(pd.Series(nearest_other).describe().round(3))
print('--- lower thresholds')
for t in [0.70,0.75,0.78,0.80,0.82]:
    print(f'threshold {t}: '+', '.join(f'{n} {np.mean(s>=t):.0%}' for n,s in rows)+f' | same pet, other photo {np.mean(same_pet>=t):.0%} | closest different listing {np.mean(nearest_other>=t):.1%}')
j=sims.argmax(1); hi=np.flatnonzero(nearest_other>=0.80)
same_res=[ad.RescuerID[S[k]]==ad.RescuerID[idx[j[k]]] for k in hi]
print('matches >= 0.80:',len(hi),'same rescuer',sum(same_res),'| similarity',np.round(nearest_other[hi],3))
