import os, sys, numpy as np, pandas as pd, torch, torchvision as tv
from PIL import Image
D=sys.argv[1] if len(sys.argv)>1 else 'data/'; OUT=sys.argv[2] if len(sys.argv)>2 else 'work/'
dev='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
w=tv.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
m=tv.models.mobilenet_v3_large(weights=w); m.classifier=m.classifier[:1]  # 1280-d pre-logit layer (Linear+Hardswish dropped below)
m.classifier=torch.nn.Sequential(m.classifier[0],torch.nn.Hardswish()); m=m.eval().to(dev)
tf=tv.transforms.Compose([tv.transforms.Resize((224,224)),tv.transforms.ToTensor(),tv.transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
def run(paths,name):
    out=np.zeros((len(paths),1280),np.float32); B=64
    with torch.no_grad():
        for i in range(0,len(paths),B):
            x=torch.stack([tf(Image.open(p).convert('RGB')) for p in paths[i:i+B]]).to(dev)
            out[i:i+B]=m(x).float().cpu().numpy()
            if i%1280==0: print(name,i,len(paths),flush=True)
    np.save(OUT+name+'.npy',out)
paw=pd.read_csv(D+'petfinder-pawpularity-score/train.csv')
run([D+f'petfinder-pawpularity-score/train/{i}.jpg' for i in paw.Id],'emb_paw')
ad=pd.read_csv(D+'petfinder-adoption-prediction/train/train.csv')
P=D+'petfinder-adoption-prediction/train_images/'
have=set(os.listdir(P)); ad['img']=[P+f'{p}-1.jpg' if f'{p}-1.jpg' in have else '' for p in ad.PetID]
print('adoption pets with a photo',(ad.img!='').mean())
idx=np.flatnonzero(ad.img!=''); run(list(ad.img.iloc[idx]),'emb_adopt'); np.save(OUT+'emb_adopt_idx.npy',idx)
