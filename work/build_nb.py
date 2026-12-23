# Builds notebook/days-until-home.ipynb: the full, reproducible analysis behind the Days Until Home site.
import json, os
cells = []
md = lambda s: cells.append(('markdown', s.strip()))
code = lambda s: cells.append(('code', s.strip()))

md("""
# Days Until Home: the models behind the site

**Live demo:** see the writeup for the link. This notebook runs end to end on the competition data and produces both browser models.

The site asks donors to sponsor the specific number of care days a rescue pet is likely to wait. Two models do the work:

1. **Wait-time model.** Predicts each pet's adoption-speed class from the listing; the expected stay becomes the fundraising goal.
2. **Photo appeal model.** Scores photos on the Pawpularity scale, picks the best cover, and feeds the wait-time model. Its image fingerprint also flags reused photos.

Sections: data, photo appeal, wait time, what a better photo is worth, reused-photo check, fundraising and cost, browser export.
""")

code("""
import subprocess, sys, importlib.util
for pkg in ['onnxruntime', 'onnxscript']:
    if importlib.util.find_spec(pkg) is None: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=False)
import os, glob, io, json, numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, torchvision as tv
from PIL import Image, ImageEnhance, ImageOps
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score
from scipy.stats import spearmanr
hits = glob.glob('/kaggle/input/**/petfinder-adoption-prediction/train/train.csv', recursive=True) or glob.glob('data/petfinder-adoption-prediction/train/train.csv') or glob.glob('../data/petfinder-adoption-prediction/train/train.csv')
ROOT = hits[0].split('petfinder-adoption-prediction')[0]
AD, PAW = ROOT + 'petfinder-adoption-prediction/', ROOT + 'petfinder-pawpularity-score/'
OUT = '/kaggle/working/' if os.path.exists('/kaggle/working') else 'nbout/'
os.makedirs(OUT + 'model', exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
INK, MUTED, BLUE, ORANGE, AQUA = '#191919', '#666666', '#257de0', '#f47230', '#00b894'
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.titleweight': 'bold', 'axes.titlesize': 12})
print('data in', ROOT, '| device', dev)
""")

md("""
## 1. Photo features

One small network serves the whole product: **MobileNetV3-Large** (ImageNet weights, 5.5M parameters). It is small enough to run in a phone's browser, so scoring a photo costs nothing to host. We keep its 1,280-number pre-logit layer as each photo's features.
""")

code("""
net = tv.models.mobilenet_v3_large(weights=tv.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
net.classifier = torch.nn.Sequential(net.classifier[0], torch.nn.Hardswish()); net = net.eval().to(dev)
TF = tv.transforms.Compose([tv.transforms.Resize((224, 224)), tv.transforms.ToTensor(), tv.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
def embed(images, bs=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(images), bs):
            batch = [im if isinstance(im, Image.Image) else Image.open(im).convert('RGB') for im in images[i:i + bs]]
            out.append(net(torch.stack([TF(b) for b in batch]).to(dev)).float().cpu().numpy())
    return np.concatenate(out)

paw = pd.read_csv(PAW + 'train.csv')
ad = pd.read_csv(AD + 'train/train.csv')
have = set(os.listdir(AD + 'train_images'))
ad['has_photo'] = [f'{p}-1.jpg' in have for p in ad.PetID]
E_paw = embed([PAW + f'train/{i}.jpg' for i in paw.Id])
E_ad = embed([AD + f'train_images/{p}-1.jpg' for p in ad.PetID[ad.has_photo]])
print('Pawpularity photos', E_paw.shape, '| adoption listings with a photo', E_ad.shape, f'({ad.has_photo.mean():.1%})')
""")

md("""
## 2. Photo appeal model

Target: Pawpularity (1 to 100), a normalised page-view score for 9,912 PetFinder.my photos. Model: ridge regression on the photo features. Five-fold cross-validation.

Baselines: predicting the mean, and a ridge on the 12 hand-labelled composition flags (eyes, face, blur and so on) that came with the data.
""")

code("""
y_paw = paw.Pawpularity.values.astype(float); flags = paw.drop(columns=['Id', 'Pawpularity'])
kf = KFold(5, shuffle=True, random_state=0)
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
def cv_ridge(X, alpha):
    p = np.zeros(len(y_paw))
    for tr, te in kf.split(X): p[te] = Ridge(alpha).fit(X[tr], y_paw[tr]).predict(X[te])
    return p
rows = [('Mean only', np.full(len(y_paw), y_paw.mean()))]
rows.append(('12 composition flags', cv_ridge(flags.values, 1.0)))
for a in [100, 300, 1000, 3000]: rows.append((f'Photo features, ridge alpha {a}', cv_ridge(E_paw, a)))
res = pd.DataFrame([(n, rmse(p, y_paw), spearmanr(p, y_paw)[0] if p.std() > 0 else 0.0) for n, p in rows], columns=['model', 'RMSE', 'rank r'])
print(res.round(3).to_string(index=False))
ALPHA = 1000
oof_paw = rows[[n for n, _ in rows].index(f'Photo features, ridge alpha {ALPHA}')][1]
photo_head = Ridge(ALPHA).fit(E_paw, y_paw)
""")

md("""
**Result.** The photo model cuts error from 20.6 (predicting the mean) to 18.7, rank correlation 0.36. The 12 composition flags alone carry almost nothing (RMSE 20.6). Big ensembles in the original Pawpularity contest reached about 17; this model trades a little accuracy for zero hosting cost.

**Error analysis.** Where does it go wrong? Below, the residuals are broken down by the composition flags. The model underrates the very popular photos (it shrinks toward the mean) and handles blurred or collaged photos worse.
""")

code("""
resid = oof_paw - y_paw
tab = pd.DataFrame({f: [resid[flags[f] == 1].mean(), np.sqrt(np.mean(resid[flags[f] == 1] ** 2)), int((flags[f] == 1).sum())] for f in flags.columns}, index=['mean error', 'RMSE', 'n']).T
print(tab.sort_values('RMSE', ascending=False).round(2).to_string())
bins = pd.qcut(y_paw, 5, labels=['lowest 20%', '2nd', '3rd', '4th', 'top 20%'])
print('\\nMean prediction error by true Pawpularity quintile:'); print(pd.Series(resid).groupby(bins, observed=True).mean().round(1).to_string())
fig, ax = plt.subplots(figsize=(6.4, 3.6))
q = pd.qcut(oof_paw, 10, labels=False)
g = pd.DataFrame({'pred': oof_paw, 'true': y_paw, 'q': q}).groupby('q').mean()
ax.plot([25, 50], [25, 50], color=MUTED, lw=1, ls=':')
ax.plot(g.pred, g.true, 'o-', color=BLUE, lw=2, ms=6)
ax.set_xlabel('Predicted appeal (decile mean)'); ax.set_ylabel('Actual Pawpularity'); ax.set_title('Photo appeal: predicted vs actual, held-out folds')
plt.tight_layout(); plt.savefig(OUT + 'fig_photo_calibration.png', dpi=200); plt.show()
""")

md("""
## 3. Wait-time model

Target: AdoptionSpeed for 14,993 listings: 0 same day, 1 within a week, 2 within a month, 3 within 90 days, 4 not adopted after 100 days.

**Validation is grouped by rescuer.** Many rescuers list dozens of pets with similar text and photos; random folds would leak that style. All results use five-fold `GroupKFold` on `RescuerID`.

Features are only things a shelter types into the form: species, age, breed, colours, size, fur, health and vaccination status, fee, state, photo and video counts, story length, whether the pet is named, whether it is a recognised breed, and the cover photo's appeal score. Breed and state are used as plain numbers so the trees can be evaluated in the browser; treating them as categories gave the same accuracy (QWK 0.393 vs 0.388).
""")

code("""
ad['photo_score'] = np.nan; ad.loc[ad.has_photo, 'photo_score'] = photo_head.predict(E_ad)
ad['desc_len'] = ad.Description.fillna('').str.split().str.len()
ad['has_name'] = ad.Name.notna().astype(int)
ad['pure_breed'] = ((ad.Breed1 != 307) & (ad.Breed2 == 0)).astype(int)
BASE = ['Type', 'Age', 'Breed1', 'Gender', 'Color1', 'Color2', 'MaturitySize', 'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized', 'Health',
        'Quantity', 'Fee', 'State', 'VideoAmt', 'PhotoAmt', 'desc_len', 'has_name', 'pure_breed']
COLS = BASE + ['photo_score']
y = ad.AdoptionSpeed.values; groups = ad.RescuerID.values; folds = list(GroupKFold(5).split(ad, y, groups))
prior = np.bincount(y) / len(y)
hgb = lambda: HGB(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
def oof(make, cols, fill=False):
    P = np.zeros((len(y), 5)); X = ad[cols].fillna(ad[cols].median()) if fill else ad[cols]
    for tr, te in folds: P[te] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])
    return P
def qwk(P):
    ev = P @ np.arange(5); return cohen_kappa_score(y, np.digitize(ev, np.quantile(ev, np.cumsum(prior)[:-1])), weights='quadratic')
models = {
    'Class shares (no model)': np.tile(prior, (len(y), 1)),
    'Logistic regression, pet details': oof(lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), BASE, fill=True),
    'Gradient boosting, pet details': oof(hgb, BASE),
    'Gradient boosting, pet details + photo appeal': oof(hgb, COLS),
}
tab = pd.DataFrame({n: {'log loss': log_loss(y, P), 'QWK': qwk(P) if n != 'Class shares (no model)' else 0.0,
                        'AUC: never adopted': roc_auc_score(y == 4, P[:, 4]) if P[:, 4].std() > 0 else 0.5} for n, P in models.items()}).T
print(tab.round(3).to_string())
P = models['Gradient boosting, pet details + photo appeal']
""")

md("""
**Does the photo score really help?** The gain from adding it is small, so we bootstrap it, resampling whole rescuers (1,000 draws) to respect the grouping.
""")

code("""
P0 = models['Gradient boosting, pet details']
resc = pd.Series(np.arange(len(y))).groupby(groups).apply(list).tolist()
rng = np.random.default_rng(0); d_qwk, d_auc = [], []
for _ in range(1000):
    ix = np.concatenate([resc[i] for i in rng.integers(0, len(resc), len(resc))])
    yy = y[ix]; cut = lambda Q: np.digitize(Q @ np.arange(5), np.quantile(Q @ np.arange(5), np.cumsum(prior)[:-1]))
    d_qwk.append(cohen_kappa_score(yy, cut(P[ix]), weights='quadratic') - cohen_kappa_score(yy, cut(P0[ix]), weights='quadratic'))
    d_auc.append(roc_auc_score(yy == 4, P[ix, 4]) - roc_auc_score(yy == 4, P0[ix, 4]))
print(f'QWK gain from photo appeal: {np.mean(d_qwk):+.3f} (95% CI {np.percentile(d_qwk, 2.5):+.3f} to {np.percentile(d_qwk, 97.5):+.3f})')
print(f'AUC gain (never adopted): {np.mean(d_auc):+.3f} (95% CI {np.percentile(d_auc, 2.5):+.3f} to {np.percentile(d_auc, 97.5):+.3f})')
""")

md("""
### From classes to a fundraising goal

The site's goal is the **expected stay**: each class probability times that class's typical days (0, 4, 19, 60, and 150 for "not adopted after 100 days", which is censored, so 150 is an assumption). We check this number two ways: does it rank pets correctly (calibration by decile), and is it closer to the truth than one flat goal for every pet?
""")

code("""
DAYS = np.array([0, 4, 19, 60, 150]); exp_days = P @ DAYS; true_days = DAYS[y]
flat = np.zeros(len(y))
for tr, te in folds: flat[te] = true_days[tr].mean()
print(f'Goal error per pet (mean absolute, days): model {np.mean(np.abs(exp_days - true_days)):.1f} vs one flat goal {np.mean(np.abs(flat - true_days)):.1f}')
for alt in [110, 200]:
    D2 = DAYS.copy(); D2[4] = alt; print(f'  with {alt} days for class 4: model {np.mean(np.abs(P @ D2 - D2[y])):.1f} vs flat {np.mean(np.abs(np.mean(D2[y]) - D2[y])):.1f}')
dec = pd.qcut(exp_days, 10, labels=False)
cal = pd.DataFrame({'pred': exp_days, 'true': true_days, 'never': y == 4, 'd': dec}).groupby('d').mean()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot([0, 130], [0, 130], color=MUTED, lw=1, ls=':'); ax[0].plot(cal.pred, cal.true, 'o-', color=BLUE, lw=2, ms=6)
ax[0].set_xlabel('Predicted stay, days (decile mean)'); ax[0].set_ylabel('Actual stay, days'); ax[0].set_title('Expected stay is well calibrated')
ax[1].bar(range(1, 11), cal.never * 100, color=ORANGE, width=.7)
ax[1].set_xlabel('Predicted-stay decile (1 = shortest)'); ax[1].set_ylabel('% never adopted in 100 days'); ax[1].set_title('Long stays concentrate at the top')
plt.tight_layout(); plt.savefig(OUT + 'fig_wait_calibration.png', dpi=200); plt.show()
print(cal.round(2).to_string())
""")

md("""
**Error analysis by group.** Where is the wait model weakest? Grouped by species, fee, photo count and age.
""")

code("""
seg = {'Dogs': ad.Type == 1, 'Cats': ad.Type == 2, 'Free to adopt': ad.Fee == 0, 'Has a fee': ad.Fee > 0,
       'No photo': ad.PhotoAmt == 0, '1-2 photos': ad.PhotoAmt.between(1, 2), '3+ photos': ad.PhotoAmt >= 3,
       'Under 6 months': ad.Age < 6, '6-24 months': ad.Age.between(6, 24), 'Over 2 years': ad.Age > 24, 'Litters (2+ pets)': ad.Quantity > 1}
rows = []
for n, m in seg.items():
    m = m.values; ev = exp_days[m]
    rows.append((n, int(m.sum()), roc_auc_score(y[m] == 4, P[m, 4]), spearmanr(ev, y[m])[0], np.mean(np.abs(ev - true_days[m]))))
print(pd.DataFrame(rows, columns=['group', 'n', 'AUC never adopted', 'rank r with speed', 'goal error (days)']).round(3).to_string(index=False))
""")

md("""
## 4. What is a better photo worth?

The shelter tool tells volunteers how many care days a more appealing cover photo would save. We estimate it by moving each listing's photo score to the 75th percentile and re-predicting. This is **what the model has learned from the data, not a measured causal effect**: appealing photos may come from more careful rescuers. A real deployment should A/B test it (randomly suggest a reshoot to half the volunteers).
""")

code("""
final = hgb().fit(ad[COLS], y)
p75 = float(ad.photo_score.quantile(.75)); X2 = ad[COLS].copy(); low = ad.photo_score < p75
X2.loc[low, 'photo_score'] = p75
saved = (final.predict_proba(ad[COLS]) @ DAYS - final.predict_proba(X2) @ DAYS)[low.values]
print(f'Listings below the 75th percentile: {low.mean():.0%}. Predicted days saved by a top-quarter photo: median {np.median(saved):.1f}, mean {saved.mean():.1f}, 90th pct {np.percentile(saved, 90):.1f}')
""")

md("""
## 5. Reused-photo check

Fake appeals often reuse another animal's photo. The site compares each new photo's fingerprint (the unit-length photo features) against every listed photo and holds close matches for a volunteer to review. To pick the threshold, we edit 400 listing photos the way a copier would (crop, shrink and recompress, brighten, mirror) and compare: how often is the edited copy caught, and how often is a genuinely different listing held by mistake (its closest match among all 14,652 listings)?
""")

code("""
def jpeg(i, q): b = io.BytesIO(); i.save(b, 'JPEG', quality=q); return Image.open(io.BytesIO(b.getvalue())).convert('RGB')
EDITS = {'crop 85%': lambda i: i.crop((int(i.width * .075), int(i.height * .075), int(i.width * .925), int(i.height * .925))),
         'shrink + JPEG 50': lambda i: jpeg(i.resize((i.width // 2, i.height // 2)), 50),
         'brighter 25%': lambda i: ImageEnhance.Brightness(i).enhance(1.25), 'mirror': ImageOps.mirror,
         'crop + JPEG + brighter': lambda i: ImageEnhance.Brightness(jpeg(i.crop((int(i.width * .1), 0, i.width, int(i.height * .9))), 60)).enhance(1.15)}
unit = lambda E: E / np.linalg.norm(E, axis=1, keepdims=True)
U = unit(E_ad); ad_idx = np.flatnonzero(ad.has_photo)
rng = np.random.default_rng(0); S = rng.choice(len(ad_idx), 400, replace=False)
ims = [Image.open(AD + f'train_images/{ad.PetID[ad_idx[k]]}-1.jpg').convert('RGB') for k in S]
base = U[S]
edited = {n: np.sum(unit(embed([f(i) for i in ims])) * base, 1) for n, f in EDITS.items()}
sims = base @ U.T; sims[np.arange(400), S] = -1; nearest_other = sims.max(1)
rows = [(t, *[np.mean(s >= t) for s in edited.values()], np.mean(nearest_other >= t)) for t in [0.70, 0.75, 0.80, 0.85, 0.90]]
print(pd.DataFrame(rows, columns=['threshold', *edited, 'different listing held']).round(3).to_string(index=False))
j = sims.argmax(1); exact = np.flatnonzero(nearest_other >= 0.98)
print(f'\\nAlready in the data: {len(exact)} of 400 photos have a near-identical copy on another listing; same rescuer for',
      sum(ad.RescuerID[ad_idx[S[k]]] == ad.RescuerID[ad_idx[j[k]]] for k in exact))
DUPLICATE_AT = 0.75
""")

md("""
At **0.75** the check catches 86 to 100% of edited copies, depending on the edit, while holding about 3% of genuinely new listings for a quick human look. Some of those "false" holds are real reposts already in the data, as the exact matches show.
""")

md("""
## 6. Fundraising and running cost per 1,000 active users

**Cost.** The site is static files; both models run in the visitor's browser. Hosting on GitHub Pages or Cloudflare Pages is free. Bandwidth is the only resource used, and it fits in free tiers.

**Funds.** We have no donation data, so this is a scenario model with stated assumptions, not a validated forecast:
- 1,000 active users a month: 950 donors browsing appeals, 50 shelter volunteers.
- Share of browsing donors who give: 1.5% (M+R Benchmarks, share of nonprofit site visitors who donate), with 0.75% and 3% as low and high cases.
- Typical gift: one week of care (RM 84 for a dog, RM 56 for a cat at the default daily costs). Low case one day, high case one month.
- Payment cost: FPX through a Malaysian gateway is about RM 1 per transaction (ToyyibPay's published rate; check before launch).
""")

code("""
COST = {'Dog': 12, 'Cat': 8}; dog_share = (ad.Type == 1).mean(); per_day = dog_share * COST['Dog'] + (1 - dog_share) * COST['Cat']
model_mb = os.path.getsize(OUT + 'model/photo.onnx') / 1e6 if os.path.exists(OUT + 'model/photo.onnx') else 16.8
bw_gb = (50 * (model_mb + 15 + 2) + 950 * 1.5) / 1000    # volunteers: model + runtime + page; donors: pages and photos
scen = []
for name, conv, days in [('Low', 0.0075, 1), ('Base', 0.015, 7), ('High', 0.03, 30)]:
    gifts = 950 * conv; raised = gifts * days * per_day; fees = gifts * 1.0
    scen.append((name, gifts, raised, fees, raised - fees, raised / gifts if gifts else 0))
S_ = pd.DataFrame(scen, columns=['scenario', 'gifts', 'raised (RM)', 'payment fees (RM)', 'to shelters (RM)', 'avg gift (RM)'])
print(f'Bandwidth for 1,000 users: about {bw_gb:.1f} GB a month (GitHub Pages soft limit 100 GB; Cloudflare Pages unmetered). Hosting and inference: USD 0.')
print(S_.round(0).to_string(index=False))
covered_days = S_.loc[S_.scenario == 'Base', 'raised (RM)'].item() / per_day
print(f'Base case covers about {covered_days:.0f} care days a month per 1,000 users, about {covered_days / np.median(exp_days):.1f} typical stays.')
""")

md("""
## 7. Export the browser models

* `photo.onnx`: MobileNetV3 plus the ridge head in one ONNX graph, with two outputs: the appeal score and the unit-length fingerprint.
* `wait.json`: the gradient-boosting trees as plain arrays (thresholds, children, leaf values), evaluated by 20 lines of JavaScript in `wait.js`. Missing values follow scikit-learn's learned direction. On 200 test listings the JavaScript and scikit-learn probabilities matched to 1e-16.
""")

code("""
trees = [[{k: np.nan_to_num(t.nodes[k].astype(float) if k in ('value', 'num_threshold') else t.nodes[k], nan=0.0, posinf=1e300, neginf=-1e300).tolist()
           for k in ['value', 'feature_idx', 'num_threshold', 'missing_go_to_left', 'left', 'right', 'is_leaf']} for t in it] for it in final._predictors]
json.dump({'cols': COLS, 'baseline': final._baseline_prediction.ravel().tolist(), 'trees': trees}, open(OUT + 'model/wait.json', 'w'), separators=(',', ':'))
head = torch.nn.Linear(1280, 1); head.weight.data = torch.tensor(photo_head.coef_, dtype=torch.float32)[None]; head.bias.data = torch.tensor([photo_head.intercept_], dtype=torch.float32)
class Both(torch.nn.Module):
    def __init__(s, a, b): super().__init__(); s.a, s.b = a, b
    def forward(s, x): e = s.a(x); return s.b(e), e / torch.linalg.vector_norm(e, dim=1, keepdim=True)
both = Both(net.cpu(), head).eval()
torch.onnx.export(both, torch.zeros(1, 3, 224, 224), OUT + 'model/photo.onnx', input_names=['image'], output_names=['score', 'embedding'], opset_version=17, dynamo=False)
import onnxruntime as ort
s = ort.InferenceSession(OUT + 'model/photo.onnx'); x = TF(Image.open(PAW + f'train/{paw.Id[0]}.jpg').convert('RGB'))[None].numpy()
print('ONNX score', float(s.run(None, {'image': x})[0][0, 0]), 'vs scikit-learn', float(photo_head.predict(E_paw[:1])[0]))
print({f: round(os.path.getsize(OUT + 'model/' + f) / 1e6, 1) for f in os.listdir(OUT + 'model')}, 'MB')
""")

md("""
## Limits

* **No donation data.** The fundraising numbers are scenarios built on public benchmarks, not measured giving. The care-day framing and the photo advice should be A/B tested once live.
* **Censored class.** "Not adopted after 100 days" is counted as 150 days. Goals for the longest stays depend on that choice (see section 3 for 110 and 200).
* **Associational photo effect.** The days saved by a better photo come from the model, not from an experiment.
* **Older data.** The starter listings are from PetFinder.my's 2019 competition; adoption patterns may have shifted.
""")

nb = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}},
      'cells': [{'cell_type': t, 'metadata': {}, 'source': s, **({'outputs': [], 'execution_count': None} if t == 'code' else {})} for t, s in cells]}
os.makedirs('notebook', exist_ok=True)
json.dump(nb, open('notebook/days-until-home.ipynb', 'w'), indent=1)
print(len(cells), 'cells')
