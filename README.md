# Days Until Home

**Live demo:** https://mr-s-o-t-a.github.io/days-until-home/ | **Notebook:** https://www.kaggle.com/code/abdulazizmalhammad/days-until-home-models

Sponsor the days a rescue pet waits for a home. Built for the PetFinder.my AI Fur Good hackathon on Kaggle.

A wait-time model predicts how long each pet is likely to wait, and that wait becomes its fundraising goal: a strip of care days donors can sponsor. A photo model scores listing photos, picks the best cover, estimates how many days a better photo would save, and flags photos reused from another listing. Both models run in the browser, so the site is static files with no server and no inference cost.

## What's here

| Path | What it is |
|---|---|
| `site/` | The whole website: plain HTML, CSS and JavaScript. Deployed as is to GitHub Pages. |
| `site/model/` | `photo.onnx` (MobileNetV3 + appeal head, 17 MB), `wait.json` (gradient-boosting trees), the demo pets and label lists. |
| `site/js/wait.js` | Evaluates the exported trees in JavaScript. |
| `site/js/photo.js` | Runs the photo model with onnxruntime-web (copied into `site/vendor/`, MIT licence). |
| `notebook/days-until-home.ipynb` | The full analysis: validation, baselines, error analysis, duplicate-photo threshold, cost model, export. |
| `work/` | The scripts the notebook was built from. |
| `video/` | Scripts that record the demo video, narrated with Kokoro (an AI voice, run locally). |

## Run it locally

```bash
python3 -m http.server 8765 --directory site
```

Then open http://localhost:8765.

## Rebuild the models

Download the competition data into `data/`, then run the notebook. It writes `model/photo.onnx` and `model/wait.json`; copy them into `site/model/`.

## Notes

- Code is under the MIT licence. Photos keep their own licences (see `CREDITS.md`).

- Payments are simulated. In a real deployment the checkout opens the shelter's own payment link, and the shelter receives the money directly.
- The demo pets are made up; their predictions are real model output. Photos are free-licence pictures from Wikimedia Commons, credited in `CREDITS.md` and on the site. No competition data is included in this repository, and the site never contacts PetFinder.my.
