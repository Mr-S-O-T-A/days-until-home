# Days Until Home: sponsor the days a rescue pet waits

**Live demo:** https://mr-s-o-t-a.github.io/days-until-home/ · **Code:** https://github.com/Mr-S-O-T-A/days-until-home · **Notebook:** https://www.kaggle.com/code/abdulazizmalhammad/days-until-home-models · **Video:** https://youtu.be/a85twuqazzA

## The problem

A lonely "Donate" button asks for nothing in particular. Yet every rescue animal has a concrete, predictable cost: each day it waits for a home, the shelter pays for food and care. Some pets wait for months, and those are the animals that need donors most.

**Days Until Home** turns that wait into the appeal. A model predicts how long each pet is likely to wait. Its fundraising page shows that wait as a strip of care days, and donors sponsor days ("one week of Kuih's care, RM 84"). A second model scores photos, picks the best cover and tells volunteers how many days a better photo would save. Both models run in the visitor's browser, so the system costs nothing to host.

## What the system does

**For donors.** A list of pets sorted by need, each with its strip of care days. A pet's page explains its goal: the chance of each outcome, from same-day adoption to still waiting after 100 days, and the expected stay times the daily cost. Donors sponsor a day, a week, a month or any number of days they choose. Funded days fill in yellow.

**For shelters and rescuers.** An "Add a pet" form with the fields PetFinder.my already collects. As the volunteer types, the page shows:

- the predicted wait and the fundraising goal;
- an appeal score for every photo, with the best one marked as the cover;
- how many days, and ringgit, a top-quarter photo would save, with advice on taking one;
- a warning if a photo is already used on another listing.

Nothing is uploaded: photos are scored on the volunteer's own device.

**As a PetFinder.my add-on.** The care-day strip and the "why this goal" panel are self-contained components PetFinder.my could place on its own pet pages.

## The data science

The notebook runs end to end on the competition data. All results below are on held-out data.

### Photo appeal model

Pawpularity (9,912 photos) is the target. Features come from **MobileNetV3-Large**, a 5.5M-parameter ImageNet network small enough for a phone's browser; a ridge regression sits on top. Five-fold cross-validation:

| Model | RMSE | Rank correlation |
|---|---|---|
| Predict the mean | 20.59 | 0 |
| 12 hand-labelled composition flags | 20.59 | 0.02 |
| **Photo features + ridge** | **18.72** | **0.36** |

Big ensembles in the original contest reached about 17, at far higher cost. **Error analysis:** the model shrinks toward the mean, underrating the most popular fifth of photos by 27 points on average. That suits its job: ranking a volunteer's own photos.

### Wait-time model

AdoptionSpeed for 14,993 listings is the target. Many rescuers post dozens of near-identical listings, so **every fold keeps each rescuer's listings together** (`GroupKFold` on `RescuerID`). The features are only what a shelter types, plus the cover photo's appeal score.

| Model | Log loss | QWK | AUC: never adopted |
|---|---|---|---|
| Class shares (no model) | 1.465 | 0 | 0.50 |
| Logistic regression | 1.422 | 0.23 | 0.66 |
| Gradient boosting | 1.376 | 0.37 | 0.75 |
| **Gradient boosting + photo appeal** | **1.361** | **0.39** | **0.76** |

**The photo score really helps.** Resampling whole rescuers 1,000 times gives a QWK gain of +0.021 (95% CI +0.011 to +0.031) and an AUC gain of +0.010 (+0.006 to +0.015).

**From classes to a goal.** The expected stay is each class's probability times its typical days: 0, 4, 19, 60, and 150 for "not adopted after 100 days". Checks:

- **Calibration.** By decile of predicted stay, predicted and actual stays agree within about 3 days, from 27 days up to 113.
- **Accuracy.** Per pet, the model's goal is off by 44.5 days on average, against 49.9 for one flat goal for every pet. It ranks the same way when the censored class is set to 110 or 200 days.
- **Where it is weakest.** Listings without a photo (AUC 0.63) and pets aged 6 to 24 months.

**What a better photo is worth.** Moving a below-par photo to the 75th percentile of appeal shortens the predicted stay by a median of 9.9 days. This is learned from data, not a measured causal effect: careful rescuers may take better photos. The site suggests a reshoot, and an A/B test is the natural next step.

### Reused-photo check

Fake appeals often reuse another animal's photo. Each photo's network features, scaled to unit length, act as a fingerprint. To choose the threshold, we edited 400 listing photos the way a copier would and compared each one with the whole collection. At similarity 0.75 the check catches:

| Edit | Caught |
|---|---|
| Crop | 100% |
| Brighten | 100% |
| Mirror | 100% |
| Crop + recompress + brighten | 99.5% |
| Shrink + recompress | 86% |

It holds 3.2% of genuinely different listings for review, and some of those are real: 5 of the 400 photos already had a near-identical copy on another listing in the data.

### Running in the browser

The photo model ships as one 17 MB ONNX graph with two outputs, the score and the fingerprint, run with onnxruntime-web. The wait model is exported as plain tree arrays, about 1 MB, and evaluated by 20 lines of JavaScript.

On 200 listings, the JavaScript and scikit-learn probabilities match to 1e-16. ONNX scores match PyTorch exactly. In the browser, a scored photo differs by under 1 point, only because the page scales images with the browser's own resizing.

## Who pays, and how money reaches shelters

- **Donors pay the shelter or rescuer directly.** The checkout button opens the shelter's own payment link (FPX, DuitNow QR or card through a Malaysian gateway such as ToyyibPay). The platform never holds money. Sponsors are told up front that days left over when a pet is adopted go to the shelter's general care fund.
- **PetFinder.my** can host the components on its pet pages and add an optional tip at checkout to fund its own operations.
- **Simulated in this demo:** the payment provider and its confirmation webhook. The checkout collects no card details, and "Pay (simulated)" waits briefly, then confirms.
- **Made up in this demo:** the 24 starter pets. Their predictions are real model output, and their photos are free-licence pictures from Wikimedia Commons.
- **Real in this demo:** both models, the duplicate check and the rate limits.

## Safeguards against bots and abuse

- **Only confirmed payments count.** A day is sponsored only after the provider confirms payment, so bots can't fill a strip by clicking.
- **Rate limits.** Each device is limited to 5 payments every 10 minutes.
- **Reused photos are held.** New appeals with a photo matching a listed one wait for a volunteer's review before they can take money.
- **Inputs are capped.** Ages and fees outside realistic ranges are capped before the model sees them.

## Cost per 1,000 active users versus funds raised

**Cost.** The site is static files; inference runs on visitors' devices.

| Item per 1,000 active users a month | Cost |
|---|---|
| Hosting (GitHub Pages or Cloudflare Pages) | USD 0 |
| Model inference | USD 0 |
| Bandwidth (50 volunteers download the model once; 950 donors load pages): about 3 GB | USD 0 (free tiers) |
| Payment fees (FPX through ToyyibPay) | about RM 1 per gift |

**Funds.** We have no donation data, so this is a scenario built on public benchmarks:

- **Who gives:** [M+R Benchmarks](https://www.2025.mrbenchmarks.com/website-performance.html) report that about 1.5% of nonprofit website visitors donate.
- **Typical gift:** one week of care, at RM 12 a day for a dog and RM 8 for a cat. These daily costs are assumptions each shelter can change.

| Scenario | Gifts | Raised | To shelters |
|---|---|---|---|
| Low: 0.75% give one day | 7 | RM 72 | RM 65 |
| **Base: 1.5% give one week** | **14** | **RM 1,014** | **RM 1,000** |
| High: 3% give one month | 28 | RM 8,695 | RM 8,666 |

With hosting and inference at zero, the only cost is about RM 1 per gift, so every scenario is net positive. The base case funds about 100 care days a month per 1,000 users.

## Limits and next steps

- **The fundraising numbers are scenarios, not measurements.** The care-day framing should be A/B tested against a plain donate button once live.
- **"Not adopted after 100 days" is censored.** Goals for the longest stays depend on the 150-day assumption.
- **The training listings date from 2019 or earlier.** The wait model should be retrained on current PetFinder.my data.
- **The photo advice is associational.** Randomly suggesting reshoots to half of volunteers would measure its real effect.
