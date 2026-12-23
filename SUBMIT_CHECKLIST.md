# PetFinder "Days Until Home": what's left to submit

Deadline: 28 Feb 2027, 23:59 UTC (1 Mar, 02:59 Riyadh time).

## Ready on the Mac
- Video (2:10): `video/days-until-home.mp4`
- Cover image: `media/cover.png`; screenshots: `media/1-home.png` to `media/4-shelter-tool.png`
- Writeup (about 1,330 words, limit 1,500): `writeup.md`
- Site: `site/` (static files; runs with `python3 -m http.server 8765 --directory site`)
- Git repository with one local commit, no remote yet
- Kaggle notebook `days-until-home-models`, private, runs end to end on Kaggle (no errors)

## Steps that make things public (each needs your OK)
1. Create a public GitHub repo, push, and turn on Pages (Settings > Pages > Source: GitHub Actions). The workflow in `.github/workflows/pages.yml` deploys `site/`. The live link is then `https://<user>.github.io/<repo>/`.
2. Make the Kaggle notebook public (notebook > Settings > Sharing: Public).
3. Upload the video to YouTube (Unlisted or Public, not Private).
4. In `writeup.md`, replace LINK_TO_SITE, LINK_TO_GITHUB and LINK_TO_YOUTUBE.
5. On the competition page: New Writeup. Paste the writeup, add the cover and screenshots to the media gallery, add the YouTube link, attach the notebook, add the project link (the live site), then Submit.

## Before submitting, check
- The live site loads and the "Add a pet" photo scoring works (first load downloads a 17 MB model).
- The video link plays when signed out.
