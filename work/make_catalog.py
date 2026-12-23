# Builds the demo catalogue: made-up pets, free-licence Wikimedia Commons photos, real model predictions.
# No competition data is used or copied. Run: python work/make_catalog.py <photo folder with sources.json>
import json, os, subprocess, sys
import numpy as np, onnxruntime as ort
from PIL import Image, ImageOps

SRC = sys.argv[1]; SITE = 'site/'
S = json.load(open(os.path.join(SRC, 'sources.json')))     # key -> file, title, page, author, licence
L = json.load(open(SITE + 'model/labels.json')); COLS = json.load(open(SITE + 'model/wait.json'))['cols']
STATE = {n: i for i, n in L['states']}; COLOR = {n: i for i, n in L['colors']} | {'': 0}
BREED = {int(i): n for t in L['breeds'].values() for i, n in t}
SEX = {'Male': 1, 'Female': 2}
# key, name, type, age (months), breed, sex, colours, size, fur, vaccinated, dewormed, sterilised, health, fee, state, photos, story
PETS = [
 ('d_nafplio', 'Bara', 1, 60, 307, 'Male', 'Black Brown', 3, 2, 1, 1, 1, 1, 0, 'Selangor', 2, "Bara slept outside the same row of shops for two years before a volunteer brought him in. He is calm, walks nicely on a lead and spends most of the day following the sun across the yard. He is polite with other dogs and quietly devoted to whoever fills his bowl. An older dog with a lot of good years left, he would suit a patient home with a garden or a shaded porch."),
 ('d_bw', 'Panda', 1, 36, 307, 'Male', 'Black White', 3, 3, 1, 1, 1, 1, 50, 'Pahang', 3, "Panda came down from the hills with a thick coat and a serious face, and turned out to be a complete softie. He leans on people he likes. He is healthy, house-trained and good at waiting his turn. His coat needs brushing twice a week and he feels the heat, so a cooler home or a fan in the afternoon would make him very happy."),
 ('d_brindle', 'Milo', 1, 18, 307, 'Male', 'Brown White', 2, 1, 1, 1, 1, 1, 100, 'Selangor', 4, "Milo greets everyone as if they have been away for a year. He was found near a housing estate with a rope still around his neck and has not held it against anybody. He knows sit, he is learning stay, and he loves a game of fetch in the evening. Best for an active family who can give him a long walk every day."),
 ('d_tan', 'Kuih', 1, 24, 307, 'Female', 'Brown', 2, 1, 1, 1, 1, 1, 0, 'Pulau Pinang', 1, "Kuih used to wait beside a food stall every night for scraps. She is slim, quick and shy for the first ten minutes, then she wants to sit on your feet. She lives happily with two other dogs at her foster home and has never touched a shoe. She needs someone gentle who will let her come forward in her own time."),
 ('d_bush', 'Rimba', 1, 48, 307, 'Male', 'Black Brown', 3, 2, 3, 1, 2, 1, 0, 'Perak', 1, "Rimba was living at the edge of a plantation and keeping watch over the workers' huts. He is steady and alert and barks only when there is a reason. He has not lived indoors before, so he needs time and a fenced yard."),
 ('d_street', 'Domino', 1, 30, 307, 'Male', 'Black White', 3, 2, 1, 1, 2, 1, 0, 'Johor', 2, "Domino will put his whole head in your hand and leave it there. He was fed by a row of shopkeepers until the street was dug up for new pipes. He is friendly with strangers, fine in a car and curious about cats. He is waiting for his neutering appointment and then he is ready to go home."),
 ('p_village', 'Tuah', 1, 5, 307, 'Male', 'Black Brown', 3, 2, 1, 1, 2, 1, 0, 'Kedah', 2, "Tuah was the last of his litter left behind when a building site closed. He is a big-pawed, easy-going puppy who naps in puddles and will grow into a large dog. He has had his first two vaccinations. He needs space, training and a family that will still love him when he is thirty kilos."),
 ('p_corso', 'Boss', 1, 3, 307, 'Male', 'Brown', 4, 1, 1, 1, 2, 1, 300, 'Kuala Lumpur', 3, "Boss has a grumpy face and no grumpiness at all. He was given up when his first family moved into a flat that does not take large breeds. He already sleeps through the night, takes food gently and falls asleep on people. He will be a very big dog, so he should go to someone who has raised one before."),
 ('p_street', 'Roti', 1, 4, 307, 'Female', 'Brown', 2, 1, 1, 1, 2, 1, 50, 'Selangor', 5, "Roti was found on a rooftop, very pleased with herself, with no sign of how she got there. She is bright, sociable and always the first one at the gate. She is vaccinated and dewormed, knows her name and is getting the hang of the lead. She would love a home with children or another young dog to wear her out."),
 ('p_shih', 'Bubu', 1, 4, 205, 'Male', 'White Brown', 1, 3, 1, 1, 2, 1, 250, 'Kuala Lumpur', 3, "Bubu was bought as a gift and surrendered three weeks later. He is playful, tiny and convinced he is the largest dog in the park. He needs regular grooming and somebody at home for part of the day, because he does not like being left alone for long."),
 ('p_lone', 'Oreo', 1, 3, 307, 'Female', 'Black White', 2, 2, 1, 1, 2, 1, 80, 'Melaka', 2, "Oreo is the thinker of her litter. She sits, studies the situation and then steals the ball. Her brothers have both found homes and she is ready for hers. She is vaccinated, eats well and is learning to ask to go outside. A clever puppy like this needs games and company."),
 ('p_tansy', 'Bunga', 1, 3, 307, 'Female', 'Black Brown', 2, 1, 2, 1, 2, 1, 0, 'Negeri Sembilan', 2, "Bunga was found in long grass by a jogger who heard her crying. She is a small, sweet puppy with one ear up and one ear down. She is eating well and gaining weight, and her first vaccination is booked for next week."),
 ('c_bed', 'Kicap', 2, 48, 266, 'Male', 'Black', 2, 2, 1, 1, 1, 1, 0, 'Selangor', 2, "Kicap lost his home when his owner went into care. He is a quiet, dignified cat who likes a folded blanket, a window and one person at a time. He has always lived indoors, uses his litter tray and has never scratched the furniture. Black cats are often passed over, and he has watched a lot of kittens leave before him."),
 ('c_stairs', 'Malam', 2, 24, 266, 'Female', 'Black', 2, 1, 3, 1, 2, 1, 0, 'Pulau Pinang', 1, "Malam lives on the back stairs of a shophouse and comes down at the same time every evening. She is still wary of hands but will sit close by while you eat. She needs a patient home, ideally one with no dogs."),
 ('c_reeds', 'Tompok', 2, 14, 306, 'Male', 'Black White', 2, 1, 1, 1, 1, 1, 30, 'Johor', 2, "Tompok was trapped, neutered and due to go back to the car park he came from, until he climbed into a volunteer's lap and refused to leave. He is chatty and confident and gets on with other cats. He is happiest somewhere he can look out at birds."),
 ('c_garden', 'Datuk', 2, 72, 306, 'Male', 'Black White', 2, 3, 1, 1, 1, 2, 0, 'Perak', 1, "Datuk is an old gentleman with long whiskers and a slight limp from an accident years ago. The vet says it does not hurt him. He wants regular meals, a warm chair and a garden he can inspect in the morning. He asks for very little and would suit a retired couple."),
 ('c_wall', 'Salju', 2, 36, 266, 'Female', 'White', 2, 1, 1, 1, 1, 1, 0, 'Kedah', 2, "Salju was feeding a litter of kittens behind a clinic when she was found. All four kittens have been adopted and she has not. She is gentle, clean and very affectionate once she knows you. White cats can burn in strong sun, so she should live indoors."),
 ('c_white', 'Susu', 2, 30, 266, 'Male', 'White', 2, 1, 1, 1, 1, 1, 50, 'Kuala Lumpur', 3, "Susu will hold your gaze until you give in and open the treats. He is a big, soft indoor cat who came to the shelter when his family moved overseas. He is neutered, vaccinated and used to children, and he sleeps at the foot of the bed."),
 ('c_shop', 'Gula', 2, 20, 299, 'Female', 'Brown', 2, 1, 1, 1, 2, 1, 0, 'Kelantan', 1, "Gula ran a sweet shop, or behaved as if she did, until the shop closed for good. She likes a counter, a crowd and being told she is beautiful. She is friendly with everyone and quite sure that every box belongs to her."),
 ('c_ginger', 'Oyen', 2, 16, 266, 'Male', 'Golden', 2, 1, 1, 1, 1, 1, 0, 'Pulau Pinang', 3, "Oyen is exactly as much trouble as his colour suggests. He opens drawers, talks back and purrs like a motorbike. He was rescued from a busy road with a cut on his leg that has healed completely. He needs a lively home that finds this sort of thing funny."),
 ('c_tabby', 'Belang', 2, 5, 299, 'Male', 'Brown Gray', 2, 1, 1, 1, 2, 1, 0, 'Pulau Pinang', 2, "Belang was born under a hardware shop with two sisters who have already gone home. He is gentle, a little shy and very good at sitting on laptops. He is eating solid food, uses the litter tray and has had his first vaccination."),
 ('c_calico', 'Teh Tarik', 2, 40, 254, 'Female', 'White Brown', 2, 1, 3, 3, 3, 1, 0, 'Sarawak', 1, "Teh Tarik sleeps on the jetty most afternoons and lets people step over her. The boatmen feed her but nobody can take her home. She is relaxed, trusting and long overdue for a check-up."),
 ('k_paw', 'Kitkat', 2, 2, 306, 'Female', 'Black White', 1, 1, 2, 1, 2, 1, 0, 'Selangor', 3, "Kitkat attacks leaves, shoelaces and her own tail with equal courage. She was found alone in a drain after heavy rain and has been bottle-fed back to full noise. She will be ready to leave her foster home in two weeks."),
 ('k_ginger', 'Mango', 2, 4, 266, 'Male', 'Golden White', 2, 1, 1, 1, 2, 1, 50, 'Kuala Lumpur', 4, "Mango is a sunny, confident kitten who likes to be wherever the people are. He is vaccinated, dewormed and litter-trained, and he gets along with his foster family's old dog. He would be very happy going home with another kitten."),
]
ses = ort.InferenceSession(SITE + 'model/photo.onnx'); MEAN = np.array([.485, .456, .406]); STD = np.array([.229, .224, .225])
def run(im):
    x = (np.asarray(im.resize((224, 224), Image.BILINEAR), np.float32) / 255 - MEAN) / STD
    s, e = ses.run(None, {'image': x.transpose(2, 0, 1)[None].astype(np.float32)}); return float(s.ravel()[0]), e.ravel()
out, prints = [], {}
for (k, name, t, age, br, sex, col, size, fur, vac, dew, ster, health, fee, st, nph, story) in PETS:
    s = S[k]; im = ImageOps.exif_transpose(Image.open(os.path.join(SRC, s['file']))).convert('RGB')
    if s.get('crop'): w, h = im.size; a = s['crop']; im = im.crop((int(a[0]*w), int(a[1]*h), int(a[2]*w), int(a[3]*h)))
    im.thumbnail((480, 480)); pid = name.lower().replace(' ', '-'); im.save(f'{SITE}img/{pid}.jpg', quality=84)
    score, fp = run(Image.open(f'{SITE}img/{pid}.jpg')); c = [COLOR[v] for v in (col + ' ').split(' ')[:2]]
    f = dict(Type=t, Age=age, Breed1=br, Gender=SEX[sex], Color1=c[0], Color2=c[1], MaturitySize=size, FurLength=fur, Vaccinated=vac, Dewormed=dew, Sterilized=ster, Health=health,
             Quantity=1, Fee=fee, State=STATE[st], VideoAmt=0, PhotoAmt=nph, desc_len=len(story.split()), has_name=1, pure_breed=int(br != 307), photo_score=score)
    out.append(dict(id=pid, name=name, type='Dog' if t == 1 else 'Cat', age=age, breed=BREED[br], gender=sex, state=st, story=story, x=[float(f[q]) for q in COLS], photo_score=round(score, 1),
                    credit={q: s[q] for q in ('title', 'page', 'author', 'licence', 'licence_url')}))
    prints[pid] = [round(float(v), 4) for v in fp]
json.dump(out, open('work/pets_in.json', 'w'))
js = """import fs from 'fs'; import {waitProba, expectedDays} from '../site/js/wait.js';
const m = JSON.parse(fs.readFileSync('site/model/wait.json')); const p = JSON.parse(fs.readFileSync('work/pets_in.json'));
for (const q of p) { const P = waitProba(m, q.x); q.proba = P.map(v => +v.toFixed(4)); q.exp_days = +expectedDays(P).toFixed(1); }
p.sort((a, b) => b.exp_days - a.exp_days); fs.writeFileSync('site/model/pets.json', JSON.stringify(p, null, 0));"""
open('work/predict_pets.mjs', 'w').write(js); subprocess.run(['node', 'work/predict_pets.mjs'], check=True); os.remove('work/pets_in.json')
json.dump(prints, open(SITE + 'model/fingerprints.json', 'w'), separators=(',', ':'))
F = np.array(list(prints.values())); C = F @ F.T; np.fill_diagonal(C, -1); print('closest pair of photos', round(C.max(), 2))
for p in json.load(open(SITE + 'model/pets.json')): print(p['name'], p['type'], p['exp_days'], p['photo_score'])
