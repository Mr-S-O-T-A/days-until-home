import fs from 'fs'; import {waitProba, expectedDays} from '../site/js/wait.js';
const m = JSON.parse(fs.readFileSync('site/model/wait.json')); const p = JSON.parse(fs.readFileSync('work/pets_in.json'));
for (const q of p) { const P = waitProba(m, q.x); q.proba = P.map(v => +v.toFixed(4)); q.exp_days = +expectedDays(P).toFixed(1); }
p.sort((a, b) => b.exp_days - a.exp_days); fs.writeFileSync('site/model/pets.json', JSON.stringify(p, null, 0));