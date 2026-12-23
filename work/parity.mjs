import fs from 'fs'; import { waitProba } from '../site/js/wait.js';
const m = JSON.parse(fs.readFileSync('site/model/wait.json')); const X = JSON.parse(fs.readFileSync('work/parity_in.json'));
fs.writeFileSync('work/parity_js.json', JSON.stringify(X.map(x => waitProba(m, x))));
