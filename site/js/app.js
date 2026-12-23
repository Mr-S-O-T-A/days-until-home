import { waitProba, expectedDays } from './wait.js';
import { loadPhotoModel, readImage, scorePhoto, similarity, thumbnail } from './photo.js';

const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const rm = n => 'RM ' + Math.round(n).toLocaleString('en-MY');

// Daily cost of care in Malaysian ringgit (food, litter, routine vet share). A shelter would set its own.
const COST = { Dog: 12, Cat: 8 };
const BUCKETS = ['Same day', '1 to 7 days', '8 to 30 days', '31 to 90 days', 'Over 100 days'];
const DUPLICATE_AT = 0.75;          // catches 86-100% of edited copies; holds ~3% of new listings for review (see notebook)
const PAY_LIMIT = { count: 5, minutes: 10, maxDays: 90 };

const M = {};
let featuredId = null;
const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem('dug.' + k)) ?? d; } catch { return d; } },
  set(k, v) { localStorage.setItem('dug.' + k, JSON.stringify(v)); },
};

async function load() {
  const j = p => fetch(p).then(r => { if (!r.ok) throw new Error(p); return r.json(); });
  [M.wait, M.pets, M.labels, M.prints] = await Promise.all(['model/wait.json', 'model/pets.json', 'model/labels.json', 'model/fingerprints.json'].map(j));
}

const allPets = () => [...store.get('pets', []), ...M.pets];
const findPet = id => allPets().find(p => p.id === id);
const needDays = p => Math.max(1, Math.round(p.exp_days));
const pledged = p => store.get('pledges', {})[p.id] || 0;
const funded = p => Math.min(pledged(p), needDays(p));
const imgOf = p => p.img || `img/${p.id}.jpg`;

function strip(p, cls = '', justFrom = null) {
  const n = needDays(p), f = funded(p);
  let s = '';
  for (let i = 0; i < n; i++) s += `<i class="${i < f ? 'on' : ''}${justFrom !== null && i >= justFrom && i < f ? ' just' : ''}" ${justFrom !== null && i >= justFrom ? `style="animation-delay:${Math.min(i - justFrom, 60) * 12}ms"` : ''}></i>`;
  return `<div class="days ${cls}" role="img" aria-label="${f} of ${n} expected care days sponsored">${s}</div>`;
}

function waitWords(p) {
  const d = needDays(p);
  if (d >= 90) return `about ${Math.round(d / 30)} months`;
  if (d >= 45) return `about ${Math.round(d / 7)} weeks`;
  return `about ${d} days`;
}

function buckets(proba) {
  return `<div class="buckets">${proba.map((v, k) => `<div class="bucket"><span>${BUCKETS[k]}</span><span class="bar"><span style="width:${(v * 100).toFixed(1)}%"></span></span><span class="pct">${Math.round(v * 100)}%</span></div>`).join('')}</div>`;
}

/* ---------- Views ---------- */

function home() {
  const pets = allPets().filter(p => !p.review);
  const open = pets.filter(p => funded(p) < needDays(p));
  // Feature the pet with the most unsponsored days, and keep it for the visit so the page doesn't jump after a gift.
  let top = pets.find(p => p.id === featuredId);
  if (!top) { top = open.sort((a, b) => (needDays(b) - funded(b)) - (needDays(a) - funded(a)))[0] || pets[0]; featuredId = top.id; }
  const rest = pets.filter(p => p !== top);
  const mine = store.get('pets', []).filter(p => p.review);
  return `
  <section class="feature">
    <img src="${imgOf(top)}" alt="${esc(top.name)}, a ${esc(top.breed.toLowerCase())} ${top.type.toLowerCase()}">
    <div>
      <h1>${esc(top.name)} will likely wait ${waitWords(top)} for a home.</h1>
      <p class="lede">Every one of those days costs the shelter ${rm(COST[top.type])} in food and care. Sponsor some of them, and ${esc(top.name)} stays in care until the right family comes.</p>
      ${strip(top, 'big')}
      <div class="days-key"><span class="on">${funded(top)} days sponsored</span><span>${needDays(top) - funded(top)} still needed</span></div>
      <div class="sponsor">
        <button class="btn" data-sponsor="${top.id}">Sponsor ${esc(top.name)}'s care</button>
        <a class="btn quiet" href="#/pet/${top.id}">Read ${esc(top.name)}'s story</a>
      </div>
    </div>
  </section>
  ${mine.length ? `<h2>Waiting for review</h2><p class="small">These appeals reuse a photo that is already listed. A shelter volunteer checks them before they can take sponsorships.</p><ul class="rows">${mine.map(row).join('')}</ul>` : ''}
  <h2>Everyone else waiting</h2>
  <p class="small">Sorted by the length of stay our model expects. Longer stays need more sponsored days.</p>
  <ul class="rows">${rest.map(row).join('')}</ul>`;
}

function row(p) {
  const left = needDays(p) - funded(p);
  return `<li class="row">
    <img src="${imgOf(p)}" alt="" loading="lazy">
    <div>
      <h3><a href="#/pet/${p.id}">${esc(p.name)}</a></h3>
      <div class="small">${esc(p.type)}, ${p.age} months, ${esc(p.state)}${p.local ? ' <span class="yours">Added on this device</span>' : ''}${p.review ? ' <span class="yours">Under review</span>' : ''}</div>
      ${strip(p)}
    </div>
    <div class="need">${left > 0 ? `<b>${left} days</b>still needed` : '<b>Fully sponsored</b>until adoption'}</div>
  </li>`;
}

function petPage(id) {
  const p = findPet(id);
  if (!p) return `<h1>That pet isn't listed.</h1><p>It may have been added on another device. <a href="#/">See every pet waiting</a>.</p>`;
  const left = needDays(p) - funded(p);
  return `
  <section class="feature">
    <div class="photo"><img src="${imgOf(p)}" alt="${esc(p.name)}">${credit(p)}</div>
    <div>
      <h1>${esc(p.name)}</h1>
      <p class="facts"><b>${esc(p.type)}</b>, ${p.age} months old, ${esc(p.gender.toLowerCase())}, ${esc(p.breed)}. In care in ${esc(p.state)}.</p>
      <p>${esc(p.story)}</p>
      ${strip(p, 'big')}
      <div class="days-key"><span class="on">${funded(p)} days sponsored</span><span>${Math.max(left, 0)} still needed</span></div>
      ${p.review ? `<p class="flag">This appeal is under review because its photo matches one already listed. It can't take sponsorships yet.</p>` :
        left > 0 ? `<div class="sponsor"><button class="btn" data-sponsor="${p.id}">Sponsor ${esc(p.name)}'s care</button></div>` : `<p><b>Every expected day is sponsored.</b> New gifts go to the shelter's general care fund.</p>`}
    </div>
  </section>
  <section class="panel">
    <h2>Why ${needDays(p)} days?</h2>
    <p>A model trained on 14,993 past PetFinder.my listings estimates how long pets like ${esc(p.name)} wait. It looks at age, breed, health, fee, the listing text and how appealing the photo is. The goal is the expected stay times ${rm(COST[p.type])} a day: ${rm(needDays(p) * COST[p.type])} in all.</p>
    ${buckets(p.proba)}
    <p class="small" style="margin-top:1rem">Chance of each outcome. "Over 100 days" counts as 150 days in the goal. Photo appeal score: ${Math.round(p.photo_score)} (a typical listing scores ${Math.round(M.labels.photo_p50)}).</p>
  </section>`;
}

/* ---------- Checkout (simulated) ---------- */

function openCheckout(id) {
  const p = findPet(id), left = needDays(p) - funded(p), c = COST[p.type];
  const opts = [[1, 'One day'], [7, 'One week'], [30, 'One month']].filter(([d]) => d <= Math.max(left, 1));
  if (!opts.find(o => o[0] === left) && left > 1 && left <= PAY_LIMIT.maxDays) opts.push([left, `All ${left} remaining days`]);
  const maxCustom = Math.max(1, Math.min(left, PAY_LIMIT.maxDays));
  const m = $('#modal');
  m.innerHTML = `<div class="sheet" role="dialog" aria-modal="true" aria-labelledby="ck-title">
    <h2 id="ck-title">Sponsor ${esc(p.name)}'s care</h2>
    <form id="ck">
      <fieldset><legend class="small" style="font:inherit">How many days?</legend>
      <div class="seg">${opts.map(([d, l], i) => `<label><input type="radio" name="days" value="${d}" ${i === 0 ? 'checked' : ''}>${l} (${rm(d * c)})</label>`).join('')}
        <label class="custom"><input type="radio" name="days" value="custom">Custom
          <input id="ck-custom" type="number" inputmode="numeric" min="1" max="${maxCustom}" step="1" value="${Math.min(14, maxCustom)}" aria-label="Number of days, 1 to ${maxCustom}"> days</label></div>
      <p class="small" id="ck-hint">Custom: 1 to ${maxCustom} days at ${rm(c)} a day.</p></fieldset>
      <fieldset><legend class="small" style="font:inherit">Pay with</legend>
      <div class="methods">
        <label><input type="radio" name="method" value="FPX online banking" checked>FPX online banking</label>
        <label><input type="radio" name="method" value="DuitNow QR">DuitNow QR</label>
        <label><input type="radio" name="method" value="Card">Card</label>
      </div></fieldset>
      <p class="small">Simulated payment. In a real deployment this opens the shelter's own payment page, and the money goes straight to the shelter.</p>
      <div class="total"><span>Total</span><span id="ck-total"></span></div>
      <p id="ck-msg" class="flag" hidden></p>
      <div class="actions"><button class="btn" type="submit" id="ck-pay"></button><button class="btn quiet" type="button" data-close>Cancel</button></div>
    </form></div>`;
  m.hidden = false;
  const f = $('#ck'), custom = $('#ck-custom');
  const chosen = () => f.days.value === 'custom' ? Number(custom.value) : +f.days.value;
  const valid = d => Number.isInteger(d) && d >= 1 && d <= maxCustom;
  const total = () => {
    const d = chosen(), ok = valid(d), pay = $('#ck-pay');
    $('#ck-total').textContent = ok ? rm(d * c) : '–';
    pay.textContent = ok ? `Pay ${rm(d * c)} (simulated)` : `Choose 1 to ${maxCustom} days`;
    pay.disabled = !ok; custom.setAttribute('aria-invalid', String(f.days.value === 'custom' && !ok));
  };
  const pickCustom = () => { $('input[value=custom]', f).checked = true; total(); };
  custom.addEventListener('focus', pickCustom); custom.addEventListener('input', pickCustom); custom.addEventListener('click', pickCustom);
  f.addEventListener('input', total); f.addEventListener('change', total); total();
  $('input[name=days]', f).focus();
  f.addEventListener('submit', async e => {
    e.preventDefault();
    const now = Date.now(), log = store.get('payLog', []).filter(t => now - t < PAY_LIMIT.minutes * 60e3);
    if (log.length >= PAY_LIMIT.count) {
      const msg = $('#ck-msg'); msg.hidden = false;
      msg.textContent = `This device has made ${PAY_LIMIT.count} payments in the last ${PAY_LIMIT.minutes} minutes. Wait a few minutes, then try again.`;
      return;
    }
    const d = chosen(); if (!valid(d)) return;
    const btn = $('#ck-pay'); btn.disabled = true; btn.textContent = 'Waiting for the payment provider';
    await new Promise(r => setTimeout(r, 900));   // stands in for the provider's confirmation webhook
    store.set('payLog', [...log, now]);
    const before = funded(p), pl = store.get('pledges', {}); pl[p.id] = (pl[p.id] || 0) + d; store.set('pledges', pl);
    m.innerHTML = `<div class="sheet" role="dialog" aria-modal="true" aria-labelledby="ty"><h2 id="ty">Thank you. ${d === 1 ? 'One day' : d + ' days'} of ${esc(p.name)}'s care ${d === 1 ? 'is' : 'are'} covered.</h2>
      ${strip(p, 'big', before)}
      <p>The shelter gets a receipt for ${rm(d * c)} through ${esc(f.method.value)}. You'll hear from them when ${esc(p.name)} goes home.</p>
      <div class="actions"><button class="btn" data-close>Done</button><button class="btn quiet" data-copy="${location.origin + location.pathname}#/pet/${p.id}">Copy ${esc(p.name)}'s link</button></div></div>`;
    $('[data-close]', m).focus();
    render();
  });
}

/* ---------- Shelter tool ---------- */

const opt = (pairs, sel) => pairs.map(([v, l]) => `<option value="${v}" ${v == sel ? 'selected' : ''}>${esc(l)}</option>`).join('');
const seg = (name, pairs, sel) => `<div class="seg">${pairs.map(([v, l]) => `<label><input type="radio" name="${name}" value="${v}" ${v == sel ? 'checked' : ''}>${l}</label>`).join('')}</div>`;
let photos = [];   // {img, score, fingerprint, dup, thumb}

function addPage() {
  photos = [];
  const L = M.labels, yn = [[1, 'Yes'], [2, 'No'], [3, 'Not sure']];
  return `
  <h1>Add a pet and get its appeal</h1>
  <p class="lede">Fill in what you know. The prediction updates as you type, and your photos are checked on this device. Nothing is uploaded.</p>
  <div class="tool">
    <form id="pet" novalidate>
      <fieldset><legend>Photos</legend>
        <div class="drop" id="drop"><p style="margin:0 auto .6rem">Drop photos here, or</p>
          <label class="btn quiet" for="files">Choose photos</label>
          <input id="files" class="visually-hidden" type="file" accept="image/*" multiple>
          <p class="small" id="photo-status" aria-live="polite" style="margin:.6rem auto 0">We score each photo and suggest the best one for the cover.</p>
        </div>
        <div class="thumbs" id="thumbs"></div>
      </fieldset>
      <fieldset><legend>About the pet</legend>
        <div class="field"><span class="label">Dog or cat?</span>${seg('Type', [[1, 'Dog'], [2, 'Cat']], 1)}</div>
        <div class="two">
          <div class="field"><label for="Name">Name</label><input id="Name" name="Name" autocomplete="off" maxlength="40" placeholder="Leave blank if unnamed"></div>
          <div class="field"><label for="Age">Age in months</label><input id="Age" name="Age" type="number" inputmode="numeric" min="0" max="240" value="12"></div>
        </div>
        <div class="two">
          <div class="field"><label for="Breed1">Breed</label><select id="Breed1" name="Breed1"></select></div>
          <div class="field"><span class="label">Gender</span>${seg('Gender', [[1, 'Male'], [2, 'Female']], 1)}</div>
        </div>
        <div class="two">
          <div class="field"><label for="Color1">Main colour</label><select id="Color1" name="Color1">${opt(L.colors, 1)}</select></div>
          <div class="field"><label for="Color2">Second colour</label><select id="Color2" name="Color2">${opt([[0, 'None'], ...L.colors], 0)}</select></div>
        </div>
        <div class="field"><span class="label">Size when grown</span>${seg('MaturitySize', [[1, 'Small'], [2, 'Medium'], [3, 'Large'], [4, 'Extra large']], 2)}</div>
        <div class="field"><span class="label">Fur</span>${seg('FurLength', [[1, 'Short'], [2, 'Medium'], [3, 'Long']], 1)}</div>
      </fieldset>
      <fieldset><legend>Health</legend>
        <div class="field"><span class="label">Vaccinated</span>${seg('Vaccinated', yn, 1)}</div>
        <div class="field"><span class="label">Dewormed</span>${seg('Dewormed', yn, 1)}</div>
        <div class="field"><span class="label">Spayed or neutered</span>${seg('Sterilized', yn, 2)}</div>
        <div class="field"><span class="label">Health</span>${seg('Health', [[1, 'Healthy'], [2, 'Minor injury'], [3, 'Serious injury']], 1)}</div>
      </fieldset>
      <fieldset><legend>Listing</legend>
        <div class="two">
          <div class="field"><label for="Fee">Adoption fee (RM)</label><input id="Fee" name="Fee" type="number" inputmode="numeric" min="0" max="3000" value="0"></div>
          <div class="field"><label for="State">State</label><select id="State" name="State">${opt(L.states, 41326)}</select></div>
        </div>
        <div class="field"><label for="Description">Story</label><textarea id="Description" name="Description" placeholder="Personality, history, what kind of home would suit them"></textarea>
          <span class="small" id="words">0 words. Listings of 60 to 150 words tend to do best.</span></div>
      </fieldset>
    </form>
    <aside class="sticky" aria-live="polite">
      <div class="panel" id="result"></div>
    </aside>
  </div>`;
}

function fillBreeds(f) {
  const t = +f.Type.value, cur = +f.Breed1.value, list = M.labels.breeds[t];
  const def = t === 1 ? 307 : 266;
  f.Breed1.innerHTML = opt([...list].sort((a, b) => (a[0] === def ? -1 : b[0] === def ? 1 : a[1].localeCompare(b[1]))), list.find(b => b[0] === cur) ? cur : def);
}

function features(f) {
  const v = n => f[n].value === '' ? null : Number(f[n].value);
  const words = f.Description.value.trim().split(/\s+/).filter(Boolean).length;
  const best = photos.length ? Math.max(...photos.map(p => p.score)) : null;
  const breed = v('Breed1');
  const x = { Type: v('Type'), Age: Math.min(Math.max(v('Age') ?? 12, 0), 240), Breed1: breed, Gender: v('Gender'), Color1: v('Color1'), Color2: v('Color2'),
    MaturitySize: v('MaturitySize'), FurLength: v('FurLength'), Vaccinated: v('Vaccinated'), Dewormed: v('Dewormed'), Sterilized: v('Sterilized'), Health: v('Health'),
    Quantity: 1, Fee: Math.min(Math.max(v('Fee') ?? 0, 0), 3000), State: v('State'), VideoAmt: 0, PhotoAmt: photos.length, desc_len: words,
    has_name: f.Name.value.trim() ? 1 : 0, pure_breed: breed !== 307 ? 1 : 0, photo_score: best };
  return { vec: M.wait.cols.map(c => x[c]), words, best };
}

function updateResult() {
  const f = $('#pet'); if (!f) return;
  const { vec, words, best } = features(f), proba = waitProba(M.wait, vec), days = expectedDays(proba);
  const type = +f.Type.value === 1 ? 'Dog' : 'Cat', name = f.Name.value.trim() || 'This pet';
  $('#words').textContent = `${words} words. Listings of 60 to 150 words tend to do best.`;
  let better = '';
  if (best !== null && best < M.labels.photo_p75) {
    const v2 = [...vec]; v2[M.wait.cols.indexOf('photo_score')] = M.labels.photo_p75;
    const d2 = expectedDays(waitProba(M.wait, v2)), saved = Math.round(days - d2);
    if (saved >= 2) better = `<p>A cover photo as appealing as the best quarter of listings would shorten the expected stay by about <b>${saved} days</b>, ${rm(saved * COST[type])} less to raise. Try a close, eye-level photo in good light.</p>`;
  } else if (best === null) better = `<p class="small">Add a photo to include its appeal in the prediction. Listings without one wait longer.</p>`;
  const dup = photos.some(p => p.dup);
  $('#result').innerHTML = `<h2>${esc(name)} will likely wait about ${Math.round(days)} days.</h2>
    ${buckets(proba)}
    <p style="margin-top:1rem">Fundraising goal: <b>${Math.max(1, Math.round(days))} care days, ${rm(Math.max(1, Math.round(days)) * COST[type])}</b> at ${rm(COST[type])} a day.</p>
    ${better}
    ${dup ? `<p class="flag">One of these photos matches a pet that is already listed. The appeal will be held for review before it can take sponsorships.</p>` : ''}
    <button class="btn" id="publish" ${f.Name.value.trim() && photos.length ? '' : 'disabled'}>Create ${esc(f.Name.value.trim() || 'the')} appeal</button>
    ${f.Name.value.trim() && photos.length ? '' : '<p class="small" style="margin-top:.6rem">Add a name and at least one photo to create the appeal.</p>'}`;
  $('#publish').onclick = () => publish(f, proba, days, best, type, dup);
}

async function addPhotos(files) {
  const status = $('#photo-status');
  status.textContent = 'Loading the photo model (about 17 MB, once)…';
  try { await loadPhotoModel(); } catch { status.textContent = 'The photo model could not load. Check your connection and reload the page.'; return; }
  const known = [...Object.entries(M.prints), ...store.get('pets', []).filter(p => p.fingerprint).map(p => [p.id, p.fingerprint])];
  for (const file of [...files].slice(0, 10 - photos.length)) {
    try {
      status.textContent = `Scoring ${file.name}…`;
      const img = await readImage(file), r = await scorePhoto(img);
      const dup = known.some(([, fp]) => similarity(fp, r.fingerprint) >= DUPLICATE_AT);
      const again = photos.some(p => similarity(p.fingerprint, r.fingerprint) >= 0.98);
      if (again) { status.textContent = `${file.name} is the same photo as one you already added, so it was skipped.`; continue; }
      photos.push({ img, ...r, dup, thumb: thumbnail(img) });
    } catch (e) { status.textContent = e.message; }
  }
  photos.sort((a, b) => b.score - a.score);
  $('#thumbs').innerHTML = photos.map((p, i) => `<figure class="thumb ${i === 0 ? 'best' : ''}" style="margin:0"><img src="${p.thumb}" alt="Photo ${i + 1}"><figcaption class="score">${i === 0 ? '<b>Best cover</b>, ' : ''}appeal ${p.score.toFixed(0)}${p.dup ? '<br><span style="color:var(--warn)">Already listed</span>' : ''}</figcaption></figure>`).join('');
  if (photos.length) status.textContent = `${photos.length} photo${photos.length > 1 ? 's' : ''} scored. A typical listing photo scores ${M.labels.photo_p50.toFixed(0)}; the best quarter score above ${M.labels.photo_p75.toFixed(0)}.`;
  updateResult();
}

function publish(f, proba, days, best, type, dup) {
  const L = M.labels, b = L.breeds[+f.Type.value].find(x => x[0] === +f.Breed1.value);
  const pet = { id: 'u' + Date.now().toString(36), name: f.Name.value.trim().slice(0, 40), type, age: +f.Age.value || 0, breed: b ? b[1] : 'Mixed',
    gender: +f.Gender.value === 1 ? 'Male' : 'Female', state: (L.states.find(s => s[0] === +f.State.value) || [0, ''])[1],
    story: f.Description.value.trim() || `${f.Name.value.trim()} is waiting for a home.`, proba: proba.map(v => +v.toFixed(4)), exp_days: +days.toFixed(1),
    photo_score: +best.toFixed(1), img: photos[0].thumb, fingerprint: photos[0].fingerprint.map(v => +v.toFixed(4)), local: true, review: dup };
  try { store.set('pets', [pet, ...store.get('pets', [])]); }
  catch { $('#result').insertAdjacentHTML('beforeend', '<p class="flag">This browser is out of storage for new appeals. Remove an older one and try again.</p>'); return; }
  location.hash = '#/pet/' + pet.id;
}

function bindAdd() {
  const f = $('#pet'); fillBreeds(f);
  f.addEventListener('input', e => { if (e.target.name === 'Type') fillBreeds(f); updateResult(); });
  f.addEventListener('change', updateResult);
  $('#files').addEventListener('change', e => { const files = [...e.target.files]; e.target.value = ''; addPhotos(files); });
  const d = $('#drop');
  d.addEventListener('dragover', e => { e.preventDefault(); d.classList.add('over'); });
  d.addEventListener('dragleave', () => d.classList.remove('over'));
  d.addEventListener('drop', e => { e.preventDefault(); d.classList.remove('over'); addPhotos(e.dataTransfer.files); });
  updateResult();
}

/* ---------- How it works ---------- */

// Demo photos come from Wikimedia Commons; CC BY ones require this credit.
const credit = p => p.credit ? `<p class="small credit">Photo: <a href="${esc(p.credit.page)}">${esc(p.credit.author)}</a>, ${p.credit.licence_url ? `<a href="${esc(p.credit.licence_url)}">${esc(p.credit.licence)}</a>` : esc(p.credit.licence)}, resized</p>` : '';

function howPage() {
  return `
  <h1>How Days Until Home raises money</h1>
  <p class="lede">A plain "Donate" button asks for nothing in particular. Here, each appeal asks for a specific number of care days, set by how long that pet is likely to wait.</p>
  <ol class="flow">
    <li><h3>A shelter adds a pet</h3><p>Details and photos go into a short form. Both models run on the volunteer's phone or laptop, so there is no server to pay for.</p></li>
    <li><h3>The models set the goal</h3><p>One model predicts the length of stay from past PetFinder.my adoptions. The other scores each photo and picks the best cover.</p></li>
    <li><h3>Donors sponsor days</h3><p>Each gift fills days on the pet's strip. Payment goes straight to the shelter's own payment page, so the platform never holds money.</p></li>
    <li><h3>The pet goes home</h3><p>Sponsors hear when the pet is adopted. Days left over move to the shelter's general care fund, and the receipt says so up front.</p></li>
  </ol>
  <section class="panel">
    <h2>Who pays, and where the money goes</h2>
    <p><b>Donors</b> pay the shelter or rescuer directly, through an FPX, DuitNow or card link the shelter already has. PetFinder.my can show the appeals on its own pet pages as an add-on and keep an optional tip at checkout. In this demo every payment is simulated.</p>
    <p><b>Shelters</b> pay nothing. The site is static files, and both models run in the visitor's browser.</p>
  </section>
  <section class="panel">
    <h2>Running cost per 1,000 active users a month</h2>
    <table>
      <thead><tr><th>Item</th><th class="num">Cost</th></tr></thead>
      <tbody>
        <tr><td>Static hosting (GitHub Pages or Cloudflare Pages)</td><td class="num">USD 0</td></tr>
        <tr><td>Model inference (runs on visitors' devices)</td><td class="num">USD 0</td></tr>
        <tr><td>Bandwidth: one 17 MB model download per shelter user; donors only load photos</td><td class="num">USD 0 on free tiers</td></tr>
        <tr><td>Payment fees, charged by the shelter's own gateway (FPX through ToyyibPay is about RM 1 a payment; cards about 1.5 to 2.4%)</td><td class="num">About RM 1 a gift</td></tr>
      </tbody>
    </table>
  </section>
  <section class="panel">
    <h2>Safeguards against bots and abuse</h2>
    <p>A day only counts as sponsored after the payment provider confirms it, so fake clicks can't fill a strip. Each device is limited to ${PAY_LIMIT.count} payments every ${PAY_LIMIT.minutes} minutes. A new appeal whose photo matches one already listed is held for review: reusing another animal's photo is a common sign of a fake appeal. Ages and fees outside realistic ranges are capped before the model sees them.</p>
  </section>
  <section class="panel">
    <h2>About the demo pets</h2>
    <p>The ${M.pets.length} starter pets are made up: their names, stories and details were written for this demo. Their predictions are real output from the two models. The photos are free-licence pictures from Wikimedia Commons, resized, and one is cropped.</p>
    <ul class="small credits">${M.pets.map(p => `<li>${esc(p.name)}: <a href="${esc(p.credit.page)}">${esc(p.credit.title.replace(/\.jpe?g$/i, ''))}</a> by ${esc(p.credit.author)}, ${esc(p.credit.licence)}</li>`).join('')}</ul>
  </section>`;
}

/* ---------- Router ---------- */

function render() {
  const h = location.hash.replace(/^#/, '') || '/';
  const [, route, id] = h.split('/');
  const main = $('#main');
  document.querySelectorAll('nav a').forEach(a => a.removeAttribute('aria-current'));
  const nav = route === 'add' ? 'add' : route === 'how' ? 'how' : 'home';
  $(`nav a[data-nav=${nav}]`).setAttribute('aria-current', 'page');
  if (route === 'add') { if (!$('#pet')) { main.innerHTML = addPage(); bindAdd(); } }
  else main.innerHTML = route === 'pet' ? petPage(decodeURIComponent(id || '')) : route === 'how' ? howPage() : home();
  document.title = route === 'pet' && findPet(id) ? `${findPet(id).name} | Days Until Home` : route === 'add' ? 'Add a pet | Days Until Home' : route === 'how' ? 'How it works | Days Until Home' : 'Days Until Home';
}

document.addEventListener('click', e => {
  const s = e.target.closest('[data-sponsor]'); if (s) return openCheckout(s.dataset.sponsor);
  if (e.target.closest('[data-close]') || e.target.id === 'modal') { $('#modal').hidden = true; $('#modal').innerHTML = ''; return; }
  const c = e.target.closest('[data-copy]');
  if (c) navigator.clipboard?.writeText(c.dataset.copy).then(() => { c.textContent = 'Link copied'; }, () => { c.textContent = 'Copy failed. Use the address bar.'; });
});
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('#modal').hidden) { $('#modal').hidden = true; $('#modal').innerHTML = ''; } });
window.addEventListener('hashchange', () => { $('#modal').hidden = true; render(); window.scrollTo(0, 0); $('#main').focus({ preventScroll: true }); });

load().then(render).catch(() => { $('#main').innerHTML = '<h1>The pet list could not load.</h1><p>Check your connection, then reload the page.</p>'; });
