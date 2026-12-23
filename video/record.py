# Records the demo walkthrough: per-scene narration (macOS `say`), a Playwright screen recording timed to it,
# then ffmpeg joins them. Output: video/days-until-home.mp4 (1280x720).
import json, os, subprocess, time, wave, contextlib, shutil
import imageio_ffmpeg
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'build'); os.makedirs(OUT, exist_ok=True)
FF = imageio_ffmpeg.get_ffmpeg_exe(); URL = 'http://localhost:8765/'
NEW_PHOTOS = [os.path.join(HERE, 'uploads', f'kopi-{k}.jpg') for k in (1, 2, 3)]; REUSED = os.path.join(HERE, 'uploads', 'reused.jpg')
SCENES = json.load(open(os.path.join(HERE, 'scenes.json')))
VOICE, RATE = 'Samantha', 172

def speak(i, text):
    aiff, wav = f'{OUT}/s{i}.aiff', f'{OUT}/s{i}.wav'
    subprocess.run(['say', '-v', VOICE, '-r', str(RATE), '-o', aiff, text], check=True)
    subprocess.run([FF, '-y', '-loglevel', 'error', '-i', aiff, '-ar', '44100', '-ac', '1', wav], check=True)
    with contextlib.closing(wave.open(wav)) as w: return w.getnframes() / w.getframerate()

durs = [speak(i, s['say']) + s.get('pad', 0.8) for i, s in enumerate(SCENES)]
print('narration', round(sum(durs), 1), 's', [round(d, 1) for d in durs])

def smooth_scroll(page, to, ms=1600):
    page.evaluate(f"""async () => {{ const y0 = scrollY, y1 = {to}, t0 = performance.now();
      await new Promise(r => {{ const step = t => {{ const k = Math.min(1, (t - t0) / {ms}); scrollTo(0, y0 + (y1 - y0) * (0.5 - Math.cos(Math.PI * k) / 2)); k < 1 ? requestAnimationFrame(step) : r(); }}; requestAnimationFrame(step); }}); }}""")

def act(page, name):
    if name == 'home':
        page.goto(URL + '#/'); page.wait_for_selector('.feature img'); page.wait_for_timeout(600)
    elif name == 'list':
        y = page.evaluate("document.querySelector('.rows').getBoundingClientRect().top + scrollY - 120"); smooth_scroll(page, y, 2200)
        page.wait_for_timeout(1500); smooth_scroll(page, y + 500, 2500)
    elif name == 'pet':
        page.goto(URL + '#/'); page.wait_for_selector('.feature'); page.click('.feature .btn.quiet'); page.wait_for_selector('.panel')
        page.wait_for_timeout(2500); y = page.evaluate("document.querySelector('.panel').getBoundingClientRect().top + scrollY - 40"); smooth_scroll(page, y, 2000)
    elif name == 'sponsor':
        smooth_scroll(page, 0, 1200); page.click('[data-sponsor]'); page.wait_for_selector('#ck'); page.wait_for_timeout(1800)
        page.click('#ck input[name=days][value="7"]'); page.wait_for_timeout(1200)
        page.click('#ck-custom'); page.fill('#ck-custom', ''); page.type('#ck-custom', '10', delay=250); page.wait_for_timeout(1500); page.click('#ck-pay'); page.wait_for_selector('#ty')
    elif name == 'add':
        page.click('[data-close]'); page.goto(URL + '#/add'); page.wait_for_selector('#pet'); page.wait_for_timeout(1200)
        page.set_input_files('#files', NEW_PHOTOS); page.wait_for_selector('.thumb', timeout=60000); page.wait_for_timeout(1200)
        page.fill('#Name', ''); page.type('#Name', 'Kopi', delay=120); page.fill('#Age', '30'); page.check('input[name=Sterilized][value="1"]')
        page.fill('#Description', ''); page.type('#Description', 'Kopi is a calm, gentle boy who was found near a hawker centre in Petaling Jaya. He walks well on a lead and loves a quiet corner.', delay=12)
        smooth_scroll(page, 0, 1500); page.wait_for_timeout(800)
    elif name == 'dup':
        page.set_input_files('#files', [REUSED])
        page.wait_for_selector('.flag', timeout=60000); smooth_scroll(page, 0, 600); page.wait_for_timeout(500)
    elif name == 'how':
        page.goto(URL + '#/how'); page.wait_for_selector('.flow'); page.wait_for_timeout(2500)
        y = page.evaluate("[...document.querySelectorAll('.panel')][1].getBoundingClientRect().top + scrollY - 40"); smooth_scroll(page, y, 2500)
    elif name == 'safeguards':
        y = page.evaluate("[...document.querySelectorAll('.panel')][2].getBoundingClientRect().top + scrollY - 40"); smooth_scroll(page, y, 1800)
    elif name == 'close':
        page.goto(URL + '#/'); page.wait_for_selector('.feature img')

with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True)
    ctx = b.new_context(viewport={'width': 1280, 'height': 720}, record_video_dir=OUT, record_video_size={'width': 1280, 'height': 720}, device_scale_factor=1)
    page = ctx.new_page(); t_open = time.time()
    page.goto(URL); page.evaluate('localStorage.clear()'); page.goto(URL + '#/'); page.wait_for_selector('.feature img')
    page.evaluate("import('./js/photo.js').then(m => m.loadPhotoModel())"); page.wait_for_timeout(1500)
    starts = []
    for s, d in zip(SCENES, durs):
        t0 = time.time(); starts.append(t0 - t_open); act(page, s['do'])
        left = d - (time.time() - t0)
        if left > 0: page.wait_for_timeout(int(left * 1000))
        else: print('scene', s['do'], 'ran', round(-left, 1), 's over its narration')
    total = time.time() - t_open; vid = page.video.path(); ctx.close(); b.close()

# Narration: each clip placed at its scene's start time.
inputs, filt = [], []
for i, st in enumerate(starts):
    inputs += ['-i', f'{OUT}/s{i}.wav']; filt.append(f'[{i}:a]adelay={int(st * 1000)}|{int(st * 1000)}[a{i}]')
filt.append(''.join(f'[a{i}]' for i in range(len(starts))) + f'amix=inputs={len(starts)}:normalize=0[a]')
subprocess.run([FF, '-y', '-loglevel', 'error', *inputs, '-filter_complex', ';'.join(filt), '-map', '[a]', '-t', str(total), f'{OUT}/voice.wav'], check=True)
lead = starts[0] - 0.3   # trim the loading moments before the first scene
final = os.path.join(HERE, 'days-until-home.mp4')
subprocess.run([FF, '-y', '-loglevel', 'error', '-ss', str(lead), '-i', vid, '-ss', str(lead), '-i', f'{OUT}/voice.wav',
                '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p', '-r', '30',
                '-c:a', 'aac', '-b:a', '160k', '-shortest', '-movflags', '+faststart', final], check=True)
out = subprocess.run([FF, '-i', final], capture_output=True, text=True).stderr
print([l.strip() for l in out.splitlines() if 'Duration' in l])
