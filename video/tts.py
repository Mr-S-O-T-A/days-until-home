# Narrates scenes.json with Kokoro (Apache 2.0), run locally. Writes build/s<i>.wav.
# Setup: python -m venv voice/.venv, pip install kokoro-onnx soundfile, and put kokoro-v1.0.onnx and voices-v1.0.bin
# (github.com/thewh1teagle/kokoro-onnx, release model-files-v1.0) in voice/.
import json, os, re
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(os.path.join(HERE, 'build'), exist_ok=True)
VOICE, SPEED = 'af_heart', 1.0
FIX = {'ɹˈɪŋdʒɪt': 'ɹˈɪŋɡɪt'}      # "ringgit" has a hard g
k = Kokoro(os.path.join(HERE, 'voice/kokoro-v1.0.onnx'), os.path.join(HERE, 'voice/voices-v1.0.bin'))
PAUSE = 0.38                          # seconds between sentences

def sentence(text, voice):
    p = k.tokenizer.phonemize(text, 'en-us')
    for a, b in FIX.items(): p = p.replace(a, b)
    a, sr = k.create(p, voice=voice, speed=SPEED, is_phonemes=True, trim=False)   # the built-in trim clips quiet word endings
    n = int(.01 * sr); r = np.sqrt((a[:len(a) // n * n].reshape(-1, n) ** 2).mean(1)); on = np.where(r > .0015)[0]
    a = a[max(0, on[0] * n - int(.05 * sr)):min(len(a), (on[-1] + 1) * n + int(.12 * sr))].copy()
    f = int(.02 * sr); a[:f] *= np.linspace(0, 1, f); a[-f:] *= np.linspace(1, 0, f)
    return a, sr

def speak(text, voice=VOICE):         # one sentence at a time: long passages near the model's limit come out choppy
    out = []
    for t in re.split(r'(?<=[.?!])\s+', text.strip()):
        a, sr = sentence(t, voice); out += [a, np.zeros(int(PAUSE * sr), a.dtype)]
    return np.concatenate(out[:-1]), sr

if __name__ == '__main__':
    for i, s in enumerate(json.load(open(os.path.join(HERE, 'scenes.json')))):
        a, sr = speak(s['say']); sf.write(os.path.join(HERE, f'build/s{i}.wav'), a, sr); print(i, s['do'], round(len(a) / sr, 1), 's', flush=True)
