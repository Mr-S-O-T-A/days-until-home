# Narrates scenes.json with Kokoro (Apache 2.0), run locally. Writes build/s<i>.wav.
# Setup: python -m venv voice/.venv, pip install kokoro-onnx soundfile, and put kokoro-v1.0.onnx and voices-v1.0.bin
# (github.com/thewh1teagle/kokoro-onnx, release model-files-v1.0) in voice/.
import json, os
import soundfile as sf
from kokoro_onnx import Kokoro
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(os.path.join(HERE, 'build'), exist_ok=True)
VOICE, SPEED = 'af_heart', 1.0
FIX = {'ɹˈɪŋdʒɪt': 'ɹˈɪŋɡɪt'}      # "ringgit" has a hard g
k = Kokoro(os.path.join(HERE, 'voice/kokoro-v1.0.onnx'), os.path.join(HERE, 'voice/voices-v1.0.bin'))
def speak(text, voice=VOICE):
    p = k.tokenizer.phonemize(text, 'en-us')
    for a, b in FIX.items(): p = p.replace(a, b)
    return k.create(p, voice=voice, speed=SPEED, is_phonemes=True)
if __name__ == '__main__':
    for i, s in enumerate(json.load(open(os.path.join(HERE, 'scenes.json')))):
        a, sr = speak(s['say']); sf.write(os.path.join(HERE, f'build/s{i}.wav'), a, sr); print(i, s['do'], round(len(a) / sr, 1), 's', flush=True)
