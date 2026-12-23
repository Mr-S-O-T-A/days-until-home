// Runs the photo model (MobileNetV3 + appeal head, exported to ONNX) in the browser.
// Returns an appeal score on the Pawpularity scale and a unit-length fingerprint for duplicate checks.
/* global ort */
let session = null;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225], N = 224;

export async function loadPhotoModel() {
  if (session) return session;
  ort.env.wasm.wasmPaths = new URL('../vendor/', import.meta.url).href;
  ort.env.wasm.numThreads = 1;   // static hosts don't send the headers multi-threading needs
  session = await ort.InferenceSession.create(new URL('../model/photo.onnx', import.meta.url).href, { executionProviders: ['wasm'] });
  return session;
}

export function readImage(file) {
  return new Promise((resolve, reject) => {
    if (!file.type.startsWith('image/')) return reject(new Error(`${file.name} is not an image. Add a JPG, PNG or WebP photo.`));
    if (file.size > 15e6) return reject(new Error(`${file.name} is larger than 15 MB. Add a smaller photo.`));
    const url = URL.createObjectURL(file), img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`${file.name} could not be opened as a photo.`));
    img.src = url;
  });
}

// Stretch to 224x224 like the training transform (Resize((224,224))), then normalise to CHW float32.
function toTensor(img) {
  const c = document.createElement('canvas'); c.width = N; c.height = N;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  g.drawImage(img, 0, 0, N, N);
  const px = g.getImageData(0, 0, N, N).data, out = new Float32Array(3 * N * N);
  for (let i = 0; i < N * N; i++) for (let ch = 0; ch < 3; ch++) out[ch * N * N + i] = (px[i * 4 + ch] / 255 - MEAN[ch]) / STD[ch];
  return new ort.Tensor('float32', out, [1, 3, N, N]);
}

export async function scorePhoto(img) {
  const s = await loadPhotoModel();
  const r = await s.run({ image: toTensor(img) });
  return { score: r.score.data[0], fingerprint: Array.from(r.embedding.data) };
}

export function similarity(a, b) { let d = 0; for (let i = 0; i < a.length; i++) d += a[i] * b[i]; return d; }

// Small JPEG copy of a photo to keep with a locally created appeal.
export function thumbnail(img, max = 480) {
  const k = Math.min(1, max / Math.max(img.naturalWidth, img.naturalHeight));
  const c = document.createElement('canvas'); c.width = Math.round(img.naturalWidth * k); c.height = Math.round(img.naturalHeight * k);
  c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.8);
}
