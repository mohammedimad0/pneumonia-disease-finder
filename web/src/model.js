import "@tensorflow/tfjs-backend-webgl";
import "@tensorflow/tfjs-backend-cpu";
import { backend, env, ready, setBackend, tensor, tidy, zeros } from "@tensorflow/tfjs-core";
import { loadGraphModel } from "@tensorflow/tfjs-converter";

const SIZE = 224;
let loading;

export function loadModel() {
  loading ??= (async () => {
    if (!(await setBackend("webgl").catch(() => false))) await setBackend("cpu");
    await ready();
    const model = await loadGraphModel("./model/model.json");
    await prepare(model);
    return model;
  })().catch((e) => { loading = null; throw e; });   // allow another try after a network failure
  return loading;
}

/** Compile the graphics card programs in the background. Done during the first X-ray, it froze a Windows PC for 10 seconds. */
async function prepare(model) {
  if (!backend().checkCompileCompletionAsync) return;    // the cpu backend has nothing to compile
  env().set("ENGINE_COMPILE_ONLY", true);
  try {
    tidy(() => { model.execute(zeros([1, SIZE, SIZE, 1])); });
    await backend().checkCompileCompletionAsync();
    backend().getUniformLocations();
  } finally {
    env().set("ENGINE_COMPILE_ONLY", false);
  }
}

/** Resize one axis the way Pillow's BILINEAR does. Training used Pillow, and a browser's own scaling changed some answers. */
function resizeRows(src, width, height) {           // width -> SIZE for each row, result transposed (columns become rows)
  const out = new Uint8Array(SIZE * height), scale = width / SIZE, reach = Math.max(1, scale);
  for (let x = 0; x < SIZE; x++) {
    const mid = (x + 0.5) * scale;
    const from = Math.max(0, Math.trunc(mid - reach + 0.5)), to = Math.min(width, Math.trunc(mid + reach + 0.5));
    const weights = [];
    for (let k = from; k < to; k++) weights.push(1 - Math.abs(k + 0.5 - mid) / reach);
    const total = weights.reduce((a, b) => a + b, 0);
    for (let y = 0; y < height; y++) {
      let sum = 0;
      for (let k = from; k < to; k++) sum += src[y * width + k] * weights[k - from];
      out[x * height + y] = Math.round(sum / total);
    }
  }
  return out;
}

/** Picture -> 224x224 grey pixels, plus how colourful it was. */
function toGrey(img) {
  const fit = Math.min(1, 3000 / Math.max(img.width, img.height));   // keeps phone memory in check
  const w = Math.max(1, Math.round(img.width * fit)), h = Math.max(1, Math.round(img.height * fit));
  const canvas = Object.assign(document.createElement("canvas"), { width: w, height: h });
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillRect(0, 0, w, h);                          // black behind transparent pictures
  ctx.drawImage(img, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data, grey = new Uint8Array(w * h);
  let colour = 0;
  for (let i = 0; i < grey.length; i++) {
    const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2];
    grey[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
    colour += Math.max(r, g, b) - Math.min(r, g, b);
  }
  return { grey: Float32Array.from(resizeRows(resizeRows(grey, w, h), h, SIZE)), colour: colour / grey.length };
}

export async function examine(img) {
  // Some X-ray files carry a colour profile. Browsers apply it and shift the brightness; training did not.
  const file = await (await fetch(img.src)).blob();
  const { grey, colour } = toGrey(await createImageBitmap(file, { colorSpaceConversion: "none" }));
  // shortcut: only colour is checked, so a grey photo of anything else still gets a score; train a second model if that matters
  if (colour > 25) throw new Error("not-xray");

  const model = await loadModel();
  const out = tidy(() => model.execute(tensor(grey, [1, SIZE, SIZE, 1]), ["probability", "evidence"]
    .map((name) => model.modelSignature.outputs[name].name)));
  const [[score], evidence] = await Promise.all(out.map((t) => t.data()));
  out.forEach((t) => t.dispose());
  return { score, evidence };
}
