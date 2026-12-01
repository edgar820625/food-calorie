// 在瀏覽器執行 CLIP(transformers.js + ONNX Runtime Web)。圖片與文字模型分開、用到才下載。
//
// transformers.js 依序嘗試多個 CDN(某些網路連不到 jsdelivr)。ONNX Runtime 的 wasm 預設也從 jsdelivr 下載,
// 所以要把 wasmPaths 指到成功載入的同一個 CDN。
const VERSION = "3.8.1";
const CDNS = [
  `https://cdn.jsdelivr.net/npm/@huggingface/transformers@${VERSION}/dist/`,
  `https://unpkg.com/@huggingface/transformers@${VERSION}/dist/`,
];

let lib = null;
async function transformers() {
  if (lib) return lib;
  let lastErr;
  for (const base of CDNS) {
    try {
      const mod = await import(`${base}transformers.min.js`);
      mod.env.backends.onnx.wasm.wasmPaths = base;
      lib = mod;
      return lib;
    } catch (err) {
      console.warn(`transformers.js 從 ${base} 載入失敗`, err);
      lastErr = err;
    }
  }
  throw new Error(`無法從任何 CDN 載入 transformers.js(${lastErr?.message ?? lastErr})`);
}

let vision = null, text = null;

function progressHandler(label, onProgress) {
  const files = new Map();
  return (p) => {
    if (p.status === "progress" && p.total) {
      files.set(p.file, [p.loaded, p.total]);
      let loaded = 0, total = 0;
      for (const [l, t] of files.values()) { loaded += l; total += t; }
      onProgress?.(`${label}下載中 ${(loaded / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB`);
    }
  };
}

// 載入失敗時清掉快取的 promise,讓下一次查詢可以重試
function memo(getter, setter, factory) {
  if (!getter()) setter(factory().catch((err) => { setter(null); throw err; }));
  return getter();
}

export function loadVision(modelId, dtype, onProgress) {
  return memo(() => vision, (v) => { vision = v; }, async () => {
    const T = await transformers();
    const cb = progressHandler("圖片模型", onProgress);
    const [processor, model] = await Promise.all([
      T.AutoProcessor.from_pretrained(modelId, { progress_callback: cb }),
      T.CLIPVisionModelWithProjection.from_pretrained(modelId, { dtype, progress_callback: cb }),
    ]);
    return { T, processor, model };
  });
}

export function loadText(modelId, dtype, onProgress) {
  return memo(() => text, (v) => { text = v; }, async () => {
    const T = await transformers();
    const cb = progressHandler("文字模型", onProgress);
    const [tokenizer, model] = await Promise.all([
      T.AutoTokenizer.from_pretrained(modelId, { progress_callback: cb }),
      T.CLIPTextModelWithProjection.from_pretrained(modelId, { dtype, progress_callback: cb }),
    ]);
    return { tokenizer, model };
  });
}

// cfg.dtype = { vision: "q8", text: "q4" }(由 training/export_web.py 依實測結果寫入 meta.json)
export async function encodeImage(cfg, blob, onProgress) {
  const { T, processor, model } = await loadVision(cfg.id, cfg.dtype.vision, onProgress);
  const image = await T.RawImage.fromBlob(blob);
  const inputs = await processor(image);
  const { image_embeds } = await model(inputs);
  return Float32Array.from(image_embeds.data);
}

export async function encodeText(cfg, query, onProgress) {
  const { tokenizer, model } = await loadText(cfg.id, cfg.dtype.text, onProgress);
  const inputs = tokenizer([query], { padding: true, truncation: true });
  const { text_embeds } = await model(inputs);
  return Float32Array.from(text_embeds.data);
}
