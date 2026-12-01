// 純函式:與 retrieval/fusion.py、retrieval/index.py、nutrition/per100g.py 對應。不碰 DOM。

export function l2normalize(v) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  const n = Math.max(Math.sqrt(s), 1e-12);
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

// q = normalize(α·normalize(img) + (1−α)·normalize(text));只有一種時直接用該模態
export function fuseQuery(img, text, alpha) {
  if (!img && !text) throw new Error("need image or text");
  if (!text) return l2normalize(img);
  if (!img) return l2normalize(text);
  const a = l2normalize(img), b = l2normalize(text);
  const q = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) q[i] = alpha * a[i] + (1 - alpha) * b[i];
  return l2normalize(q);
}

// 項目分數 = w·(q·img_i) + (1−w)·(q·text_i)。textMat/imgMat 為攤平的 (N, D)
export function scoreItems(q, textMat, imgMat, w, n) {
  const d = q.length, out = new Float32Array(n);
  for (let r = 0; r < n; r++) {
    let st = 0, si = 0;
    const o = r * d;
    for (let i = 0; i < d; i++) {
      st += q[i] * textMat[o + i];
      if (imgMat) si += q[i] * imgMat[o + i];
    }
    out[r] = imgMat ? w * si + (1 - w) * st : st;
  }
  return out;
}

// 食譜分數 = w·(q·所屬類別圖片原型) + (1−w)·(q·食譜文字)。recipeClass[i] = 第 i 道食譜的類別索引
// 與 training/eval_nutrition5k.py 的 Predictor 相同
export function scoreRecipes(q, recipeText, classImg, recipeClass, w) {
  const d = q.length, nClass = classImg.length / d;
  const protoScore = new Float32Array(nClass);
  for (let c = 0; c < nClass; c++) {
    let s = 0;
    for (let i = 0; i < d; i++) s += q[i] * classImg[c * d + i];
    protoScore[c] = s;
  }
  const out = new Float32Array(recipeClass.length);
  for (let r = 0; r < recipeClass.length; r++) {
    let s = 0;
    if (recipeText) for (let i = 0; i < d; i++) s += q[i] * recipeText[r * d + i];
    out[r] = w * protoScore[recipeClass[r]] + (1 - w) * s;
  }
  return out;
}

export function softmax(scores, temperature = 100) {
  let m = -Infinity;
  for (const s of scores) m = Math.max(m, s * temperature);
  const e = Array.from(scores, (s) => Math.exp(s * temperature - m));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / z);
}

export function topk(scores, k) {
  return Array.from(scores, (s, i) => [s, i])
    .sort((a, b) => b[0] - a[0])
    .slice(0, k)
    .map(([s, i]) => ({ index: i, score: s }));
}

// int8 量化向量還原:x ≈ q·scale(每列一個 scale)
export function dequantizeRows(q, scale, dim) {
  const out = new Float32Array(q.length);
  for (let r = 0; r < scale.length; r++) {
    const o = r * dim;
    for (let i = 0; i < dim; i++) out[o + i] = q[o + i] * scale[r];
  }
  return out;
}

// 「先翻譯再編碼」:字典內的中文菜名換成英文(長的別名先比對)
export function buildAliasTable(classes) {
  const pairs = [];
  for (const c of classes) for (const a of c.aliases) pairs.push([a, c.en]);
  return pairs.sort((x, y) => y[0].length - x[0].length);
}

export function translateZh(query, aliasTable) {
  let out = query;
  for (const [alias, en] of aliasTable) {
    if (out.includes(alias)) out = out.split(alias).join(` ${en} `);
  }
  return out.split(/\s+/).filter(Boolean).join(" ");
}

export const hasCJK = (s) => /[㐀-鿿]/.test(s);

// 去掉中文字與標點(全形、半形),保留英文(字典翻譯出的菜名)
export const stripCJK = (s) =>
  s.replace(/[　-〿㐀-鿿＀-￯,.!?;:]+/g, " ").split(/\s+/).filter(Boolean).join(" ");

// 判斷查詢是否可能不在資料庫(門檻由 training/eval_multilingual.py 估計,寫在 meta.ood)
//   text:  "none" | "known" | "unknown"(字典翻不完的中文,或英文分數低於門檻)
//   image: 圖片單獨查詢的 top-1 類別分數(沒有照片時為 null)
// 有可信的文字時以文字為準;否則看圖片。回傳 { warn, reason }
export function assessScope({ text, imageScore }, ood) {
  if (text === "known") return { warn: false, reason: null };
  if (imageScore !== null && imageScore !== undefined) {
    if (imageScore < ood.image_threshold) return { warn: true, reason: "image" };
    return { warn: false, reason: null };
  }
  if (text === "unknown") return { warn: true, reason: "text" };
  return { warn: false, reason: null };
}

// top-k 每 100 g 的加權平均與範圍(對應 nutrition.per100g.aggregate_topk)
export function aggregateTopk(values, weights) {
  if (!values.length) throw new Error("values must not be empty");
  const w = weights ?? values.map(() => 1);
  const s = w.reduce((a, b) => a + b, 0);
  const ws = s === 0 ? values.map(() => 1 / values.length) : w.map((x) => x / s);
  const keys = ["kcal", "protein_g", "fat_g", "carb_g"];
  const mean = Object.fromEntries(keys.map((k) => [k, values.reduce((a, v, i) => a + (v[k] ?? 0) * ws[i], 0)]));
  const kcals = values.map((v) => v.kcal);
  return { mean, kcalMin: Math.min(...kcals), kcalMax: Math.max(...kcals) };
}

export function intakeKcal(per100, grams) {
  if (grams < 0) throw new Error("grams must be >= 0");
  return (per100 * grams) / 100;
}

// 快捷鈕:人份數缺失時不給「1 人份」;成品總重缺失時不給「整份食譜」
export function portionOptions(cookedG, servings) {
  const opts = [];
  if (cookedG && servings > 0) opts.push(["1 人份", Math.round((cookedG / servings) * 10) / 10]);
  opts.push(["100 g", 100], ["200 g", 200], ["300 g", 300]);
  if (cookedG) opts.push(["整份食譜", Math.round(cookedG * 10) / 10]);
  return opts;
}
