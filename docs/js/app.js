import {
  aggregateTopk, assessScope, buildAliasTable, dequantizeRows, fuseQuery, hasCJK, intakeKcal, l2normalize,
  portionOptions, scoreItems, scoreRecipes, softmax, stripCJK, topk, translateZh,
} from "./core.js";

const SHOWN_RECIPES = 3;   // 食譜分頁只列前幾道;熱量平均用 meta.top_k 道

// 模型程式(transformers.js,從 CDN 載入)延後到第一次查詢才載入:
// CDN 連不上時頁面其他部分仍可運作,並顯示可重試的錯誤訊息,而不是整頁沒反應。
let modelModule = null;
async function model() {
  if (!modelModule) {
    try {
      modelModule = await import("./model.js");
    } catch (err) {
      // model.js 是本站檔案,失敗通常是網站本身連不上;瀏覽器會記住失敗的模組,要重新整理才能重試
      throw new Error(`無法載入 model.js(${err.message}),請重新整理頁面再試`);
    }
  }
  return modelModule;
}

const $ = (id) => document.getElementById(id);

// 安全建立元素:文字一律用 textContent,食譜資料不會被當成 HTML
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) el.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

const fmt = (x, d = 0) => (x === null || x === undefined || Number.isNaN(x) ? "—" : Number(x).toFixed(d));

// selected = -1 表示「綜合」(不限類別,預設);0..n 表示只看某個候選類別的食譜
const state = { data: null, photo: null, q: null, classScores: null, recipeScores: null, selected: -1,
  candidates: [], recipes: [], recipeTab: 0 };

async function fetchBin(file, Type) {
  const r = await fetch(`data/${file}`);
  if (!r.ok) throw new Error(`無法載入 ${file}`);
  return new Type(await r.arrayBuffer());
}

async function loadData() {
  const res = await fetch("data/meta.json");
  if (!res.ok) throw new Error("找不到網站資料(data/meta.json),請先執行 python -m training.export_web");
  const meta = await res.json();
  const d = meta.model.dim;
  const classText = await fetchBin(meta.files.class_text.file, Float32Array);
  const classImg = await fetchBin(meta.files.class_img.file, Float32Array);
  const recipes = meta.recipes.count ? await (await fetch("data/recipes.json")).json() : [];
  let recipeText = null;
  if (meta.recipes.has_vectors) {
    const q = await fetchBin(meta.files.recipe_text.file, Int8Array);
    const s = await fetchBin(meta.files.recipe_scale.file, Float32Array);
    recipeText = dequantizeRows(q, s, d);
  }
  const classIndex = new Map(meta.classes.map((c, i) => [c.id, i]));
  const recipeClass = Int32Array.from(recipes, (r) => classIndex.get(r.class));
  return { meta, d, classText, classImg, recipes, recipeText, recipeClass, classIndex,
    aliases: buildAliasTable(meta.classes) };
}

function setStatus(msg) { $("status").textContent = msg; }

// ---------- 查詢 ----------

async function runQuery(ev) {
  ev?.preventDefault();
  const { data } = state;
  const raw = $("text").value.trim();
  if (!state.photo && !raw) { setStatus("請選擇照片或輸入菜名。"); return; }
  $("submit").disabled = true;
  const nClass = data.meta.classes.length, w = data.meta.w_img;
  const topScore = (v) => Math.max(...scoreItems(l2normalize(v), data.classText, data.classImg, w, nClass));
  try {
    const cfg = data.meta.model;
    const ood = data.meta.ood ?? { image_threshold: -Infinity, text_threshold: -Infinity };
    let img = null, txt = null, note = "", textStatus = "none";

    // 1. 文字:先用字典翻譯中文菜名。翻不完的中文是雜訊(CLIP 文字模型只懂英文),不送進模型
    let translated = null;
    if (raw) {
      translated = translateZh(raw, data.aliases);
      // 有翻到菜名時,剩下的中文多半是贅字(「我吃了一盤…」「好吃的…」),直接去掉
      if (translated !== raw && hasCJK(translated)) translated = stripCJK(translated);
      if (hasCJK(translated)) {
        textStatus = "unknown";
        if (!state.photo) {
          showNoMatch(raw);
          return;
        }
        note = `「${raw}」不在目前的菜名字典中,已忽略文字、只用照片辨識。`;
        translated = null;
      } else if (translated !== raw) {
        note = `已將查詢翻譯為:「${translated}」`;
      }
    }

    setStatus("載入模型程式…");
    const { encodeImage, encodeText } = await model();
    if (state.photo) {
      setStatus("載入圖片模型…");
      img = await encodeImage(cfg, state.photo, setStatus);
    }
    if (translated) {
      setStatus("載入文字模型…");
      txt = await encodeText(cfg, `a photo of ${translated}, a type of food.`, setStatus);
      textStatus = topScore(txt) >= ood.text_threshold ? "known" : "unknown";
    }

    // 2. 是否可能不在資料庫:有可信的文字以文字為準,否則看照片單獨的分數
    state.scope = assessScope({ text: textStatus, imageScore: img ? topScore(img) : null }, ood);

    setStatus("比對中…");
    const alpha = Number($("alpha").value);
    state.q = fuseQuery(img, txt, alpha);
    state.classScores = scoreItems(state.q, data.classText, data.classImg, w, nClass);
    const probs = softmax(state.classScores, data.meta.temperature);
    state.candidates = topk(state.classScores, data.meta.top_classes ?? 3).map((c) => ({ ...c, prob: probs[c.index] }));
    state.recipeScores = data.recipes.length
      ? scoreRecipes(state.q, data.recipeText, data.classImg, data.recipeClass, data.meta.w_img) : null;
    $("query-note").textContent = note;
    setStatus("");
    $("no-match").hidden = true;
    $("results").hidden = false;
    renderScopeWarning();
    selectCandidate(-1);
  } catch (err) {
    console.error(err);
    setStatus(`發生錯誤:${err.message}`);
  } finally {
    $("submit").disabled = false;
  }
}

// 純文字查詢、但菜名不在字典:不給可能錯誤的數字,直接說明
function showNoMatch(raw) {
  $("results").hidden = true;
  setStatus("");
  $("no-match").hidden = false;
  $("no-match").replaceChildren(
    h("h2", {}, "找不到這道菜"),
    h("p", {}, `目前的資料庫沒有「${raw}」。系統只收錄 Food-101 的 101 種菜色(以西式與部分亞洲菜為主),多數中式與台式菜尚未收錄。`),
    h("p", { class: "hint" }, "可以試試:上傳照片、改用英文描述(例如 beef noodle soup),或輸入相近的已收錄菜名(例如 炒飯、拉麵、水餃)。"),
  );
}

function renderScopeWarning() {
  const box = $("scope-warning");
  const s = state.scope;
  box.hidden = !s?.warn;
  if (!s?.warn) return;
  const msg = s.reason === "image"
    ? "這張照片和資料庫中的菜色都不太像,可能是尚未收錄的菜(例如多數中式、台式菜或自助餐混合餐盤)。下方熱量僅供參考,誤差可能很大。"
    : "這個描述和資料庫中的菜色都不太像,可能是尚未收錄的菜。下方熱量僅供參考,誤差可能很大。";
  box.replaceChildren(h("strong", {}, "可能不在資料庫中"), h("p", {}, msg));
}

function renderCandidates() {
  const { meta } = state.data;
  const all = h("button", {
    type: "button", class: "cand", role: "radio",
    "aria-checked": String(state.selected === -1), onclick: () => selectCandidate(-1),
  },
  h("span", { class: "name" }, "綜合"),
  h("span", { class: "en" }, "all recipes"),
  h("span", { class: "conf" }, `最相似的 ${meta.top_k} 道食譜`));
  $("candidates").replaceChildren(all, ...state.candidates.map((c, i) => {
    const cls = meta.classes[c.index];
    return h("button", {
      type: "button", class: "cand", role: "radio",
      "aria-checked": String(i === state.selected), onclick: () => selectCandidate(i),
    },
    h("span", { class: "name" }, cls.zh),
    h("span", { class: "en" }, cls.en),
    h("span", { class: "conf" }, `信心度 ${(c.prob * 100).toFixed(1)}%`));
  }));
}

// 取最相似的 top_k 道食譜(classIdx = null 時不限類別)。
// 食譜分數 = w·(q·類別原型) + (1−w)·(q·食譜文字),權重 = softmax(分數)。
// 預設不限類別:Nutrition5k 評估中優於「先選類別」(見 CLAUDE.md)。
function recipesFor(classIdx) {
  const { data, recipeScores } = state;
  if (!recipeScores) return [];
  const idx = [];
  for (let i = 0; i < data.recipes.length; i++) if (classIdx === null || data.recipeClass[i] === classIdx) idx.push(i);
  if (!idx.length) return [];
  const top = idx.sort((a, b) => recipeScores[b] - recipeScores[a]).slice(0, data.meta.top_k);
  const w = softmax(top.map((i) => recipeScores[i]), data.meta.temperature);
  return top.map((i, k) => ({ recipe: data.recipes[i], score: recipeScores[i], weight: w[k] }));
}

function selectCandidate(i) {
  state.selected = i;
  renderCandidates();
  state.recipes = recipesFor(i === -1 ? null : state.candidates[i].index);
  state.recipeTab = 0;
  renderNutrition();
  renderIntake();
  renderRecipes();
}

// ---------- 每 100 g ----------

function renderNutrition() {
  const box = $("nutrition");
  const label = state.selected === -1 ? "綜合" : state.data.meta.classes[state.candidates[state.selected].index].zh;
  if (!state.recipes.length) {
    const why = state.data.recipes.length ? `「${label}」目前沒有通過篩選的食譜。` : "營養資料尚未建立。";
    box.replaceChildren(h("h2", {}, "每 100 g 熱量"), h("p", { class: "empty" }, why));
    return;
  }
  const est = aggregateTopk(state.recipes.map((r) => r.recipe.per100), state.recipes.map((r) => r.weight));
  state.estimate = est;
  const m = est.mean;
  box.replaceChildren(
    h("h2", {}, `每 100 g 熱量 · ${label}`),
    h("div", { class: "big" }, fmt(m.kcal), h("small", {}, "kcal / 100 g")),
    h("p", { class: "range" }, `範圍 ${fmt(est.kcalMin)}–${fmt(est.kcalMax)} kcal(${state.recipes.length} 道相似食譜)`),
    h("div", { class: "macros" },
      macro("蛋白質", m.protein_g), macro("脂肪", m.fat_g), macro("碳水化合物", m.carb_g)),
  );
}

const macro = (k, v) => h("div", { class: "macro" }, h("div", { class: "v" }, `${fmt(v, 1)} g`), h("div", { class: "k" }, `${k} / 100 g`));

// ---------- 我吃了多少 ----------

function renderIntake() {
  const box = $("intake");
  box.hidden = !state.recipes.length;
  if (box.hidden) return;
  const r = state.recipes[state.recipeTab]?.recipe;
  $("portions").replaceChildren(...portionOptions(r?.cooked_g, r?.servings).map(([label, g]) =>
    h("button", { type: "button", onclick: () => { $("grams").value = g; updateIntake(); } },
      label === "整份食譜" || label === "1 人份" ? `${label}(${fmt(g)} g)` : label)));
  updateIntake();
}

function updateIntake() {
  const est = state.estimate;
  if (!est) return;
  const g = Math.max(0, Number($("grams").value) || 0);
  $("intake-total").replaceChildren(
    `約 `, h("b", {}, fmt(intakeKcal(est.mean.kcal, g))), ` kcal`,
    h("span", { class: "hint" }, `(範圍 ${fmt(intakeKcal(est.kcalMin, g))}–${fmt(intakeKcal(est.kcalMax, g))} kcal)`));
}

// ---------- 食譜 ----------

function renderRecipes() {
  const box = $("recipes");
  box.hidden = !state.recipes.length;
  if (box.hidden) return;
  const { classes } = state.data.meta;
  const zhOf = (id) => classes[state.data.classIndex.get(id)]?.zh ?? id;
  $("recipe-tabs").replaceChildren(...state.recipes.slice(0, SHOWN_RECIPES).map((x, i) =>
    h("button", {
      type: "button", role: "tab", "aria-selected": String(i === state.recipeTab),
      onclick: () => { state.recipeTab = i; renderRecipes(); renderIntake(); },
    }, `${i + 1}. ${zhOf(x.recipe.class)}`)));
  const x = state.recipes[state.recipeTab];
  const r = x.recipe;
  const total = r.total.kcal || 0;
  const rows = r.ingredients.filter((i) => ["ok", "ignored", "frying_oil"].includes(i.status)).map((i) => {
    const share = total > 0 && i.kcal ? i.kcal / total : 0;
    return h("tr", {},
      h("td", {}, i.line),
      h("td", { class: "num" }, i.grams ? `${fmt(i.grams)} g` : "—"),
      h("td", { class: "num" }, i.kcal !== null && i.kcal !== undefined ? fmt(i.kcal) : "—"),
      h("td", { class: "num" }, h("span", { class: "share" },
        h("i", { style: `width:${Math.round(share * 60)}px` }), `${fmt(share * 100)}%`)));
  });
  $("recipe-body").replaceChildren(
    h("h3", {}, r.title),
    h("div", { class: "recipe-meta" },
      h("span", {}, `類別 ${zhOf(r.class)}`),
      h("span", {}, `平均權重 ${fmt(x.weight * 100, 1)}%`),
      h("span", {}, `成品總重 約 ${fmt(r.cooked_g)} g`),
      h("span", {}, `整份 ${fmt(total)} kcal`),
      h("span", {}, `每 100 g ${fmt(r.per100.kcal)} kcal`),
      h("span", {}, r.servings ? `標示 ${fmt(r.servings)} 人份` : "未標示人份")),
    h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, h("th", {}, "食材"), h("th", { class: "num" }, "用量"),
        h("th", { class: "num" }, "熱量 kcal"), h("th", { class: "num" }, "占比"))),
      h("tbody", {}, rows))),
    r.steps?.length
      ? [h("h3", {}, "做法"), h("ol", { class: "steps" }, r.steps.map((s) => h("li", {}, s)))]
      : h("p", { class: "hint" }, "做法請見原始食譜。"),
    r.link ? h("p", {}, h("a", { href: /^https?:\/\//.test(r.link) ? r.link : `https://${r.link}`, target: "_blank", rel: "noopener noreferrer" }, "原始食譜連結")) : null,
  );
}

// ---------- 事件 ----------

function setPhoto(file) {
  state.photo = file || null;
  const img = $("preview");
  if (img.src) URL.revokeObjectURL(img.src);
  img.hidden = !file;
  $("clear-photo").hidden = !file;
  $("photo-label").textContent = file ? "📷 更換照片" : "📷 選擇照片";
  if (file) img.src = URL.createObjectURL(file);
  else img.removeAttribute("src");
}

async function init() {
  $("query-form").addEventListener("submit", runQuery);
  $("photo").addEventListener("change", (e) => setPhoto(e.target.files[0]));
  $("clear-photo").addEventListener("click", () => { $("photo").value = ""; setPhoto(null); });
  $("alpha").addEventListener("input", (e) => { $("alpha-out").textContent = e.target.value; });
  $("grams").addEventListener("input", updateIntake);
  $("submit").disabled = true;
  setStatus("載入資料…");
  try {
    state.data = await loadData();
    $("alpha").value = state.data.meta.alpha;
    $("alpha-out").textContent = state.data.meta.alpha;
    setStatus(state.data.recipes.length ? "" : "提示:營養資料尚未建立,目前只會顯示辨識結果。");
    $("submit").disabled = false;
  } catch (err) {
    console.error(err);
    setStatus(`資料載入失敗:${err.message}`);
  }
}

init();
