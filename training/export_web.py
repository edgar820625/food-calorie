"""把索引與營養資料匯出成靜態檔,給 GitHub Pages 純前端版(docs/)使用。

輸出到 docs/data/:
    meta.json            設定、類別名稱與中文別名、檔案清單
    class_text.f32.bin   類別文字向量 (101, D) float32
    class_img.f32.bin    類別圖片原型 (101, D) float32
    recipes.json         食譜(熱量、食材表、連結;做法預設不匯出,見 --include-steps)
    recipe_text.i8.bin   食譜文字向量,int8 量化 (N, D)
    recipe_scale.f32.bin 每列的量化比例 (N,)

範例:
    python -m training.export_web --per-class 100
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from retrieval.food101 import CLASSES, ZH_NAMES, en_name
from training.common import ROOT, feature_path, load_features

WEB_DATA = ROOT / "docs" / "data"
BROWSER_MODEL = "Xenova/clip-vit-base-patch32"
# 依 check_browser_parity 實測選擇(test 303 張):
#   圖片 q8(89 MB):top-1 80.9%(fp32 為 84.2%)
#   文字 q4(126 MB):與 fp32 cosine 平均 0.983;q8 文字模型量化失真太大(cosine 最低 0.61),不可用
BROWSER_DTYPES = {"vision": "q8", "text": "q4"}


def quantize_int8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每列對稱量化:q = round(x / s),s = max|x| / 127。還原 x ≈ q·s。"""
    scale = np.abs(x).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.round(x / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def write_bin(arr: np.ndarray, name: str) -> dict:
    path = WEB_DATA / name
    arr = np.ascontiguousarray(arr)
    arr.tofile(path)   # 小端序,與瀏覽器 TypedArray 相同(x86/ARM 皆為小端)
    return {"file": name, "dtype": str(arr.dtype), "shape": list(arr.shape)}


def export_recipes(db_path: Path, text_vecs_path: Path | None, include_steps: bool) -> tuple[list, dict]:
    if not db_path.exists():
        return [], {}
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    recipes = []
    for r in conn.execute("SELECT * FROM recipes ORDER BY id"):
        ings = [{
            "line": i["line"], "name": i["name"], "grams": i["grams"], "kcal": i["kcal"],
            "fdc": i["fdc_desc"], "status": i["status"],
        } for i in conn.execute("SELECT * FROM ingredients WHERE recipe_id = ? ORDER BY pos", (r["id"],))]
        rec = {
            "id": r["id"], "title": r["title"], "class": r["class"], "link": r["link"],
            "servings": r["servings"], "cooked_g": r["cooked_g"],
            "total": {"kcal": r["kcal"], "protein_g": r["protein_g"], "fat_g": r["fat_g"], "carb_g": r["carb_g"]},
            "per100": {"kcal": r["kcal_100g"], "protein_g": r["protein_100g"],
                       "fat_g": r["fat_100g"], "carb_g": r["carb_100g"]},
            "ingredients": ings,
        }
        if include_steps:
            rec["steps"] = [s["text"] for s in conn.execute(
                "SELECT text FROM steps WHERE recipe_id = ? ORDER BY pos", (r["id"],))]
        recipes.append(rec)
    files = {}
    if recipes and text_vecs_path and text_vecs_path.exists():
        data = np.load(text_vecs_path)
        ids = [int(x) for x in data["labels"]]
        if ids != [r["id"] for r in recipes]:
            raise RuntimeError("食譜索引與資料庫的食譜不一致,請重跑 build_recipe_index")
        q, s = quantize_int8(data["text_vecs"].astype(np.float32))
        files["recipe_text"] = write_bin(q, "recipe_text.i8.bin")
        files["recipe_scale"] = write_bin(s, "recipe_scale.f32.bin")
    return recipes, files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=None, help="類別索引 .npz,預設 data/index/food101_vitb32_en.npz")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--db", default=str(ROOT / "recipes.db"))
    ap.add_argument("--w-img", type=float, default=0.5, help="項目端圖片權重,依 build_index 消融結果設定")
    ap.add_argument("--alpha", type=float, default=0.6, help="查詢端圖文融合權重")
    # 依 Nutrition5k 評估(train 選擇):全食譜檢索 + k=10 優於「先選類別 + k=3」(test MAE 86 vs 119)
    ap.add_argument("--top-k", type=int, default=10, help="平均幾道最相似的食譜")
    # 「可能不在資料庫」門檻,依 training/eval_multilingual.py(results/multilingual_eval.json):
    #   圖片:Food-101 test 第 5 百分位(瀏覽器 q8 模型),Nutrition5k 餐盤有 77.7% 低於此值
    #   英文文字:in-scope / out-of-scope 中位數(0.82 / 0.66)的中點,避免同義改寫被誤判
    ap.add_argument("--ood-image-thr", type=float, default=0.4194)
    ap.add_argument("--ood-text-thr", type=float, default=0.74)
    ap.add_argument("--include-steps", action="store_true",
                    help="匯出做法全文。公開網站前請先確認 RecipeNLG 授權是否允許再散布")
    args = ap.parse_args()

    from retrieval.index import DishIndex
    from training.common import INDEX_DIR

    index_path = Path(args.index) if args.index else INDEX_DIR / "food101_vitb32_en.npz"
    if not index_path.exists():
        raise SystemExit(f"{index_path} 不存在,請先執行 python -m training.build_index")
    idx = DishIndex.load(index_path)
    if idx.labels != CLASSES or idx.img_vecs is None:
        raise SystemExit("類別索引格式不符(需含 101 類文字向量與圖片原型)")

    WEB_DATA.mkdir(parents=True, exist_ok=True)
    files = {
        "class_text": write_bin(idx.text_vecs.astype(np.float32), "class_text.f32.bin"),
        "class_img": write_bin(idx.img_vecs.astype(np.float32), "class_img.f32.bin"),
    }
    recipes, rfiles = export_recipes(Path(args.db), INDEX_DIR / "recipes_vitb32.npz", args.include_steps)
    files.update(rfiles)
    (WEB_DATA / "recipes.json").write_text(json.dumps(recipes, ensure_ascii=False), encoding="utf-8")

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {"id": BROWSER_MODEL, "dtype": BROWSER_DTYPES, "dim": int(idx.dim)},
        "alpha": args.alpha, "w_img": args.w_img, "temperature": 100.0,
        "top_k": args.top_k,          # 熱量平均用的食譜數(預設不限類別)
        "top_classes": 3,             # 顯示幾個辨識候選
        "ood": {"image_threshold": args.ood_image_thr, "text_threshold": args.ood_text_thr},
        "classes": [{"id": c, "en": en_name(c), "zh": ZH_NAMES[c][0], "aliases": ZH_NAMES[c]} for c in CLASSES],
        "files": files,
        "recipes": {"count": len(recipes), "has_vectors": "recipe_text" in files,
                    "has_steps": args.include_steps},
    }
    (WEB_DATA / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已匯出到 {WEB_DATA}:{len(CLASSES)} 類、{len(recipes)} 筆食譜")


if __name__ == "__main__":
    main()
