"""食譜層級索引:文字向量 = CLIP(標題 + 食材),圖片向量 = 所屬 Food-101 類別的圖片原型。

RecipeNLG 沒有圖片,所以同類別的食譜共用類別原型;圖片查詢先靠原型分到類別附近,
再由文字向量區分同類別內的不同食譜。

範例:
    python -m training.build_recipe_index --model vitb32 --per-class 100
"""
from __future__ import annotations

import argparse

import numpy as np

from db.store import connect
from retrieval.clip_model import MODELS, encode_texts, load_clip
from retrieval.food101 import CLASSES
from retrieval.index import DishIndex
from training.build_index import class_prototypes
from training.common import INDEX_DIR, ROOT, feature_path, load_features


def recipe_text(title: str, names: list[str]) -> str:
    # CLIP 文字上限 77 tokens,標題放最前面確保不被截掉
    return f"{title}. Ingredients: {', '.join(n for n in names if n)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vitb32", choices=sorted(MODELS))
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--db", default=str(ROOT / "recipes.db"))
    ap.add_argument("--w-img", type=float, default=0.5)
    args = ap.parse_args()

    conn = connect(args.db)
    rows = conn.execute("SELECT id, title, class FROM recipes ORDER BY id").fetchall()
    if not rows:
        raise SystemExit("資料庫沒有食譜,請先執行 python -m training.build_recipes")
    names = {rid: [] for rid, _, _ in rows}
    for rid, name in conn.execute("SELECT recipe_id, name FROM ingredients WHERE status = 'ok' ORDER BY recipe_id, pos"):
        names[rid].append(name)

    enc = load_clip(args.model)
    text_vecs = encode_texts(enc, [recipe_text(t, names[rid]) for rid, t, _ in rows])

    feats, labels = load_features(feature_path(args.model, "train", args.per_class))
    protos = class_prototypes(feats, labels, len(CLASSES))
    cls_idx = {c: i for i, c in enumerate(CLASSES)}
    img_vecs = np.stack([protos[cls_idx[c]] for _, _, c in rows])

    index = DishIndex([str(rid) for rid, _, _ in rows], text_vecs, img_vecs, w_img=args.w_img)
    out = INDEX_DIR / f"recipes_{args.model}.npz"
    index.save(out)
    print(f"{len(rows)} 筆食譜索引已存到 {out}")


if __name__ == "__main__":
    main()
