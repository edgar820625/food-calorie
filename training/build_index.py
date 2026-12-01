"""建立 Food-101 類別索引(文字向量 + train 圖片原型),並對項目端圖片權重 w_img 做消融。

範例:
    python -m training.build_index --model vitb32 --per-class 100
"""
from __future__ import annotations

import argparse

import numpy as np

from retrieval.clip_model import MODELS, load_clip
from retrieval.food101 import CLASSES
from retrieval.fusion import l2_normalize
from retrieval.index import DishIndex
from training.common import INDEX_DIR, feature_path, load_features, save_json, topk_accuracy
from training.eval_zeroshot import get_text_embeddings


def class_prototypes(feats: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    protos = np.stack([feats[labels == c].mean(axis=0) for c in range(num_classes)])
    return l2_normalize(protos)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vitb32", choices=sorted(MODELS))
    ap.add_argument("--per-class", type=int, default=100, help="對應 extract_features 的 train 抽樣數")
    ap.add_argument("--lang", default="en", choices=["en", "zh"])
    ap.add_argument("--w-img", type=float, default=0.5, help="存檔索引使用的項目端圖片權重")
    args = ap.parse_args()

    tr_feats, tr_labels = load_features(feature_path(args.model, "train", args.per_class))
    missing = set(range(len(CLASSES))) - set(np.unique(tr_labels).tolist())
    if missing:
        raise RuntimeError(f"train 特徵缺少類別:{sorted(missing)[:10]}")
    protos = class_prototypes(tr_feats, tr_labels, len(CLASSES))
    T = get_text_embeddings(load_clip(args.model), args.lang)

    index = DishIndex(CLASSES, text_vecs=T, img_vecs=protos, w_img=args.w_img)
    out = INDEX_DIR / f"food101_{args.model}_{args.lang}.npz"
    index.save(out)
    print(f"索引已存到 {out}")

    # 消融:圖片查詢對不同 w_img 的分類表現(w_img=0 等於零樣本,=1 等於最近類別原型)
    te_feats, te_labels = load_features(feature_path(args.model, "test"))
    ablation = []
    for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
        index.set_image_weight(w)
        scores, ids = index.search_batch(te_feats, len(CLASSES))
        full = np.empty_like(scores)
        np.put_along_axis(full, ids, scores, axis=1)
        acc = topk_accuracy(full, te_labels)
        ablation.append({"w_img": w, **acc})
        print(f"w_img={w:.2f} top1={acc['top1']:.4f} top5={acc['top5']:.4f}")

    save_json({"model": args.model, "lang": args.lang, "train_per_class": args.per_class,
               "ablation_w_img": ablation}, f"index_ablation_{args.model}_{args.lang}.json")


if __name__ == "__main__":
    main()
