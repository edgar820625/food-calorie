"""Linear probe:在凍結的 CLIP 圖片向量上訓練邏輯迴歸。C 只用 train 內的驗證集挑選。

範例:
    python -m training.linear_probe --model vitb32 --per-class 100
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression

from retrieval.clip_model import MODELS
from training.common import feature_path, holdout_split, load_features, save_json, topk_accuracy


def fit(x, y, C: float) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=2000).fit(x, y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vitb32", choices=sorted(MODELS))
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--Cs", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0, 10.0])
    args = ap.parse_args()

    x, y = load_features(feature_path(args.model, "train", args.per_class))
    x_te, y_te = load_features(feature_path(args.model, "test"))
    tr, va = holdout_split(y)

    search = []
    for C in args.Cs:
        clf = fit(x[tr], y[tr], C)
        acc = topk_accuracy(clf.predict_proba(x[va]), y[va])
        search.append({"C": C, **acc})
        print(f"C={C:<6} val top1={acc['top1']:.4f}")
    best_C = max(search, key=lambda r: r["top1"])["C"]

    clf = fit(x, y, best_C)
    test = topk_accuracy(clf.predict_proba(x_te), y_te)
    print(f"best C={best_C} test top1={test['top1']:.4f} top5={test['top5']:.4f}")
    save_json({"model": args.model, "train_per_class": args.per_class, "val_search": search,
               "best_C": best_C, "test": test}, f"linear_probe_{args.model}_n{args.per_class}.json")


if __name__ == "__main__":
    main()
