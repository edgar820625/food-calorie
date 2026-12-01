"""Tip-Adapter(免訓練版,Zhang et al., ECCV 2022)。

logits = 100·f·Tᵀ + α·exp(−β(1 − f·Kᵀ))·L
K:快取的 train 圖片向量,L:對應的 one-hot 標籤,T:類別文字向量。
α、β 用 train 內切出的驗證集挑選(快取只用剩下的部分),最後以完整 train 當快取評估 test。

範例:
    python -m training.tip_adapter --model vitb32 --per-class 100
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np

from retrieval.clip_model import MODELS, load_clip
from retrieval.food101 import CLASSES
from training.common import feature_path, holdout_split, load_features, save_json, topk_accuracy
from training.eval_zeroshot import get_text_embeddings


def tip_logits(f, T, K, L, alpha: float, beta: float, chunk: int = 2048) -> np.ndarray:
    out = []
    for i in range(0, len(f), chunk):
        fi = f[i : i + chunk]
        affinity = np.exp(-beta * (1.0 - fi @ K.T))
        out.append(100.0 * fi @ T.T + alpha * affinity @ L)
    return np.concatenate(out)


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    L = np.zeros((len(y), num_classes), dtype=np.float32)
    L[np.arange(len(y)), y] = 1.0
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vitb32", choices=sorted(MODELS))
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--betas", type=float, nargs="+", default=[1.0, 3.0, 5.5, 8.0])
    args = ap.parse_args()

    C = len(CLASSES)
    x, y = load_features(feature_path(args.model, "train", args.per_class))
    x_te, y_te = load_features(feature_path(args.model, "test"))
    T = get_text_embeddings(load_clip(args.model), "en")

    tr, va = holdout_split(y)
    K, L = x[tr], one_hot(y[tr], C)
    search = []
    for a, b in itertools.product(args.alphas, args.betas):
        acc = topk_accuracy(tip_logits(x[va], T, K, L, a, b), y[va])
        search.append({"alpha": a, "beta": b, **acc})
    best = max(search, key=lambda r: r["top1"])
    print(f"best alpha={best['alpha']} beta={best['beta']} val top1={best['top1']:.4f}")

    test = topk_accuracy(tip_logits(x_te, T, x, one_hot(y, C), best["alpha"], best["beta"]), y_te)
    zeroshot = topk_accuracy(x_te @ T.T, y_te)
    print(f"zero-shot top1={zeroshot['top1']:.4f}  tip-adapter top1={test['top1']:.4f}")
    save_json({"model": args.model, "train_per_class": args.per_class, "val_search": search,
               "best": {"alpha": best["alpha"], "beta": best["beta"]},
               "test": test, "zeroshot_test": zeroshot},
              f"tip_adapter_{args.model}_n{args.per_class}.json")


if __name__ == "__main__":
    main()
