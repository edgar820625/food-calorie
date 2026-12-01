"""Food-101 零樣本分類基準(Top-1 / Top-5),英文與中文 prompt。

範例:
    python -m training.eval_zeroshot --model vitb32
    python -m training.eval_zeroshot --model xlmr-b32 --langs en zh
"""
from __future__ import annotations

import argparse

import numpy as np

from retrieval.clip_model import MODELS, class_text_embeddings, load_clip
from retrieval.food101 import CLASSES, class_prompts
from training.common import (feature_path, load_features, per_class_accuracy, save_json,
                             text_path, topk_accuracy)


def get_text_embeddings(enc, lang: str) -> np.ndarray:
    """類別文字向量,算過就從快取讀。"""
    path = text_path(enc.key, lang)
    if path.exists():
        return np.load(path)
    T = class_text_embeddings(enc, [class_prompts(c, lang) for c in CLASSES])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, T)
    return T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vitb32", choices=sorted(MODELS))
    ap.add_argument("--langs", nargs="+", default=["en"], choices=["en", "zh"])
    ap.add_argument("--features", default=None, help="預設為該模型的 test 特徵")
    args = ap.parse_args()

    feats, labels = load_features(args.features or feature_path(args.model, "test"))
    enc = load_clip(args.model)

    results = {"model": args.model, "pretrained": MODELS[args.model], "n_test": int(len(labels))}
    for lang in args.langs:
        if lang == "zh" and not enc.multilingual:
            print(f"[略過] {args.model} 不是多語言模型,中文 prompt 沒有意義")
            continue
        T = get_text_embeddings(enc, lang)
        scores = feats @ T.T
        acc = topk_accuracy(scores, labels)
        pc = per_class_accuracy(scores.argmax(1), labels, len(CLASSES))
        worst = np.argsort(pc)[:10]
        results[lang] = {
            **acc,
            "worst10": [{"class": CLASSES[i], "acc": round(float(pc[i]), 4)} for i in worst],
        }
        print(f"[{lang}] top1={acc['top1']:.4f} top5={acc['top5']:.4f}")

    save_json(results, f"zeroshot_{args.model}.json")


if __name__ == "__main__":
    main()
