"""檢查瀏覽器版模型(transformers.js 用的 q8 ONNX)與 Python 版(open_clip fp32)向量是否一致。

網站的索引向量由 open_clip fp32 計算,查詢向量則在瀏覽器用 q8 ONNX 計算。
這支腳本用 onnxruntime 跑同一份 ONNX 檔,比較:
  1. 同一張圖 / 同一句文字的 cosine 相似度
  2. 零樣本準確率:q8 圖片 × fp32 類別文字(= 網站實際情況)vs 全 fp32

範例:
    python -m training.check_browser_parity --per-class 3
"""
from __future__ import annotations

import argparse

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download

from retrieval.clip_model import load_clip
from retrieval.food101 import CLASSES, class_prompts
from retrieval.fusion import l2_normalize
from training.common import DATA, feature_path, load_features, save_json, topk_accuracy
from training.eval_zeroshot import get_text_embeddings
from training.export_web import BROWSER_MODEL
from training.food101_hf import iter_images, shard_paths

ONNX_FILES = {"site": ("onnx/vision_model_quantized.onnx", "onnx/text_model_q4.onnx"),   # 網站實際使用
              "q8": ("onnx/vision_model_quantized.onnx", "onnx/text_model_quantized.onnx"),
              "fp32": ("onnx/vision_model.onnx", "onnx/text_model.onnx")}


def session(filename: str) -> ort.InferenceSession:
    return ort.InferenceSession(hf_hub_download(BROWSER_MODEL, filename), providers=["CPUExecutionProvider"])


def onnx_text(sess, enc, texts: list[str]) -> np.ndarray:
    ids = enc.tokenizer(texts).numpy().astype(np.int64)
    feeds = {"input_ids": ids}
    names = {i.name for i in sess.get_inputs()}
    if "attention_mask" in names:
        eot = ids.argmax(axis=1)
        feeds["attention_mask"] = (np.arange(ids.shape[1])[None, :] <= eot[:, None]).astype(np.int64)
    return l2_normalize(sess.run(["text_embeds"], feeds)[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=3, help="從 test 每類 10 張的快取中取前幾張")
    ap.add_argument("--dtype", default="site", choices=sorted(ONNX_FILES))
    args = ap.parse_args()

    data = np.load(feature_path("vitb32", "test", 10))
    feats, labels, indices = data["feats"], data["labels"], data["indices"]
    pick = np.concatenate([np.flatnonzero(labels == c)[: args.per_class] for c in range(len(CLASSES))])
    feats, labels, indices = feats[pick], labels[pick], indices[pick]
    order = {g: k for k, g in enumerate(indices.tolist())}

    enc = load_clip("vitb32")
    vis_file, txt_file = ONNX_FILES[args.dtype]
    vis, txt = session(vis_file), session(txt_file)

    onnx_img = np.zeros_like(feats)
    for g, img, _ in iter_images(shard_paths(DATA / "food101_hf", "test"), keep=set(order)):
        x = enc.preprocess(img).unsqueeze(0).numpy()
        onnx_img[order[g]] = l2_normalize(vis.run(["image_embeds"], {"pixel_values": x})[0])[0]

    T_fp32 = get_text_embeddings(enc, "en")
    prompts = [class_prompts(c, "en") for c in CLASSES]
    T_onnx = l2_normalize(np.stack([onnx_text(txt, enc, ps).mean(axis=0) for ps in prompts]))

    img_cos = (feats * onnx_img).sum(axis=1)
    txt_cos = (T_fp32 * T_onnx).sum(axis=1)
    result = {
        "dtype": args.dtype, "n_images": int(len(labels)),
        "image_cosine": {"mean": float(img_cos.mean()), "min": float(img_cos.min())},
        "text_cosine": {"mean": float(txt_cos.mean()), "min": float(txt_cos.min())},
        "zeroshot": {
            "fp32_img__fp32_text": topk_accuracy(feats @ T_fp32.T, labels),
            "onnx_img__fp32_text(網站)": topk_accuracy(onnx_img @ T_fp32.T, labels),
            "onnx_img__onnx_text": topk_accuracy(onnx_img @ T_onnx.T, labels),
        },
        "top1_agreement_with_fp32": float(((onnx_img @ T_fp32.T).argmax(1) == (feats @ T_fp32.T).argmax(1)).mean()),
    }
    print(result)
    save_json(result, f"browser_parity_{args.dtype}.json")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
