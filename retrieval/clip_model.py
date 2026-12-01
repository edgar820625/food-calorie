"""OpenCLIP 載入與編碼。預設 CPU;所有輸出皆為 L2 normalize 後的 float32 numpy 陣列。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import open_clip
import torch
from PIL import Image

from .fusion import l2_normalize

# CPU 方案的候選模型(model_name, pretrained)
MODELS: dict[str, tuple[str, str]] = {
    # OpenAI 權重訓練時用 QuickGELU,必須用 -quickgelu 設定。
    # 實測(test 每類 10 張):ViT-B-32 top-1 77.5% → ViT-B-32-quickgelu 83.1%
    # 改設定後要刪掉 data/features 下該模型的快取(特徵與 *_text_*.npy)
    "vitb32": ("ViT-B-32-quickgelu", "openai"),               # 主模型,可對照 CLIP 論文數字
    "vitb32-laion": ("ViT-B-32", "laion2b_s34b_b79k"),
    "mobileclip-s1": ("MobileCLIP-S1", "datacompdr"),         # 速度對照組(需 timm)
    "xlmr-b32": ("xlm-roberta-base-ViT-B-32", "laion5b_s13b_b90k"),  # 多語言,直接編碼中文
}
DEFAULT_MODEL_KEY = "vitb32"
MULTILINGUAL_KEYS = {"xlmr-b32"}


@dataclass
class ClipEncoder:
    key: str
    model: Any
    preprocess: Any
    tokenizer: Any
    device: str

    @property
    def multilingual(self) -> bool:
        return self.key in MULTILINGUAL_KEYS


def load_clip(key: str = DEFAULT_MODEL_KEY, device: str = "cpu") -> ClipEncoder:
    model_name, pretrained = MODELS[key]
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    return ClipEncoder(key, model, preprocess, tokenizer, device)


@torch.no_grad()
def encode_image_tensors(enc: ClipEncoder, batch: torch.Tensor) -> np.ndarray:
    feats = enc.model.encode_image(batch.to(enc.device))
    return l2_normalize(feats.float().cpu().numpy())


def encode_images(
    enc: ClipEncoder, images: Sequence[Image.Image], batch_size: int = 32
) -> np.ndarray:
    out = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack(
            [enc.preprocess(im.convert("RGB")) for im in images[i : i + batch_size]]
        )
        out.append(encode_image_tensors(enc, batch))
    return np.concatenate(out, axis=0)


@torch.no_grad()
def encode_texts(enc: ClipEncoder, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch_size):
        tokens = enc.tokenizer(list(texts[i : i + batch_size])).to(enc.device)
        out.append(l2_normalize(enc.model.encode_text(tokens).float().cpu().numpy()))
    return np.concatenate(out, axis=0)


def class_text_embeddings(
    enc: ClipEncoder, prompts_per_class: Sequence[Sequence[str]]
) -> np.ndarray:
    """每類多個 prompt 編碼後取平均再 normalize(prompt ensembling),回傳 (C, D)。"""
    flat = [p for ps in prompts_per_class for p in ps]
    emb = encode_texts(enc, flat)
    out, i = [], 0
    for ps in prompts_per_class:
        out.append(emb[i : i + len(ps)].mean(axis=0))
        i += len(ps)
    return l2_normalize(np.stack(out))
