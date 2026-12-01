"""多語文字編碼器:sentence-transformers/clip-ViT-B-32-multilingual-v1(Apache-2.0)。

以知識蒸餾把 50 多種語言(含中文)對齊到 OpenAI CLIP ViT-B/32 的文字向量空間,
所以可以直接和現有的圖片向量、類別原型、食譜向量比對,不必重建索引。

結構:多語 DistilBERT → 依 attention mask 做 mean pooling → Dense 768→512(無 bias)→ L2 normalize。
這裡用 onnxruntime 跑與瀏覽器(docs/js/model.js)相同的 ONNX 檔,確保網站與評估一致。
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from .fusion import l2_normalize

MODEL_ID = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
# 網站用的量化版(135 MB);"model" 為 fp32 原版(539 MB),用來檢查量化誤差
ONNX_VARIANTS = {"q8": "onnx/model_quint8_avx2.onnx", "fp32": "onnx/model.onnx"}
MAX_LEN = 128


class MultilingualTextEncoder:
    def __init__(self, variant: str = "q8"):
        self.tokenizer = Tokenizer.from_file(hf_hub_download(MODEL_ID, "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_LEN)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.session = ort.InferenceSession(hf_hub_download(MODEL_ID, ONNX_VARIANTS[variant]),
                                            providers=["CPUExecutionProvider"])
        self.dense = load_file(hf_hub_download(MODEL_ID, "2_Dense/model.safetensors"))["linear.weight"]  # (512, 768)

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch(list(texts[i:i + batch_size]))
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            hidden = self.session.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[0]
            m = mask[:, :, None].astype(np.float32)
            pooled = (hidden * m).sum(1) / np.maximum(m.sum(1), 1e-9)
            out.append(l2_normalize(pooled @ self.dense.T))
        return np.concatenate(out).astype(np.float32)

    def class_embeddings(self, prompts_per_class: Sequence[Sequence[str]]) -> np.ndarray:
        flat = [p for ps in prompts_per_class for p in ps]
        emb = self.encode(flat)
        res, i = [], 0
        for ps in prompts_per_class:
            res.append(emb[i:i + len(ps)].mean(0))
            i += len(ps)
        return l2_normalize(np.stack(res))
