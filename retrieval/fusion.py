"""向量正規化與圖文查詢融合。只依賴 numpy。"""
from __future__ import annotations

import numpy as np

DEFAULT_ALPHA = 0.6


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def fuse_query(
    img_vec: np.ndarray | None = None,
    text_vec: np.ndarray | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> np.ndarray:
    """q = normalize(α·f_img + (1−α)·f_text)。

    兩個輸入會先各自 L2 normalize,避免某一邊的向量長度主導。
    只給一種模態時直接回傳該模態(等同 α = 1 或 0)。
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if img_vec is None and text_vec is None:
        raise ValueError("need at least one of img_vec / text_vec")
    if text_vec is None:
        return l2_normalize(img_vec)
    if img_vec is None:
        return l2_normalize(text_vec)
    q = alpha * l2_normalize(img_vec) + (1.0 - alpha) * l2_normalize(text_vec)
    return l2_normalize(q)


def softmax(scores: np.ndarray, temperature: float = 100.0) -> np.ndarray:
    """CLIP 的 logit scale 約 100;用同一個溫度把相似度轉成信心度。"""
    z = np.asarray(scores, dtype=np.float64) * temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)
