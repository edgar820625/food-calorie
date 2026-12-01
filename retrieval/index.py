"""菜色索引:每個項目存文字向量與(可選)圖片原型向量,用 FAISS 內積檢索。

項目分數 = w_img·(q·v_img) + (1−w_img)·(q·v_text)
因為分數對 q 是線性的,等價於 q 對合併向量 w_img·v_img + (1−w_img)·v_text 做內積,
所以只要一個 IndexFlatIP 就能精確算出,不需要兩次檢索再合併。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from .fusion import l2_normalize, softmax


@dataclass(frozen=True)
class Hit:
    item: int        # 項目索引(Food-101 階段 = 類別 id)
    label: str
    score: float     # 內積相似度
    prob: float      # 在候選池上的 softmax 信心度


class DishIndex:
    def __init__(
        self,
        labels: list[str],
        text_vecs: np.ndarray,
        img_vecs: np.ndarray | None = None,
        w_img: float = 0.5,
    ):
        if len(labels) != len(text_vecs):
            raise ValueError("labels and text_vecs length mismatch")
        if img_vecs is not None and img_vecs.shape != text_vecs.shape:
            raise ValueError("img_vecs must have the same shape as text_vecs")
        self.labels = list(labels)
        self.text_vecs = l2_normalize(text_vecs)
        self.img_vecs = None if img_vecs is None else l2_normalize(img_vecs)
        self.set_image_weight(w_img)

    @property
    def dim(self) -> int:
        return self.text_vecs.shape[1]

    def __len__(self) -> int:
        return len(self.labels)

    def set_image_weight(self, w_img: float) -> None:
        """改變項目端的圖片 / 文字權重(消融實驗用),會重建 FAISS 索引。"""
        if not 0.0 <= w_img <= 1.0:
            raise ValueError(f"w_img must be in [0, 1], got {w_img}")
        self.w_img = w_img if self.img_vecs is not None else 0.0
        combined = (1.0 - self.w_img) * self.text_vecs
        if self.img_vecs is not None:
            combined = combined + self.w_img * self.img_vecs
        self._index = faiss.IndexFlatIP(self.dim)
        self._index.add(np.ascontiguousarray(combined, dtype=np.float32))

    def search_batch(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """回傳 (scores, ids),形狀皆為 (Q, k)。queries 需已 normalize。"""
        q = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        return self._index.search(q, min(k, len(self)))

    def search(self, query: np.ndarray, k: int = 3, softmax_pool: int = 100,
               temperature: float = 100.0) -> list[Hit]:
        """單一查詢的 top-k。信心度以前 softmax_pool 名做 softmax(項目很多時的近似)。"""
        pool = max(k, min(softmax_pool, len(self)))
        scores, ids = self.search_batch(query, pool)
        scores, ids = scores[0], ids[0]
        probs = softmax(scores, temperature)
        return [
            Hit(int(i), self.labels[int(i)], float(s), float(p))
            for i, s, p in zip(ids[:k], scores[:k], probs[:k])
        ]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            labels=np.array(self.labels),
            text_vecs=self.text_vecs,
            img_vecs=self.img_vecs if self.img_vecs is not None else np.zeros((0,)),
            w_img=np.float32(self.w_img),
        )

    @classmethod
    def load(cls, path: str | Path, w_img: float | None = None) -> "DishIndex":
        data = np.load(path, allow_pickle=False)
        img = data["img_vecs"]
        return cls(
            labels=[str(x) for x in data["labels"]],
            text_vecs=data["text_vecs"],
            img_vecs=img if img.size else None,
            w_img=float(data["w_img"]) if w_img is None else w_img,
        )
