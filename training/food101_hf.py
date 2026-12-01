"""讀取 Hugging Face 版 Food-101(ethz/food101 parquet)。

注意:HF 的 label 編號沿用官方 classes.txt 順序(cheesecake 在 cheese_plate 前),
和 torchvision / retrieval.food101.CLASSES 的 Python 排序不同,一律依類別名稱重新對應。
另外每個分片只含部分類別(依類別排序),每類抽樣需要讀齊所有分片。
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from retrieval.food101 import CLASSES

HF_SPLIT = {"train": "train", "test": "validation"}


def shard_paths(hf_dir: str | Path, split: str) -> list[Path]:
    paths = sorted((Path(hf_dir) / "data").glob(f"{HF_SPLIT[split]}-*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"{hf_dir} 找不到 {split} 分片,請先執行 "
            f"python -m training.download_food101_hf --splits {HF_SPLIT[split]}")
    return paths


def label_names(path: str | Path) -> list[str]:
    meta = pq.ParquetFile(path).schema_arrow.metadata or {}
    info = json.loads(meta.get(b"huggingface", b"{}"))
    names = info.get("info", {}).get("features", {}).get("label", {}).get("names")
    if not names:
        raise ValueError(f"{path} 的 metadata 沒有 label 名稱")
    return list(names)


def label_remap(names: Sequence[str]) -> np.ndarray:
    """回傳陣列 m,m[hf_label] = CLASSES 中的索引。"""
    if sorted(names) != sorted(CLASSES):
        raise ValueError("HF 類別名稱與 retrieval.food101.CLASSES 不一致")
    index = {c: i for i, c in enumerate(CLASSES)}
    return np.array([index[n] for n in names], dtype=np.int64)


def read_labels(paths: Sequence[Path]) -> np.ndarray:
    """所有分片的 label(已轉成 CLASSES 編號),順序與 iter_images 的全域索引一致。"""
    remap = label_remap(label_names(paths[0]))
    parts = [pq.read_table(p, columns=["label"]).column("label").to_numpy() for p in paths]
    return remap[np.concatenate(parts).astype(np.int64)]


def iter_images(paths: Sequence[Path], keep: set[int] | None = None,
                batch_rows: int = 256) -> Iterator[tuple[int, Image.Image, int]]:
    """依序產生 (全域索引, PIL 圖片, CLASSES 編號)。keep 給定時只解碼這些索引。"""
    remap = label_remap(label_names(paths[0]))
    g = 0
    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(batch_size=batch_rows, columns=["image", "label"]):
            labels = batch.column("label").to_numpy()
            images = batch.column("image")
            for i in range(batch.num_rows):
                if keep is None or g in keep:
                    data = images[i]["bytes"].as_py()
                    yield g, Image.open(io.BytesIO(data)).convert("RGB"), int(remap[labels[i]])
                g += 1
