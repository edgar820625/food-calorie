"""把 Food-101 圖片編碼成 CLIP 向量並快取成 .npz。整個 CPU 方案只有這一步耗時。

資料來源:
    --source hf(預設):Hugging Face parquet,先跑 python -m training.download_food101_hf
    --source torchvision:ETH 原始壓縮檔(約 5 GB 單檔,不能續傳),加 --download 下載

範例:
    python -m training.extract_features --split test
    python -m training.extract_features --split test --per-class 50     # 快速試跑
    python -m training.extract_features --split train --per-class 100
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from tqdm import tqdm

from retrieval.clip_model import MODELS, encode_image_tensors, load_clip
from retrieval.food101 import CLASSES
from training.common import DATA, feature_path


def subsample(labels: np.ndarray, per_class: int | None, seed: int) -> np.ndarray:
    if not per_class:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    picked = [rng.permutation(np.flatnonzero(labels == c))[:per_class] for c in range(len(CLASSES))]
    return np.sort(np.concatenate(picked))


def extract_hf(enc, split: str, per_class: int | None, seed: int, batch_size: int):
    from training.food101_hf import iter_images, read_labels, shard_paths

    paths = shard_paths(DATA / "food101_hf", split)
    all_labels = read_labels(paths)
    indices = subsample(all_labels, per_class, seed)
    keep = set(indices.tolist())

    feats, labels, order, batch = [], [], [], []

    def flush():
        feats.append(encode_image_tensors(enc, torch.stack(batch)))
        batch.clear()

    for g, img, label in tqdm(iter_images(paths, keep), total=len(indices), desc=f"{enc.key} {split}"):
        batch.append(enc.preprocess(img))
        labels.append(label)
        order.append(g)
        if len(batch) == batch_size:
            flush()
    if batch:
        flush()
    labels = np.asarray(labels, dtype=np.int64)
    if not np.array_equal(labels, all_labels[np.asarray(order)]):
        raise RuntimeError("label 與索引對不上")
    return np.concatenate(feats), labels, np.asarray(order)


def extract_torchvision(enc, split: str, per_class: int | None, seed: int, batch_size: int,
                        workers: int, download: bool):
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import Food101

    ds = Food101(root=str(DATA), split=split, transform=enc.preprocess, download=download)
    if list(ds.classes) != CLASSES:
        raise RuntimeError("torchvision 的類別順序與 retrieval/food101.py 不一致")
    all_labels = np.asarray(ds._labels, dtype=np.int64)
    indices = subsample(all_labels, per_class, seed)
    loader = DataLoader(Subset(ds, indices.tolist()), batch_size=batch_size,
                        num_workers=workers, shuffle=False)
    feats = [encode_image_tensors(enc, images) for images, _ in tqdm(loader, desc=f"{enc.key} {split}")]
    return np.concatenate(feats), all_labels[indices], indices


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vitb32", choices=sorted(MODELS))
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--source", default="hf", choices=["hf", "torchvision"])
    ap.add_argument("--per-class", type=int, default=None, help="每類抽幾張;不給則全部")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2, help="只用於 torchvision 來源")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--download", action="store_true", help="torchvision 來源第一次執行時下載")
    args = ap.parse_args()

    enc = load_clip(args.model)
    t0 = time.time()
    if args.source == "hf":
        feats, labels, indices = extract_hf(enc, args.split, args.per_class, args.seed, args.batch_size)
    else:
        feats, labels, indices = extract_torchvision(enc, args.split, args.per_class, args.seed,
                                                     args.batch_size, args.workers, args.download)
    elapsed = time.time() - t0

    out = feature_path(args.model, args.split, args.per_class)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, feats=feats.astype(np.float32), labels=labels, indices=indices)
    print(f"{len(feats)} 張,{elapsed:.0f} 秒({len(feats) / elapsed:.1f} 張/秒),存到 {out}")


if __name__ == "__main__":  # Windows 的 DataLoader 多進程需要這個保護
    torch.set_grad_enabled(False)
    main()
