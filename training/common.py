"""訓練與評估腳本共用:路徑、特徵快取讀寫、準確率計算。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# 專案路徑太長時(Windows 260 字元上限)可用環境變數把資料放到短路徑
DATA = Path(os.environ.get("FOOD_CALORIE_DATA", ROOT / "data"))
FEATURES = DATA / "features"
INDEX_DIR = DATA / "index"
MODELS_DIR = DATA / "models"
RESULTS = ROOT / "results"


def feature_path(model_key: str, split: str, per_class: int | None = None) -> Path:
    suffix = f"_n{per_class}" if per_class else ""
    return FEATURES / f"{model_key}_{split}{suffix}.npz"


def text_path(model_key: str, lang: str) -> Path:
    return FEATURES / f"{model_key}_text_{lang}.npy"


def load_features(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在,請先執行 python -m training.extract_features")
    data = np.load(path)
    return data["feats"].astype(np.float32), data["labels"].astype(np.int64)


def topk_accuracy(scores: np.ndarray, labels: np.ndarray, ks=(1, 5)) -> dict[str, float]:
    """scores: (N, C),labels: (N,)。"""
    order = np.argsort(-scores, axis=1)
    return {f"top{k}": float((order[:, :k] == labels[:, None]).any(axis=1).mean()) for k in ks}


def per_class_accuracy(pred: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    acc = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        m = labels == c
        acc[c] = (pred[m] == c).mean() if m.any() else np.nan
    return acc


def holdout_split(labels: np.ndarray, val_frac: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """依類別分層切出驗證集,回傳 (train_idx, val_idx)。超參數只用驗證集挑,不碰 test。"""
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        n_val = max(1, int(round(len(idx) * val_frac)))
        va.append(idx[:n_val])
        tr.append(idx[n_val:])
    return np.concatenate(tr), np.concatenate(va)


def save_json(obj, name: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"結果已存到 {path}")
    return path
