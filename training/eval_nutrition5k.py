"""Nutrition5k 每 100 g 熱量評估:設定選擇與校正只用 train,test 只評估一次。

真值 = 實測總熱量 ÷ 實測總重 × 100(每盤)。
查詢:俯視照片(image)、該盤重量前 5 的食材名稱(text,模擬使用者輸入描述)、兩者融合(α)。
預測:
  class   先取最相似的 Food-101 類別,再取該類別內最相似的 top-k 食譜
  global  直接在全部食譜中取 top-k(食譜分數 = w·q·類別原型 + (1−w)·q·食譜文字)
  權重    softmax(T=100)或等權平均
校正(在 train 上以 5-fold 交叉驗證挑選):
  none    不校正
  shift   預測 − train 上的中位數偏差
  linear  真值 ≈ a + b·預測(最小平方)
基準:固定猜「食譜資料庫中位數」、固定猜「train 中位數」
指標:MAE、bias(中位數 預測−真值)、MAPE、MdAPE、Spearman ρ

範例:
    python -m training.eval_nutrition5k
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sqlite3
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from retrieval.clip_model import encode_texts, load_clip
from retrieval.fusion import l2_normalize, softmax
from retrieval.index import DishIndex
from retrieval.food101 import CLASSES
from training.common import DATA, FEATURES, INDEX_DIR, ROOT, save_json

N5K = DATA / "nutrition5k"


def read_metadata() -> dict[str, dict]:
    """dish_id → {kcal, mass, ingredients(依重量排序)}。每列:dish_id, 熱量, 重量, 脂肪, 碳水, 蛋白質, 之後每 7 欄一個食材。"""
    dishes = {}
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        with open(N5K / "metadata" / name, encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row or not row[0].startswith("dish_"):
                    continue
                ingrs = sorted(((row[i + 1], float(row[i + 2])) for i in range(6, len(row) - 6, 7)),
                               key=lambda x: -x[1])
                dishes[row[0]] = {"kcal": float(row[1]), "mass": float(row[2]), "ingredients": [n for n, _ in ingrs]}
    return dishes


def per100_truth(d: dict) -> float | None:
    return d["kcal"] / d["mass"] * 100 if d["mass"] >= 10 and d["kcal"] > 0 else None


def metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    ape = np.abs(pred - truth) / truth
    rank = lambda x: np.argsort(np.argsort(x))
    rho = np.corrcoef(rank(pred), rank(truth))[0, 1] if np.std(pred) > 0 else 0.0
    return {"MAE": round(float(np.mean(np.abs(pred - truth))), 1),
            "bias": round(float(np.median(pred - truth)), 1),
            "MAPE": round(float(ape.mean() * 100), 1), "MdAPE": round(float(np.median(ape) * 100), 1),
            "spearman": round(float(rho), 3)}


def split_ids(split: str, dishes: dict) -> list[str]:
    ids = (N5K / f"dish_ids/splits/depth_{split}_ids.txt").read_text().split()
    return [d for d in ids if d in dishes and per100_truth(dishes[d]) and (N5K / "overhead" / d / "rgb.png").exists()]


def encode_split(enc, ids: list[str], dishes: dict, cache: Path) -> tuple[np.ndarray, np.ndarray]:
    if cache.exists():
        data = np.load(cache)
        if list(data["ids"]) == ids:
            return data["img"], data["txt"]
    img = []
    for i in tqdm(range(0, len(ids), 32), desc=f"encode {cache.stem}"):
        batch = [enc.preprocess(Image.open(N5K / "overhead" / d / "rgb.png").convert("RGB")) for d in ids[i:i + 32]]
        with torch.no_grad():
            img.append(l2_normalize(enc.model.encode_image(torch.stack(batch)).float().numpy()))
    img = np.concatenate(img)
    txt = encode_texts(enc, [f"a photo of {', '.join(dishes[d]['ingredients'][:5])}, a type of food." for d in ids])
    np.savez(cache, img=img, txt=txt, ids=np.array(ids))
    return img, txt


class Predictor:
    def __init__(self, w_img: float):
        self.w = w_img
        self.cls_idx = DishIndex.load(INDEX_DIR / "food101_vitb32_en.npz", w_img=w_img)
        self.rec_idx = DishIndex.load(INDEX_DIR / "recipes_vitb32.npz", w_img=w_img)
        db = sqlite3.connect(str(ROOT / "recipes.db"))
        info = {str(r): (c, k) for r, c, k in db.execute("select id, class, kcal_100g from recipes")}
        self.kcal = np.array([info[l][1] for l in self.rec_idx.labels])
        self.rec_cls = np.array([CLASSES.index(info[l][0]) for l in self.rec_idx.labels])
        self.has = np.zeros(len(CLASSES), bool)
        self.has[np.unique(self.rec_cls)] = True

    def predict(self, q: np.ndarray, mode: str, k: int, weighting: str) -> np.ndarray:
        rs = (1 - self.w) * (q @ self.rec_idx.text_vecs.T) + self.w * (q @ self.rec_idx.img_vecs.T)
        if mode == "class":
            cs = (1 - self.w) * (q @ self.cls_idx.text_vecs.T) + self.w * (q @ self.cls_idx.img_vecs.T)
            cs[:, ~self.has] = -np.inf                     # 沒有食譜的類別不能選
            mask = self.rec_cls[None, :] == cs.argmax(1)[:, None]
            rs = np.where(mask, rs, -np.inf)
        top = np.argsort(-rs, axis=1)[:, :k]
        out = np.empty(len(q))
        for i in range(len(q)):
            t = top[i][np.isfinite(rs[i, top[i]])]
            w = softmax(rs[i, t]) if weighting == "softmax" else np.full(len(t), 1 / len(t))
            out[i] = float(np.dot(w, self.kcal[t]))
        return out


def fuse(img: np.ndarray, txt: np.ndarray, alpha: float) -> np.ndarray:
    return img if alpha == 1 else txt if alpha == 0 else l2_normalize(alpha * img + (1 - alpha) * txt)


# ---------- 校正 ----------

def fit_calibration(kind: str, pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """回傳 (a, b),校正後 = a + b·pred。"""
    if kind == "none":
        return 0.0, 1.0
    if kind == "shift":
        return -float(np.median(pred - truth)), 1.0
    b, a = np.polyfit(pred, truth, 1)
    return float(a), float(b)


def cv_mae(kind: str, pred: np.ndarray, truth: np.ndarray, folds: int = 5, seed: int = 0) -> float:
    idx = np.random.default_rng(seed).permutation(len(pred))
    errs = []
    for f in range(folds):
        va = idx[f::folds]
        tr = np.setdiff1d(idx, va)
        a, b = fit_calibration(kind, pred[tr], truth[tr])
        errs.append(np.abs(a + b * pred[va] - truth[va]))
    return float(np.mean(np.concatenate(errs)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w-img", type=float, default=0.25)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10, 20])
    args = ap.parse_args()

    dishes = read_metadata()
    ids = {s: split_ids(s, dishes) for s in ("train", "test")}
    truth = {s: np.array([per100_truth(dishes[d]) for d in ids[s]]) for s in ids}
    print(f"train {len(ids['train'])} 盤、test {len(ids['test'])} 盤;"
          f"真值中位數 train {np.median(truth['train']):.0f} / test {np.median(truth['test']):.0f} kcal/100 g")

    enc = load_clip("vitb32")
    feats = {s: encode_split(enc, ids[s], dishes, FEATURES / f"n5k_vitb32_{s}_v2.npz") for s in ids}
    P = Predictor(args.w_img)

    # 1. 在 train 上掃描所有設定(未校正)
    grid = [(a, m, k, w) for a, m, k, w in itertools.product(args.alphas, ("class", "global"), args.ks,
                                                            ("softmax", "uniform")) if not (k == 1 and w == "uniform")]
    train_runs, train_preds = [], {}
    for a, m, k, w in tqdm(grid, desc="train grid"):
        p = P.predict(fuse(*feats["train"], a), m, k, w)
        train_preds[(a, m, k, w)] = p
        train_runs.append({"alpha": a, "mode": m, "k": k, "weighting": w, **metrics(p, truth["train"])})

    # 2. 每個設定 × 校正方式,用 train 5-fold CV 的 MAE 挑最好的組合
    best = None
    for cfg, p in train_preds.items():
        for kind in ("none", "shift", "linear"):
            score = cv_mae(kind, p, truth["train"])
            if best is None or score < best[0]:
                best = (score, cfg, kind)
    cv_score, cfg, kind = best
    a_cal, b_cal = fit_calibration(kind, train_preds[cfg], truth["train"])
    print(f"[train 選出] α={cfg[0]} {cfg[1]} k={cfg[2]} {cfg[3]};校正 {kind}(a={a_cal:.1f}, b={b_cal:.3f});CV MAE {cv_score:.1f}")

    # 3. test 只評估一次(另列網站目前設定與基準作對照,不參與選擇)
    def test_eval(c, calib=(0.0, 1.0)):
        p = P.predict(fuse(*feats["test"], c[0]), c[1], c[2], c[3])
        return metrics(calib[0] + calib[1] * p, truth["test"])

    site_cfg = (0.6, "class", 3, "softmax")
    site_shift = fit_calibration("shift", train_preds[site_cfg], truth["train"])
    results = {
        "n_train": len(ids["train"]), "n_test": len(ids["test"]),
        "selected": {"alpha": cfg[0], "mode": cfg[1], "k": cfg[2], "weighting": cfg[3],
                     "calibration": kind, "a": round(a_cal, 2), "b": round(b_cal, 4), "train_cv_MAE": round(cv_score, 1)},
        "test": {
            "selected+calibrated": test_eval(cfg, (a_cal, b_cal)),
            "selected_uncalibrated": test_eval(cfg),
            "site_config": test_eval(site_cfg),
            "site_config+shift": test_eval(site_cfg, site_shift),
            "baseline_train_median": metrics(np.full_like(truth["test"], np.median(truth["train"])), truth["test"]),
            "baseline_recipe_db_median": metrics(np.full_like(truth["test"], np.median(P.kcal)), truth["test"]),
        },
        "train_runs": train_runs,
    }
    for name, m in results["test"].items():
        print(f"[test] {name:26s} {m}")
    save_json(results, "nutrition5k_eval.json")


if __name__ == "__main__":
    main()
