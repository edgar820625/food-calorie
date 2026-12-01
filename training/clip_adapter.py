"""CLIP-Adapter 風格的輕量對比學習(Gao et al., 2021),CPU 可訓練。

CLIP 兩個編碼器都凍結,只在快取的圖片向量上訓練一個殘差 MLP:
    f' = normalize(r·A(f) + (1−r)·f)
損失 = 圖片 → 類別文字的 InfoNCE:CE(τ⁻¹·f'·Tᵀ, y),T 為凍結的類別文字向量。
因為 CLIP 本體不更新,原有的零樣本能力不受影響(不會災難性遺忘)。

範例:
    python -m training.clip_adapter --model vitb32 --per-class 100
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from retrieval.clip_model import MODELS, load_clip
from training.common import (MODELS_DIR, feature_path, holdout_split, load_features, save_json,
                             topk_accuracy)
from training.eval_zeroshot import get_text_embeddings


class Adapter(nn.Module):
    def __init__(self, dim: int, reduction: int = 4, ratio: float = 0.2):
        super().__init__()
        self.ratio = ratio
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // reduction, bias=False), nn.ReLU(inplace=True),
            nn.Linear(dim // reduction, dim, bias=False), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.ratio * self.fc(x) + (1 - self.ratio) * x, dim=-1)


@torch.no_grad()
def predict(adapter: Adapter, x: np.ndarray, T: torch.Tensor) -> np.ndarray:
    adapter.eval()
    return (adapter(torch.from_numpy(x)) @ T.T).numpy()


def train(x, y, T, *, ratio, epochs, lr, batch_size, temperature, seed, x_val=None, y_val=None):
    torch.manual_seed(seed)
    adapter = Adapter(x.shape[1], ratio=ratio)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    history = []
    for ep in range(epochs):
        adapter.train()
        perm = torch.randperm(len(xt))
        total = 0.0
        for i in range(0, len(xt), batch_size):
            b = perm[i : i + batch_size]
            logits = adapter(xt[b]) @ T.T / temperature
            loss = F.cross_entropy(logits, yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        sched.step()
        rec = {"epoch": ep + 1, "loss": total / len(xt)}
        if x_val is not None:
            rec.update({f"val_{k}": v for k, v in topk_accuracy(predict(adapter, x_val, T), y_val).items()})
        history.append(rec)
    return adapter, history


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vitb32", choices=sorted(MODELS))
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.2, 0.4, 0.6])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.01, help="CLIP 預設 logit scale 100 = 1/0.01")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    x, y = load_features(feature_path(args.model, "train", args.per_class))
    x_te, y_te = load_features(feature_path(args.model, "test"))
    T = torch.from_numpy(get_text_embeddings(load_clip(args.model), "en"))
    kw = dict(epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
              temperature=args.temperature, seed=args.seed)

    tr, va = holdout_split(y)
    search = []
    for r in args.ratios:
        _, hist = train(x[tr], y[tr], T, ratio=r, x_val=x[va], y_val=y[va], **kw)
        search.append({"ratio": r, "val_top1": hist[-1]["val_top1"], "history": hist})
        print(f"ratio={r} val top1={hist[-1]['val_top1']:.4f}")
    best_r = max(search, key=lambda s: s["val_top1"])["ratio"]

    adapter, _ = train(x, y, T, ratio=best_r, **kw)
    test = topk_accuracy(predict(adapter, x_te, T), y_te)
    print(f"best ratio={best_r} test top1={test['top1']:.4f} top5={test['top5']:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = MODELS_DIR / f"clip_adapter_{args.model}.pt"
    torch.save({"state_dict": adapter.state_dict(), "ratio": best_r, "dim": x.shape[1]}, ckpt)
    save_json({"model": args.model, "train_per_class": args.per_class, "args": vars(args),
               "search": search, "best_ratio": best_r, "test": test, "checkpoint": str(ckpt)},
              f"clip_adapter_{args.model}_n{args.per_class}.json")


if __name__ == "__main__":
    main()
