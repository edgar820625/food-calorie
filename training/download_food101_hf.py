"""從 Hugging Face 下載 Food-101(ethz/food101,parquet 分片)。中斷後重跑會續傳。

範例:
    python -m training.download_food101_hf --splits validation
    python -m training.download_food101_hf --splits train
"""
from __future__ import annotations

import argparse

from huggingface_hub import HfApi, hf_hub_download

from training.common import DATA

REPO = "ethz/food101"
HF_DIR = DATA / "food101_hf"


def shard_files(split: str) -> list[str]:
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    return sorted(f for f in files if f.startswith(f"data/{split}-") and f.endswith(".parquet"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["validation"], choices=["train", "validation"])
    args = ap.parse_args()

    hf_hub_download(REPO, "README.md", repo_type="dataset", local_dir=HF_DIR)
    for split in args.splits:
        files = shard_files(split)
        for i, f in enumerate(files, 1):
            print(f"[{split} {i}/{len(files)}] {f}", flush=True)
            hf_hub_download(REPO, f, repo_type="dataset", local_dir=HF_DIR)
    print(f"完成,檔案在 {HF_DIR}", flush=True)


if __name__ == "__main__":
    main()
