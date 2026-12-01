"""下載 Nutrition5k(Google, CC BY 4.0)評估所需的最小子集:metadata、分割清單、test 的俯視 RGB 照片。

完整資料集約 181 GB(含影片),這裡只抓 metadata(約 2.5 MB)與 depth_test_ids 中各盤的
realsense_overhead/rgb.png(每張約 400 KB)。已存在的檔案會略過,可重跑續傳。

範例:
    python -m training.download_nutrition5k
"""
from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

from tqdm import tqdm

from training.common import DATA

BASE = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
OUT = DATA / "nutrition5k"
META = ["metadata/dish_metadata_cafe1.csv", "metadata/dish_metadata_cafe2.csv",
        "metadata/ingredients_metadata.csv", "dish_ids/splits/depth_test_ids.txt",
        "dish_ids/splits/depth_train_ids.txt"]


def fetch(rel: str, dest: Path, retries: int = 4) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(retries):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            urllib.request.urlretrieve(f"{BASE}/{rel}", tmp)
            tmp.replace(dest)
            return True
        except Exception as e:   # 連線常被重設,稍後重試
            if i == retries - 1:
                print(f"失敗:{rel}({e})")
                return False
            time.sleep(2 * (i + 1))
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    for rel in META:
        fetch(rel, OUT / rel)
    ids = (OUT / f"dish_ids/splits/depth_{args.split}_ids.txt").read_text().split()
    ids = ids[: args.limit] if args.limit else ids
    ok = sum(fetch(f"imagery/realsense_overhead/{d}/rgb.png", OUT / "overhead" / d / "rgb.png")
             for d in tqdm(ids, desc=f"overhead {args.split}"))
    print(f"完成:{ok}/{len(ids)} 張俯視照片,存在 {OUT}")


if __name__ == "__main__":
    main()
