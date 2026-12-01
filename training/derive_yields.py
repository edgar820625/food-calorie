"""由 USDA SR Legacy 的「生 / 熟」成對條目推算吸水型食材(米、麵、豆)的烹煮係數。

原理:水煮時只吸收水分(熱量 0),食材本身的熱量不變,因此
    熟重 / 生重 = 生的每 100 g 熱量 ÷ 熟的每 100 g 熱量
另以碳水化合物比值交叉檢查(兩者應接近;差異來自少量可溶物流失與數據四捨五入)。
這個方法只適用於吸水型食材;肉類烹煮會流失脂肪,不能用此法,須查 USDA 肉類烹煮產率表。

範例:
    python -m training.derive_yields
"""
from __future__ import annotations

import os
from pathlib import Path

from nutrition.fdc import load_sr_legacy
from training.common import DATA

# (關鍵字, 生的描述, 熟的描述)── 描述須與 SR Legacy food.csv 完全相同
PAIRS = [
    ("rice", "Rice, white, long-grain, regular, raw, enriched",
     "Rice, white, long-grain, regular, enriched, cooked"),
    ("brown rice", "Rice, brown, long-grain, raw (Includes foods for USDA's Food Distribution Program)",
     "Rice, brown, long-grain, cooked (Includes foods for USDA's Food Distribution Program)"),
    ("pasta", "Pasta, dry, enriched", "Pasta, cooked, enriched, without added salt"),
    ("egg noodles", "Noodles, egg, dry, enriched", "Noodles, egg, cooked, enriched, with added salt"),
    ("rice noodles", "Rice noodles, dry", "Rice noodles, cooked"),
    ("soba", "Noodles, japanese, soba, dry", "Noodles, japanese, soba, cooked"),
    ("lentils", "Lentils, raw", "Lentils, mature seeds, cooked, boiled, without salt"),
]


def main() -> None:
    fdc_dir = Path(os.environ.get("FDC_DIR", DATA / "fdc" / "sr_legacy"))
    foods = load_sr_legacy(fdc_dir)
    by_desc = {f.description: f for f in foods.values()}
    for kw, raw_d, cooked_d in PAIRS:
        raw, cooked = by_desc.get(raw_d), by_desc.get(cooked_d)
        if not raw or not cooked:
            print(f"{kw:12s} 找不到:{raw_d if not raw else cooked_d}")
            continue
        by_kcal = raw.per_100g.kcal / cooked.per_100g.kcal
        by_carb = raw.per_100g.carb_g / cooked.per_100g.carb_g
        print(f"{kw:12s} kcal 比 {by_kcal:.2f}(碳水比 {by_carb:.2f})"
              f"  生 fdc {raw.fdc_id} {raw.per_100g.kcal:.0f} kcal / 熟 fdc {cooked.fdc_id} {cooked.per_100g.kcal:.0f} kcal")


if __name__ == "__main__":
    main()
