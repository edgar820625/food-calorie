"""每 100 g 熱量計算、top-k 彙整與食用量換算。純函式,與介面無關。

烹煮重量係數(yield factor = 熟重 / 生重)由呼叫端提供,程式內不放任何預設數值;
數值請引用 USDA Table of Cooking Yields 等有出處的資料。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Nutrients:
    kcal: float
    protein_g: float = 0.0
    fat_g: float = 0.0
    carb_g: float = 0.0

    def scale(self, factor: float) -> "Nutrients":
        return Nutrients(self.kcal * factor, self.protein_g * factor,
                         self.fat_g * factor, self.carb_g * factor)

    def __add__(self, other: "Nutrients") -> "Nutrients":
        return Nutrients(self.kcal + other.kcal, self.protein_g + other.protein_g,
                         self.fat_g + other.fat_g, self.carb_g + other.carb_g)


ZERO = Nutrients(0.0)


@dataclass(frozen=True)
class Ingredient:
    name: str
    raw_grams: float
    per_100g: Nutrients            # 生料每 100 g 營養素
    yield_factor: float = 1.0      # 熟重 / 生重;1.0 表示不變或未知
    fat_change_pct: float = 0.0    # 烹煮造成的脂肪變化,每 100 g 生重幾公克(負值 = 流失,例如煎培根)

    def __post_init__(self):
        if self.raw_grams < 0:
            raise ValueError(f"{self.name}: raw_grams must be >= 0")
        if self.yield_factor <= 0:
            raise ValueError(f"{self.name}: yield_factor must be > 0")

    @property
    def totals(self) -> Nutrients:
        base = self.per_100g.scale(self.raw_grams / 100.0)
        if not self.fat_change_pct:
            return base
        # 流失的脂肪(假設滴出的油被倒掉)以 Atwater 一般係數 9 kcal/g 扣除熱量
        d_fat = max(self.raw_grams * self.fat_change_pct / 100.0, -base.fat_g)
        return Nutrients(base.kcal + 9.0 * d_fat, base.protein_g, base.fat_g + d_fat, base.carb_g)

    @property
    def cooked_grams(self) -> float:
        return self.raw_grams * self.yield_factor


def recipe_totals(ingredients: Sequence[Ingredient]) -> Nutrients:
    total = ZERO
    for ing in ingredients:
        total = total + ing.totals
    return total


def cooked_weight(ingredients: Sequence[Ingredient], measured_g: float | None = None) -> float:
    """成品總重:有實測值就用實測值,否則用各食材生重 × 烹煮係數加總。"""
    if measured_g is not None:
        if measured_g <= 0:
            raise ValueError("measured_g must be > 0")
        return float(measured_g)
    return float(sum(ing.cooked_grams for ing in ingredients))


def per_100g(totals: Nutrients, cooked_g: float) -> Nutrients:
    """每 100 g = 總量 ÷ 成品總重 × 100。"""
    if cooked_g <= 0:
        raise ValueError("cooked weight must be > 0")
    return totals.scale(100.0 / cooked_g)


def recipe_per_100g(ingredients: Sequence[Ingredient], measured_g: float | None = None) -> Nutrients:
    return per_100g(recipe_totals(ingredients), cooked_weight(ingredients, measured_g))


def ingredient_shares(ingredients: Sequence[Ingredient]) -> list[float]:
    """各食材熱量占比(0–1),供食材表顯示。總熱量為 0 時全部回傳 0。"""
    total = recipe_totals(ingredients).kcal
    if total <= 0:
        return [0.0 for _ in ingredients]
    return [ing.totals.kcal / total for ing in ingredients]


@dataclass(frozen=True)
class Estimate:
    mean: Nutrients    # 加權平均(每 100 g)
    kcal_min: float
    kcal_max: float


def aggregate_topk(values: Sequence[Nutrients], weights: Sequence[float] | None = None) -> Estimate:
    """top-k 結果的每 100 g 營養素加權平均與熱量範圍。weights 通常是檢索信心度,會重新正規化。"""
    if not values:
        raise ValueError("values must not be empty")
    if weights is None:
        weights = [1.0] * len(values)
    if len(weights) != len(values):
        raise ValueError("weights and values length mismatch")
    if any(w < 0 for w in weights):
        raise ValueError("weights must be >= 0")
    s = float(sum(weights))
    ws = [1.0 / len(values)] * len(values) if s == 0 else [w / s for w in weights]
    mean = ZERO
    for v, w in zip(values, ws):
        mean = mean + v.scale(w)
    kcals = [v.kcal for v in values]
    return Estimate(mean, min(kcals), max(kcals))


def intake_kcal(kcal_per_100g: float, grams: float) -> float:
    """總熱量 = 每 100 g 熱量 × 公克數 ÷ 100。"""
    if grams < 0:
        raise ValueError("grams must be >= 0")
    return kcal_per_100g * grams / 100.0


def intake_estimate(est: Estimate, grams: float) -> tuple[float, float, float]:
    """回傳 (平均, 最小, 最大) 總熱量。"""
    return (intake_kcal(est.mean.kcal, grams), intake_kcal(est.kcal_min, grams),
            intake_kcal(est.kcal_max, grams))


def portion_options(cooked_g: float | None = None, servings: float | None = None) -> list[tuple[str, float]]:
    """快捷鈕:(標籤, 公克)。人份數缺失時不提供「1 人份」;成品總重缺失時不提供「整份」。"""
    opts: list[tuple[str, float]] = []
    if cooked_g and servings and servings > 0:
        opts.append(("1 人份", round(cooked_g / servings, 1)))
    opts += [("100 g", 100.0), ("200 g", 200.0), ("300 g", 300.0)]
    if cooked_g:
        opts.append(("整份食譜", round(cooked_g, 1)))
    return opts


DEFAULT_GRAMS = 100.0
