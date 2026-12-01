"""整份食譜的營養計算:解析每行食材 → 比對 FDC → 換公克 → 套烹煮係數 → (油炸吸油) → 每 100 g。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from .fdc import WATER_NAMES, FdcFood, grams_for
from .parse import ParsedLine, parse_line
from .per100g import Ingredient, Nutrients, ZERO, cooked_weight, per_100g, recipe_totals
from .units import NEGLIGIBLE_UNITS
from .yields import YieldRule, yield_for

# 每行食材的狀態
OK, IGNORED, NO_QTY, NO_FOOD, NO_GRAMS = "ok", "ignored", "no_qty", "no_food", "no_grams"
FRYING = "frying_oil"   # 油炸用油行:不直接計入,改以吸油量估算(見 nutrition/frying.yaml)
NOT_FAILED = (OK, IGNORED, FRYING)
ABSORBED_OIL_NAME = "absorbed frying oil"


class Matcher(Protocol):
    def match(self, name: str) -> tuple[FdcFood | None, float]: ...


@dataclass(frozen=True)
class FryingSpec:
    """油炸類菜色的吸油估算設定。reference = SR Legacy 炸好的成品;oil = 吸入的油品。"""
    reference: FdcFood
    oil: FdcFood

    @property
    def fat_per_solids(self) -> float:
        n = self.reference.per_100g
        return n.fat_g / max(n.protein_g + n.carb_g, 1e-9)


def absorbed_oil_grams(ingredients: Sequence[Ingredient], spec: FryingSpec) -> float:
    """吸油量 = max(0, 參考比值 × 食譜(蛋白質 + 碳水) − 食譜原有脂肪)。單位:公克油(以油品脂肪含量換算)。"""
    t = recipe_totals(ingredients)
    fat_needed = spec.fat_per_solids * (t.protein_g + t.carb_g) - t.fat_g
    oil_fat_frac = spec.oil.per_100g.fat_g / 100.0
    return max(0.0, fat_needed) / max(oil_fat_frac, 1e-9)


@dataclass
class LineResult:
    pos: int
    parsed: ParsedLine
    status: str
    food: FdcFood | None = None
    grams: float | None = None
    yield_factor: float = 1.0
    yield_source: str | None = None
    fat_change_pct: float = 0.0

    @property
    def ingredient(self) -> Ingredient | None:
        if self.status != OK:
            return None
        per = ZERO if self.food is None else self.food.per_100g   # 水:0 kcal
        return Ingredient(self.parsed.name, self.grams, per, self.yield_factor, self.fat_change_pct)


@dataclass
class RecipeResult:
    lines: list[LineResult]
    totals: Nutrients
    cooked_g: float
    per_100g: Nutrients | None

    @property
    def n_failed(self) -> int:
        return sum(l.status not in NOT_FAILED for l in self.lines)

    @property
    def n_ignored(self) -> int:
        return sum(l.status in (IGNORED, FRYING) for l in self.lines)

    @property
    def n_ok(self) -> int:
        return sum(l.status == OK for l in self.lines)

    @property
    def absorbed_oil_g(self) -> float:
        return sum(l.grams or 0 for l in self.lines if l.parsed.name == ABSORBED_OIL_NAME)


def compute_line(pos: int, parsed: ParsedLine, matcher: Matcher, rules: Sequence[YieldRule],
                 water_listed: bool, frying_mode: str = "ignore") -> LineResult:
    if parsed.frying:
        # absorb:之後另加吸油量;ignore:抹鍋用油,量少略過;fail:確定油炸但無參考成品,無法估算
        return LineResult(pos, parsed, {"absorb": FRYING, "ignore": IGNORED, "fail": NO_QTY}[frying_mode])
    if parsed.ignorable or parsed.unit in NEGLIGIBLE_UNITS:
        return LineResult(pos, parsed, IGNORED)
    if parsed.qty is None:
        return LineResult(pos, parsed, NO_QTY)
    if parsed.name in WATER_NAMES:
        g = grams_for(parsed, None)
        return LineResult(pos, parsed, OK if g else NO_GRAMS, None, g)
    food, _ = matcher.match(parsed.name)
    if food is None:
        return LineResult(pos, parsed, NO_FOOD)
    g = grams_for(parsed, food)
    if g is None:
        return LineResult(pos, parsed, NO_GRAMS, food)
    factor, rule = yield_for(parsed.name, parsed.raw, list(rules), water_listed)
    return LineResult(pos, parsed, OK, food, g, factor, rule.source if rule else None,
                      rule.fat_change_pct if rule else 0.0)


def compute_recipe(lines: Sequence[str], ner: Sequence[str], matcher: Matcher,
                   rules: Sequence[YieldRule] = (), frying: FryingSpec | None = None,
                   frying_mode: str | None = None) -> RecipeResult:
    """frying 給定時(油炸類菜色)以吸油量取代油炸用油行;frying_mode 可覆寫為 "fail"。"""
    mode = frying_mode or ("absorb" if frying else "ignore")
    parsed = [parse_line(l, ner) for l in lines]
    water_listed = any(p.name in WATER_NAMES and p.qty for p in parsed)
    results = [compute_line(i, p, matcher, rules, water_listed, mode) for i, p in enumerate(parsed)]
    ings = [r.ingredient for r in results if r.ingredient is not None]
    if frying and mode == "absorb" and ings and any(r.status == FRYING for r in results):
        g = absorbed_oil_grams(ings, frying)
        if g > 0:
            line = ParsedLine(raw=f"(估算)油炸吸油 {g:.0f} g", qty=g, unit="g", name=ABSORBED_OIL_NAME)
            extra = LineResult(len(results), line, OK, frying.oil, g,
                               yield_source=f"frying reference: {frying.reference.description}")
            results.append(extra)
            ings.append(extra.ingredient)
    totals = recipe_totals(ings)
    cooked = cooked_weight(ings) if ings else 0.0
    return RecipeResult(results, totals, cooked, per_100g(totals, cooked) if cooked > 0 else None)
