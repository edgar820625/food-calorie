import pytest

from nutrition.fdc import grams_for
from nutrition.parse import parse_line
from nutrition.recipe import IGNORED, NO_FOOD, NO_GRAMS, OK, compute_recipe
from nutrition.yields import YieldRule, load_yields


def test_match_prefers_head_word(matcher):
    assert matcher.match("butter")[0].fdc_id == 2            # 不是 peanut butter
    assert matcher.match("peanut butter")[0].fdc_id == 3
    assert matcher.match("all-purpose flour")[0].fdc_id == 1
    assert matcher.match("eggs")[0].fdc_id == 4               # 複數
    assert matcher.match("chocolate chips")[0] is None


def test_overrides_win(foods):
    from nutrition.fdc import FdcMatcher
    m = FdcMatcher(foods, overrides={"spaghetti": 5})
    assert m.match("spaghetti")[0].fdc_id == 5


def test_grams_for(foods):
    flour, butter, egg = foods[1], foods[2], foods[4]
    assert grams_for(parse_line("1 c. flour"), flour) == pytest.approx(125)
    assert grams_for(parse_line("1/2 cup flour"), flour) == pytest.approx(62.5)
    assert grams_for(parse_line("1 tsp flour"), flour) == pytest.approx(125 / 48, rel=1e-4)
    assert grams_for(parse_line("2 tbsp butter"), butter) == pytest.approx(28)
    assert grams_for(parse_line("1 stick butter"), butter) == pytest.approx(113)
    assert grams_for(parse_line("2 eggs"), egg) == pytest.approx(88)        # 預設 medium
    assert grams_for(parse_line("2 large eggs"), egg) == pytest.approx(100)
    assert grams_for(parse_line("8 oz. cream cheese"), None) == pytest.approx(226.796, rel=1e-4)
    assert grams_for(parse_line("2 c. water"), None) == pytest.approx(473.176, rel=1e-4)
    assert grams_for(parse_line("1 can eggs"), egg) is None                # 容器沒有份量 → 不亂猜
    # 沒有 stick 份量時:1 stick = 1/2 cup;測試資料的 flour 1 cup = 125 g
    assert grams_for(parse_line("1 stick flour"), flour) == pytest.approx(62.5)


def test_overrides_accept_description(foods):
    from nutrition.fdc import FdcMatcher
    m = FdcMatcher(foods, overrides={"yolk": "Egg, whole, raw, fresh"})
    assert m.match("yolk")[0].fdc_id == 4
    with pytest.raises(ValueError):
        FdcMatcher(foods, overrides={"x": "No such food"})


def test_negligible_spices_are_ignored():
    assert parse_line("1 bay leaf").ignorable
    assert parse_line("2 drops red food coloring").ignorable


def test_compute_recipe(matcher):
    lines = ["2 c. flour", "1/2 c. water", "salt to taste"]
    r = compute_recipe(lines, ["flour", "water", "salt"], matcher)
    assert [l.status for l in r.lines] == [OK, OK, IGNORED]
    assert r.totals.kcal == pytest.approx(400 * 2.5)
    water_g = 0.5 * 236.5882365
    assert r.cooked_g == pytest.approx(250 + water_g)
    assert r.per_100g.kcal == pytest.approx(1000 / (250 + water_g) * 100)
    assert r.n_failed == 0


def test_compute_recipe_counts_failures(matcher):
    r = compute_recipe(["1 c. chocolate chips", "1 can eggs", "flour"], ["chocolate chips"], matcher)
    assert [l.status for l in r.lines] == [NO_FOOD, NO_GRAMS, "no_qty"]
    assert r.n_failed == 3 and r.per_100g is None


RULE = YieldRule("pasta", 2.0, "test fixture", absorbs_water=True)


def test_yield_applied_without_water(matcher):
    r = compute_recipe(["100 g pasta"], ["pasta"], matcher, [RULE])
    assert r.cooked_g == pytest.approx(200)
    assert r.lines[0].yield_source == "test fixture"


def test_yield_skipped_when_water_listed_or_cooked(matcher):
    r = compute_recipe(["100 g pasta", "1 c. water"], ["pasta", "water"], matcher, [RULE])
    assert r.lines[0].yield_factor == 1.0
    r = compute_recipe(["200 g cooked pasta"], ["pasta"], matcher, [RULE])
    assert r.lines[0].yield_factor == 1.0


def test_load_yields_requires_source(tmp_path):
    p = tmp_path / "y.yaml"
    p.write_text("rules:\n  - keyword: rice\n    factor: 2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_yields(p)


def test_bundled_yields_all_have_sources():
    rules = load_yields()
    assert rules and all(r.source for r in rules)
    kws = {r.keyword for r in rules}
    assert {"rice", "pasta", "bacon", "ground beef"} <= kws   # 清單型 keyword 會展開


def test_yield_matches_name_ending_only():
    from nutrition.yields import yield_for
    rules = [YieldRule("rice", 2.8, "t", absorbs_water=True), YieldRule("chicken breast", 0.7, "t")]
    assert yield_for("long grain rice", "1 c. long grain rice", rules, False)[0] == 2.8
    assert yield_for("rice vinegar", "2 T. rice vinegar", rules, False)[0] == 1.0
    assert yield_for("chicken breasts", "2 lb. chicken breasts", rules, False)[0] == 0.7


@pytest.mark.parametrize("line, frying", [
    ("oil for deep frying", True),
    ("oil (for deep-fat frying)", True),
    ("2 c. cooking oil for deep frying", True),
    ("Crisco for frying", True),
    ("1 3-lb. frying chicken", False),     # 名稱是 chicken
    ("12 frying oysters", False),
    ("2 Tbsp. oil", False),
])
def test_frying_line_detection(line, frying):
    assert parse_line(line).frying is frying


def test_absorbed_oil_from_reference_ratio(foods, matcher):
    from nutrition.recipe import ABSORBED_OIL_NAME, FRYING, FryingSpec
    spec = FryingSpec(reference=foods[7], oil=foods[6])        # 參考成品 脂肪 /(蛋白 + 碳水)= 15 / 35
    r = compute_recipe(["2 c. flour", "oil for deep frying"], ["flour"], matcher, frying=spec)
    assert r.lines[1].status == FRYING and r.n_failed == 0
    # 麵粉 250 g:蛋白 25、脂肪 2.5、碳水 200 → 需要脂肪 15/35 × 225 − 2.5
    expected = 15 / 35 * 225 - 2.5
    assert r.absorbed_oil_g == pytest.approx(expected)
    assert r.lines[-1].parsed.name == ABSORBED_OIL_NAME
    assert r.totals.kcal == pytest.approx(1000 + expected * 8.84)
    assert r.cooked_g == pytest.approx(250 + expected)


def test_frying_line_with_quantity_is_not_counted_as_eaten(foods, matcher):
    from nutrition.recipe import FryingSpec
    spec = FryingSpec(reference=foods[7], oil=foods[6])
    with_qty = compute_recipe(["2 c. flour", "4 c. oil for frying"], ["flour", "oil"], matcher, frying=spec)
    without = compute_recipe(["2 c. flour", "oil for frying"], ["flour"], matcher, frying=spec)
    assert with_qty.totals.kcal == pytest.approx(without.totals.kcal)


def test_frying_modes_for_other_classes(matcher):
    r = compute_recipe(["2 c. flour", "oil for frying"], ["flour"], matcher)          # 一般類別:抹鍋油略過
    assert r.lines[1].status == "ignored" and r.n_failed == 0
    r = compute_recipe(["2 c. flour", "oil for frying"], ["flour"], matcher, frying_mode="fail")
    assert r.n_failed == 1


def test_fat_change_reduces_kcal(matcher):
    from nutrition.per100g import Ingredient, Nutrients
    ing = Ingredient("bacon", 100, Nutrients(400, 10, 40, 0), yield_factor=0.3, fat_change_pct=-30)
    assert ing.totals.fat_g == pytest.approx(10)
    assert ing.totals.kcal == pytest.approx(400 - 270)
    assert ing.cooked_grams == pytest.approx(30)
    # 流失量不會超過原有脂肪
    lean = Ingredient("x", 100, Nutrients(100, 20, 2, 0), fat_change_pct=-30)
    assert lean.totals.fat_g == 0 and lean.totals.kcal == pytest.approx(100 - 18)
