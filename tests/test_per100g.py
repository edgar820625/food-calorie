import pytest

from nutrition.per100g import (Ingredient, Nutrients, aggregate_topk, cooked_weight,
                               ingredient_shares, intake_estimate, intake_kcal, per_100g,
                               portion_options, recipe_per_100g, recipe_totals)

# 以下營養數值只是測試用的整數,不是真實食材資料
A = Ingredient("a", raw_grams=200, per_100g=Nutrients(100, 10, 5, 0), yield_factor=2.0)
B = Ingredient("b", raw_grams=100, per_100g=Nutrients(200, 0, 10, 40), yield_factor=0.5)


def test_totals():
    t = recipe_totals([A, B])
    assert t == Nutrients(400, 20, 20, 40)


def test_cooked_weight_uses_yield_factor():
    assert cooked_weight([A, B]) == pytest.approx(200 * 2.0 + 100 * 0.5)


def test_cooked_weight_prefers_measured():
    assert cooked_weight([A, B], measured_g=300) == 300


def test_per_100g_formula():
    # 400 kcal / 450 g × 100
    assert recipe_per_100g([A, B]).kcal == pytest.approx(400 / 450 * 100)
    assert per_100g(Nutrients(250), 500).kcal == pytest.approx(50)


def test_per_100g_rejects_zero_weight():
    with pytest.raises(ValueError):
        per_100g(Nutrients(100), 0)


def test_ingredient_shares_sum_to_one():
    shares = ingredient_shares([A, B])
    assert shares == pytest.approx([0.5, 0.5])
    assert ingredient_shares([]) == []


def test_aggregate_topk_weighted_mean_and_range():
    est = aggregate_topk([Nutrients(100), Nutrients(200), Nutrients(400)], [0.5, 0.25, 0.25])
    assert est.mean.kcal == pytest.approx(200)
    assert (est.kcal_min, est.kcal_max) == (100, 400)


def test_aggregate_topk_renormalizes_and_handles_zero_weights():
    assert aggregate_topk([Nutrients(100), Nutrients(300)], [2, 2]).mean.kcal == pytest.approx(200)
    assert aggregate_topk([Nutrients(100), Nutrients(300)], [0, 0]).mean.kcal == pytest.approx(200)


def test_intake():
    assert intake_kcal(250, 300) == pytest.approx(750)
    est = aggregate_topk([Nutrients(100), Nutrients(300)])
    assert intake_estimate(est, 200) == pytest.approx((400, 200, 600))
    with pytest.raises(ValueError):
        intake_kcal(100, -1)


def test_portion_options_without_servings_has_no_one_serving():
    labels = [l for l, _ in portion_options(cooked_g=800, servings=None)]
    assert "1 人份" not in labels and "整份食譜" in labels


def test_portion_options_with_servings():
    opts = dict(portion_options(cooked_g=800, servings=4))
    assert opts["1 人份"] == 200 and opts["整份食譜"] == 800


def test_portion_options_category_level():
    # Food-101 類別層級沒有成品重與人份 → 只有固定公克數
    assert [g for _, g in portion_options()] == [100, 200, 300]
