import pytest

from db.store import connect, get_recipe, insert_recipe, recipes_by_class
from nutrition.recipe import compute_recipe
from training.recipe_classes import match_class


@pytest.mark.parametrize("title, cls", [
    ("Chicken Fried Rice", "fried_rice"),
    ("Grandma's Apple Pie", "apple_pie"),
    ("Easy Beef Tacos", "tacos"),
    ("Mac & Cheese", "macaroni_and_cheese"),
    ("Crème Brûlée", "creme_brulee"),
    ("Buttermilk Pancakes", "pancakes"),
    ("Spring Rolls", "spring_rolls"),
    ("Steak Tartare", "beef_tartare"),
    ("Apple Pie Bars", None),          # 衍生品
    ("Taco Salad", None),
    ("Cream Cheese Frosting", None),   # 非成品
    ("Pizza Dough", None),
    ("Meat Loaf", None),               # 不在 101 類
])
def test_match_class(title, cls):
    assert match_class(title) == cls


def test_store_roundtrip(tmp_path, matcher):
    conn = connect(tmp_path / "t.db")
    r = compute_recipe(["2 c. flour", "1/2 c. water", "salt to taste"], ["flour", "water"], matcher)
    rid = insert_recipe(conn, title="Test Bread", cls="garlic_bread", result=r,
                        steps=["Mix.", "Bake."], link="example")
    rec = get_recipe(conn, rid)
    assert rec["title"] == "Test Bread" and rec["servings"] is None
    assert rec["kcal_100g"] == pytest.approx(r.per_100g.kcal)
    assert [i["status"] for i in rec["ingredients"]] == ["ok", "ok", "ignored"]
    assert rec["ingredients"][0]["fdc_id"] == 1
    assert rec["steps"] == ["Mix.", "Bake."]
    assert recipes_by_class(conn, "garlic_bread")[0]["id"] == rid
    assert get_recipe(conn, 999) is None
