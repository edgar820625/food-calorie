import pytest

from nutrition.parse import parse_line, parse_quantity
from nutrition.units import normalize_unit


@pytest.mark.parametrize("text, qty", [
    ("1 cup", 1), ("1/2 cup", 0.5), ("1 1/2 cups", 1.5), ("2-3 lb", 2.5),
    ("2 to 3 lb", 2.5), (".5 kg", 0.5), ("1.25 oz", 1.25),
])
def test_parse_quantity(text, qty):
    assert parse_quantity(text)[0] == pytest.approx(qty)


def test_parse_quantity_does_not_eat_words():
    assert parse_quantity("2 tomatoes")[0] == 2
    assert parse_quantity("2 oranges")[0] == 2
    assert parse_quantity("salt")[0] is None


def test_unit_case_matters():
    assert normalize_unit("T.") == "tbsp"
    assert normalize_unit("t") == "tsp"
    assert normalize_unit("c.") == "cup"
    assert normalize_unit("Tablespoons") == "tbsp"
    assert normalize_unit("onion") is None


@pytest.mark.parametrize("line, qty, unit, name", [
    ("1 c. firmly packed brown sugar", 1, "cup", "brown sugar"),
    ("1 1/2 tsp. vanilla", 1.5, "tsp", "vanilla"),
    ("½ cup milk", 0.5, "cup", "milk"),
    ("1½ cups flour", 1.5, "cup", "flour"),
    ("1 (8 oz.) pkg. cream cheese, softened", 8, "oz", "cream cheese"),
    ("2 (10 ounce) cans soup", 20, "oz", "soup"),
    ("2 to 3 lb. chicken wings", 2.5, "lb", "chicken wings"),
    ("2 T. butter", 2, "tbsp", "butter"),
    ("8 fl. oz milk", 8, "fl oz", "milk"),
    ("3 cloves garlic, minced", 3, "clove", "garlic"),
    ("1 large onion, chopped", 1, None, "onion"),
])
def test_parse_line(line, qty, unit, name):
    p = parse_line(line)
    assert p.qty == pytest.approx(qty)
    assert p.unit == unit
    assert p.name == name


def test_size_and_ignorable():
    assert parse_line("2 large eggs").size == "large"
    assert parse_line("salt and pepper to taste").ignorable
    assert parse_line("salt").ignorable
    assert not parse_line("1/2 tsp salt").ignorable


def test_ner_uses_word_boundaries_and_longest_term():
    ner = ["butter", "buttermilk"]
    assert parse_line("1 c. buttermilk", ner).name == "buttermilk"
    assert parse_line("1/2 c. butter, melted", ner).name == "butter"
