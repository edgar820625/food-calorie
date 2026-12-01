"""單位正規化與換算。質量與體積換算採美制單位的定義值;體積換公克需食材密度,由 USDA 份量資料提供。"""
from __future__ import annotations

# 定義值(精確)
MASS_G: dict[str, float] = {
    "mg": 0.001, "g": 1.0, "kg": 1000.0,
    "oz": 28.349523125, "lb": 453.59237,
}
VOLUME_ML: dict[str, float] = {
    "ml": 1.0, "cl": 10.0, "dl": 100.0, "l": 1000.0,
    "tsp": 4.92892159375, "tbsp": 14.78676478125, "fl oz": 29.5735295625,
    "cup": 236.5882365, "pint": 473.176473, "quart": 946.352946, "gallon": 3785.411784,
}
# 沒有固定重量,需靠食材份量資料或括號內包裝重量
COUNT_UNITS = {
    "clove", "slice", "stick", "can", "package", "jar", "bottle", "box", "envelope", "bag",
    "bunch", "head", "sprig", "stalk", "piece", "pinch", "dash", "container", "carton",
}
CONTAINERS = {"can", "package", "jar", "bottle", "box", "envelope", "bag", "container", "carton"}
NEGLIGIBLE_UNITS = {"pinch", "dash"}   # 熱量可忽略,視為略過

_ALIASES: dict[str, str] = {}


def _add(canonical: str, *aliases: str) -> None:
    for a in (canonical, *aliases):
        _ALIASES[a] = canonical


_add("mg", "milligram", "milligrams")
_add("g", "gr", "grs", "gram", "grams", "gm", "gms")
_add("kg", "kgs", "kilogram", "kilograms")
_add("oz", "ozs", "ounce", "ounces")
_add("lb", "lbs", "pound", "pounds")
_add("ml", "mls", "milliliter", "milliliters", "millilitre", "millilitres")
_add("cl", "centiliter", "centiliters")
_add("dl", "deciliter", "deciliters")
_add("l", "liter", "liters", "litre", "litres")
_add("tsp", "tsps", "teaspoon", "teaspoons", "tspn")
_add("tbsp", "tbsps", "tbs", "tbl", "tbls", "tblsp", "tablespoon", "tablespoons")
_add("cup", "c", "cups")
_add("pint", "pt", "pts", "pints")
_add("quart", "qt", "qts", "quarts")
_add("gallon", "gal", "gals", "gallons")
for _u in COUNT_UNITS:
    _add(_u, _u + "s", _u + "es")
_add("package", "pkg", "pkgs", "pkt", "packet", "packets")
_add("container", "cont")


def normalize_unit(token: str) -> str | None:
    """把單位字樣轉成標準名稱;不是單位回傳 None。

    大小寫有意義:食譜慣例中 "T" 是大匙、"t" 是小匙。
    """
    tok = token.strip().rstrip(".")
    if tok == "T":
        return "tbsp"
    if tok == "t":
        return "tsp"
    return _ALIASES.get(tok.lower())


def unit_kind(unit: str | None) -> str:
    if unit in MASS_G:
        return "mass"
    if unit in VOLUME_ML:
        return "volume"
    return "count"
