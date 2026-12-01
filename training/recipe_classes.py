"""把 RecipeNLG 食譜標題對應到 Food-101 類別(規則比對)。純函式。

規則:
1. 每類有一組英文樣式(預設為類別名稱,另補同義詞),以字詞邊界比對,允許複數 s/es
2. 標題同時命中多類時取最長的樣式(最具體)
3. 標題含「非成品」字詞(frosting、sauce、mix…)直接排除
4. 標題含其他菜色類型字詞(soup、salad、cake…)且該字詞不在命中的樣式中 → 排除,
   例如 "apple pie bars"、"taco salad"、"pizza dip"
"""
from __future__ import annotations

import re
import unicodedata

from retrieval.food101 import CLASSES, en_name

SYNONYMS: dict[str, list[str]] = {
    "cup_cakes": ["cupcake", "cup cake"],
    "donuts": ["donut", "doughnut"],
    "macaroni_and_cheese": ["macaroni and cheese", "mac and cheese", "mac n cheese", "macaroni cheese"],
    "omelette": ["omelette", "omelet"],
    "spaghetti_bolognese": ["spaghetti bolognese", "bolognese"],
    "spaghetti_carbonara": ["spaghetti carbonara", "carbonara"],
    "gyoza": ["gyoza", "potsticker", "pot sticker"],
    "dumplings": ["dumpling", "wonton"],
    "french_fries": ["french fries", "french fried potatoes", "oven fries"],
    "fish_and_chips": ["fish and chips", "fish n chips"],
    "lobster_roll_sandwich": ["lobster roll"],
    "grilled_cheese_sandwich": ["grilled cheese"],
    "pulled_pork_sandwich": ["pulled pork sandwich", "pulled pork"],
    "chicken_wings": ["chicken wing", "buffalo wing", "hot wing"],
    "cheese_plate": ["cheese plate", "cheese board", "cheese platter"],
    "beef_tartare": ["beef tartare", "steak tartare"],
    "hot_and_sour_soup": ["hot and sour soup"],
    "nachos": ["nacho"],
    "tacos": ["taco"],
    "baby_back_ribs": ["baby back ribs", "baby back rib"],
    "fried_calamari": ["fried calamari", "fried squid"],
    "chicken_quesadilla": ["chicken quesadilla"],
    "breakfast_burrito": ["breakfast burrito"],
    "frozen_yogurt": ["frozen yogurt"],
    "pho": ["pho"],
}

NON_DISH = {
    "frosting", "icing", "glaze", "filling", "topping", "dressing", "mix", "seasoning", "rub",
    "marinade", "sauce", "dough", "crust", "spread", "syrup",
}
DISH_TYPES = {
    "soup", "salad", "cake", "pie", "pudding", "bars", "bar", "cookie", "cookies", "muffin",
    "muffins", "bread", "casserole", "dip", "smoothie", "shake", "cocktail", "martini", "drink",
    "sandwich", "pizza", "tart", "roll", "rolls", "cupcake", "cupcakes", "fudge", "brownies",
    "brownie", "candy", "ice cream", "cheesecake", "waffles", "pancakes",
}


def normalize_title(title: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", title.lower()) if not unicodedata.combining(c))
    s = s.replace("&", " and ").replace("'n'", " n ").replace("’", "'")
    return " ".join(re.findall(r"[a-z0-9']+", s))


def _stem(pattern: str) -> str:
    """最後一個字去掉複數 s,讓 "pancakes" 也能比對到 "pancake"。"""
    head, _, last = pattern.rpartition(" ")
    if len(last) > 3 and last.endswith("s") and not last.endswith("ss"):
        last = last[:-1]
    return f"{head} {last}".strip()


def _patterns() -> list[tuple[str, str, re.Pattern]]:
    out = []
    for c in CLASSES:
        for p in SYNONYMS.get(c, [en_name(c)]):
            out.append((c, p, re.compile(rf"\b{re.escape(_stem(p))}(?:e?s)?\b")))
    return sorted(out, key=lambda x: len(x[1]), reverse=True)


_PATTERNS = _patterns()
_DISH_RX = re.compile(r"\b(" + "|".join(sorted(map(re.escape, DISH_TYPES), key=len, reverse=True)) + r")\b")


def match_class(title: str) -> str | None:
    t = normalize_title(title)
    if set(t.split()) & NON_DISH:
        return None
    for cls, _, rx in _PATTERNS:
        m = rx.search(t)
        if m:
            # 命中區段以外若還有其他菜色類型字詞,代表是衍生品("apple pie bars")
            rest = f"{t[:m.start()]} {t[m.end():]}"
            return None if _DISH_RX.search(rest) else cls
    return None
