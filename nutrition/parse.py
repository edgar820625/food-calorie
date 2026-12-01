"""食材用量解析(自寫規則)。針對 RecipeNLG 常見格式,例如:

    "1 c. firmly packed brown sugar"
    "1 1/2 tsp. vanilla"
    "1 (8 oz.) pkg. cream cheese, softened"
    "2 to 3 lb. chicken wings"
    "salt and pepper to taste"
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Sequence

from .units import CONTAINERS, normalize_unit, unit_kind

_UNICODE_FRACTIONS = {
    "½": "1/2", "⅓": "1/3", "⅔": "2/3", "¼": "1/4", "¾": "3/4", "⅕": "1/5",
    "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8", "⅙": "1/6", "⅚": "5/6",
}
# 順序重要:帶分數與分數要排在整數前面,否則 "1/2" 只會吃到 "1"
_NUM = r"\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?|\.\d+"
_QTY_RE = re.compile(rf"^\s*({_NUM})(?:\s*(?:-|–|to|or)\s*({_NUM}))?\s*")
_PAREN_RE = re.compile(rf"^\(\s*(?:about\s+)?({_NUM})\s*-?\s*([A-Za-z. ]+?)\s*\.?\s*\)\s*")
_UNIT_RE = re.compile(r"^(fl\.?\s*oz|fluid\s+ounces?|[A-Za-z]+\.?)(?=\s|$|,)")
_SIZE_RE = re.compile(r"\b(large|medium|small)\b")
_FRY_RE = re.compile(r"\b(for (deep[- ]?)?(fat )?fry(ing)?|deep[- ]?(fat[- ]?)?fry(ing)?|frying)\b")
_OIL_RE = re.compile(r"\b(oil|shortening|lard|crisco|grease|fat)\b")
_IGNORE_RE = re.compile(r"\b(to taste|for garnish|for serving|as needed|optional|for greasing|cooking spray|nonstick spray|food coloring|coloring)\b")
_DESCRIPTORS = {
    "fresh", "freshly", "chopped", "finely", "coarsely", "diced", "minced", "sliced", "thinly",
    # 不含 "ground":ground beef / ground cinnamon 是不同食材
    "grated", "shredded", "softened", "melted", "beaten", "peeled", "cubed", "crushed",
    "packed", "firmly", "lightly", "divided", "drained", "rinsed", "cut", "into", "pieces",
    "large", "medium", "small", "about", "of", "plus", "more", "room", "temperature", "and",
}
SEASONINGS = {"salt", "pepper", "black pepper", "salt and pepper", "white pepper"}
# 熱量與重量都可忽略、且常以「片 / 個」計量而無法換算的香料
NEGLIGIBLE_NAMES = {"bay leaf", "bay leaves", "whole cloves", "cinnamon stick"}


@dataclass(frozen=True)
class ParsedLine:
    raw: str
    qty: float | None
    unit: str | None          # 標準單位,或 None(計數,例如 "2 eggs")
    name: str                 # 食材名稱(小寫)
    size: str | None = None   # large / medium / small
    ignorable: bool = False   # "to taste" 等無法定量、熱量可忽略的行
    frying: bool = False      # 油炸用油("oil for deep frying"),由 nutrition/recipe.py 另行估算吸油量

    @property
    def kind(self) -> str:
        return unit_kind(self.unit)


def normalize_text(s: str) -> str:
    for ch, frac in _UNICODE_FRACTIONS.items():
        s = s.replace(ch, f" {frac} ")
    s = unicodedata.normalize("NFKC", s).replace("⁄", "/")
    return " ".join(s.split())


def _num(text: str) -> float:
    total = 0.0
    for part in text.split():
        if "/" in part:
            a, b = part.split("/")
            total += float(a) / float(b)
        else:
            total += float(part)
    return total


def parse_quantity(text: str) -> tuple[float | None, str]:
    """回傳 (數量, 剩餘文字)。範圍取平均,如 "2-3" → 2.5。"""
    m = _QTY_RE.match(text)
    if not m:
        return None, text
    try:
        lo = _num(m.group(1))
        q = (lo + _num(m.group(2))) / 2 if m.group(2) else lo
    except (ValueError, ZeroDivisionError):
        return None, text
    return q, text[m.end():]


def _strip_ascii_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _clean_name(rest: str) -> str:
    rest = re.sub(r"\([^)]*\)", " ", rest)
    rest = rest.split(",")[0]
    words = [w for w in re.findall(r"[a-z][a-z'-]*", rest.lower()) if w not in _DESCRIPTORS]
    return " ".join(words)


def _pick_ner(line_lower: str, ner_terms: Sequence[str]) -> str | None:
    # 用字詞邊界比對,避免 "butter" 誤中 "buttermilk"
    hits = [t.lower() for t in ner_terms
            if t and re.search(rf"\b{re.escape(t.lower())}\b", line_lower)]
    return max(hits, key=len) if hits else None


def parse_line(line: str, ner_terms: Sequence[str] = ()) -> ParsedLine:
    s = normalize_text(line)
    lower = _strip_ascii_accents(s.lower())
    qty, rest = parse_quantity(s)

    # 括號包裝重量:"1 (8 oz.) package cream cheese" → 8 oz
    pkg_qty, pkg_unit = None, None
    m = _PAREN_RE.match(rest)
    if m:
        u = normalize_unit(m.group(2).split()[0])
        if u and unit_kind(u) in ("mass", "volume"):
            pkg_qty, pkg_unit = _num(m.group(1)), u
            rest = rest[m.end():]

    unit = None
    m = _UNIT_RE.match(rest)
    if m:
        token = m.group(1)
        u = "fl oz" if re.match(r"^(fl|fluid)", token, re.I) else normalize_unit(token)
        if u:
            unit, rest = u, rest[m.end():].lstrip(" .")

    if pkg_unit and (unit is None or unit in CONTAINERS):
        qty, unit = (qty or 1.0) * pkg_qty, pkg_unit

    name = _pick_ner(lower, ner_terms) or _clean_name(rest)
    size_m = _SIZE_RE.search(lower)
    ignorable = (bool(_IGNORE_RE.search(lower)) or (qty is None and name in SEASONINGS)
                 or name in NEGLIGIBLE_NAMES)
    # 油炸用油:名稱是油脂且提到油炸。"1 3-lb. frying chicken" 名稱是 chicken,不算
    frying = bool(_FRY_RE.search(lower)) and bool(_OIL_RE.search(name))
    return ParsedLine(raw=line, qty=qty, unit=unit, name=name,
                      size=size_m.group(1) if size_m else None, ignorable=ignorable and not frying,
                      frying=frying)
