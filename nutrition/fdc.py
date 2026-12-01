"""USDA FoodData Central(SR Legacy CSV)載入、食材名稱比對、份量換公克。

需要的檔案(放在同一資料夾):food.csv、food_nutrient.csv、food_portion.csv
下載:https://fdc.nal.usda.gov/download-datasets → SR Legacy → CSV
"""
from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .parse import ParsedLine
from .per100g import Nutrients
from .units import CONTAINERS, MASS_G, NEGLIGIBLE_UNITS, VOLUME_ML, normalize_unit, unit_kind

# FDC nutrient id
NUTRIENT_IDS = {"kcal": 1008, "protein_g": 1003, "fat_g": 1004, "carb_g": 1005}


@dataclass(frozen=True)
class Portion:
    amount: float
    text: str          # 例如 "cup, chopped"、"large"、"tbsp"
    gram_weight: float

    @property
    def unit(self) -> str | None:
        t = self.text.strip()
        if re.match(r"^(fl\.?\s*oz|fluid ounce)", t, re.I):
            return "fl oz"
        m = re.match(r"[A-Za-z]+", t)
        return normalize_unit(m.group(0)) if m else None


@dataclass
class FdcFood:
    fdc_id: int
    description: str
    per_100g: Nutrients
    portions: list[Portion] = field(default_factory=list)


def load_sr_legacy(folder: str | Path) -> dict[int, FdcFood]:
    folder = Path(folder)
    foods: dict[int, FdcFood] = {}
    with open(folder / "food.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("data_type", "sr_legacy_food") == "sr_legacy_food":
                fid = int(row["fdc_id"])
                foods[fid] = FdcFood(fid, row["description"], Nutrients(0.0))

    values: dict[int, dict[str, float]] = defaultdict(dict)
    by_id = {v: k for k, v in NUTRIENT_IDS.items()}
    with open(folder / "food_nutrient.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = by_id.get(int(row["nutrient_id"]))
            fid = int(row["fdc_id"])
            if key and fid in foods and row["amount"]:
                values[fid][key] = float(row["amount"])

    for fid, food in foods.items():
        v = values.get(fid, {})
        p, fat, c = v.get("protein_g", 0.0), v.get("fat_g", 0.0), v.get("carb_g", 0.0)
        # 缺能量值時用 Atwater 一般係數 4/9/4 補算
        kcal = v["kcal"] if "kcal" in v else 4 * p + 9 * fat + 4 * c
        food.per_100g = Nutrients(kcal, p, fat, c)

    portion_path = folder / "food_portion.csv"
    if portion_path.exists():
        with open(portion_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fid = int(row["fdc_id"])
                if fid not in foods or not row["gram_weight"]:
                    continue
                text = " ".join(x for x in (row.get("portion_description", ""),
                                            row.get("modifier", "")) if x).strip()
                amount = float(row["amount"]) if row.get("amount") else 1.0
                if amount > 0 and text:
                    foods[fid].portions.append(Portion(amount, text, float(row["gram_weight"])))
    return foods


# ---------- 名稱比對 ----------

_STOP = {"of", "and", "or", "with", "the", "a", "in", "for", "to", "fresh", "style", "type"}


def _singular(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("oes"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokenize(s: str) -> list[str]:
    s = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    return [_singular(w) for w in re.findall(r"[a-z]+", s) if w not in _STOP]


class FdcMatcher:
    """以詞彙覆蓋率比對食材名稱與 SR Legacy 描述。

    分數 = 覆蓋率(查詢詞出現在描述的比例)+ 0.3·精確率 + 0.2·(描述首段全在查詢中) + 0.1·raw
    覆蓋率低於 min_coverage 視為找不到。常見食材可在 overrides 檔手動指定 fdc_id。
    """

    def __init__(self, foods: dict[int, FdcFood], overrides: dict[str, int | str] | None = None,
                 min_coverage: float = 1.0):
        self.foods = foods
        # override 的值可以是 fdc_id,也可以是 SR Legacy 的完整描述(較易讀、易核對)
        by_desc = {f.description: fid for fid, f in foods.items()}
        self.overrides: dict[str, int] = {}
        for k, v in (overrides or {}).items():
            fid = v if isinstance(v, int) else by_desc.get(v)
            if fid is None or fid not in foods:
                raise ValueError(f"override {k!r} → {v!r} 在 FDC 資料中找不到")
            self.overrides[k.lower()] = fid
        self.min_coverage = min_coverage
        self._tokens: dict[int, set[str]] = {}
        self._head: dict[int, set[str]] = {}
        self._inv: dict[str, set[int]] = defaultdict(set)
        for fid, food in foods.items():
            toks = set(tokenize(food.description))
            self._tokens[fid] = toks
            self._head[fid] = set(tokenize(food.description.split(",")[0]))
            for t in toks:
                self._inv[t].add(fid)
        self._cache: dict[str, tuple[FdcFood | None, float]] = {}

    @classmethod
    def from_files(cls, fdc_dir: str | Path, overrides_yaml: str | Path | None = None, **kw):
        overrides = {}
        if overrides_yaml and Path(overrides_yaml).exists():
            overrides = (yaml.safe_load(Path(overrides_yaml).read_text(encoding="utf-8")) or {}).get(
                "overrides") or {}
        return cls(load_sr_legacy(fdc_dir), overrides, **kw)

    def match(self, name: str) -> tuple[FdcFood | None, float]:
        key = name.lower().strip()
        if key in self._cache:
            return self._cache[key]
        if key in self.overrides:
            result = (self.foods[self.overrides[key]], 9.0)
        else:
            result = self._score(key)
        self._cache[key] = result
        return result

    def _score(self, name: str) -> tuple[FdcFood | None, float]:
        q = set(tokenize(name))
        if not q:
            return None, 0.0
        candidates = set().union(*(self._inv.get(t, set()) for t in q))
        best, best_score = None, 0.0
        for fid in candidates:
            d = self._tokens[fid]
            inter = len(q & d)
            coverage = inter / len(q)
            if coverage < self.min_coverage:
                continue
            score = (coverage + 0.3 * inter / len(d)
                     + 0.2 * (self._head[fid] <= q) + 0.1 * ("raw" in d))
            # 同分時取描述較短者,結果才穩定
            if score > best_score or (score == best_score and best is not None
                                      and len(self.foods[fid].description) < len(best.description)):
                best, best_score = self.foods[fid], score
        return best, best_score


# ---------- 份量換公克 ----------

WATER_NAMES = {"water", "ice", "ice water", "cold water", "hot water", "warm water", "boiling water"}


def grams_for(parsed: ParsedLine, food: FdcFood | None) -> float | None:
    """把解析後的用量換成公克;無法換算回傳 None。

    - 質量單位:定義值換算
    - 體積單位:水用 1 g/ml;其他用 USDA 份量資料推出密度
    - 計數(顆、瓣、片…):用 USDA 份量資料的單位重量,依 large / medium / small 挑選
    """
    if parsed.qty is None:
        return None
    qty, unit, kind = parsed.qty, parsed.unit, parsed.kind
    if kind == "mass":
        return qty * MASS_G[unit]
    if kind == "volume":
        ml = qty * VOLUME_ML[unit]
        if parsed.name in WATER_NAMES:
            return ml
        if food is None:
            return None
        vols = [p for p in food.portions if unit_kind(p.unit) == "volume"]
        if not vols:
            return None
        same = [p for p in vols if p.unit == unit]
        p = (same or vols)[0]
        return ml * p.gram_weight / (p.amount * VOLUME_ML[p.unit])
    # 計數
    if unit in NEGLIGIBLE_UNITS or food is None:
        return None
    if unit == "stick" and not any(re.search(r"\bstick", p.text, re.I) for p in food.portions):
        # 美制 1 stick(奶油 / 乳瑪琳)定義為 1/2 cup,改用體積換算
        return grams_for(ParsedLine(parsed.raw, qty * 0.5, "cup", parsed.name, parsed.size), food)
    counts = [p for p in food.portions if unit_kind(p.unit) == "count" or p.unit is None]
    if not counts:
        return None
    def find(word: str) -> Portion | None:
        hit = [p for p in counts if re.search(rf"\b{re.escape(word)}", p.text, re.I)]
        return hit[0] if hit else None

    if unit in CONTAINERS:
        # "1 can soup":只接受份量資料裡明確的 can;找不到時不要套用「1 顆」的重量
        p = find(unit)
        return qty * p.gram_weight / p.amount if p else None
    for w in (unit, parsed.size, "medium"):
        p = find(w) if w else None
        if p:
            return qty * p.gram_weight / p.amount
    return qty * counts[0].gram_weight / counts[0].amount
