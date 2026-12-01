"""烹煮重量係數(熟重 / 生重)。數值一律來自 cooking_yields.yaml,程式內不放預設值。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_YIELDS_PATH = Path(__file__).with_name("cooking_yields.yaml")


@dataclass(frozen=True)
class YieldRule:
    keyword: str            # 食材名稱以此字詞結尾(可加複數 s/es)即套用,取最長者
    factor: float           # 熟重 / 生重
    source: str             # 出處,報告引用用
    absorbs_water: bool = False   # 吸水型(米、麵):食譜已列出水時不套用,避免重複計重
    fat_change_pct: float = 0.0   # 每 100 g 生重的脂肪變化(g),負值為流失


def load_yields(path: str | Path = DEFAULT_YIELDS_PATH) -> list[YieldRule]:
    path = Path(path)
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rules = []
    for r in data.get("rules") or []:
        if not r.get("source"):
            raise ValueError(f"烹煮係數 {r.get('keyword')} 缺少 source,不可使用沒有出處的數值")
        for kw in ([r["keyword"]] if isinstance(r["keyword"], str) else r["keyword"]):
            rules.append(YieldRule(kw.lower(), float(r["factor"]), r["source"],
                                   bool(r.get("absorbs_water", False)), float(r.get("fat_change_pct", 0.0))))
    return rules


def yield_for(name: str, line: str, rules: list[YieldRule], water_listed: bool) -> tuple[float, YieldRule | None]:
    """回傳 (係數, 套用的規則)。

    只比對名稱「結尾」:"long grain rice" 套用 rice,但 "rice vinegar" 不會。
    食材行若已標明 cooked(例如 "2 cups cooked rice"),代表量的是熟重,不再套用。
    """
    if re.search(r"\bcooked\b", line.lower()):
        return 1.0, None
    hits = [r for r in rules
            if re.search(rf"\b{re.escape(r.keyword)}(?:e?s)?$", name.lower().strip())
            and not (r.absorbs_water and water_listed)]
    if not hits:
        return 1.0, None
    rule = max(hits, key=lambda r: len(r.keyword))
    return rule.factor, rule
