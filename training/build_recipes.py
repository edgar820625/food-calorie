"""RecipeNLG → 對應 Food-101 類別 → 食材解析與營養計算 → 篩選 → 寫入 SQLite。

範例(先用 --limit 小量試跑):
    python -m training.build_recipes --limit 200000
    python -m training.build_recipes --overwrite

篩選規則:
1. 所有食材行都必須成功換算(--max-failed,預設 0),否則熱量會被低估
2. 每 100 g 熱量需在 [10, 900] kcal:900 為純脂肪的物理上限(9 kcal/g),10 為排除明顯解析錯誤的下限
3. 同類別內,與中位數差距超過 3 倍 MAD 的視為離群值
4. 每類最多保留 --keep 筆(隨機抽樣,固定 seed)

輸出:recipes.db、results/build_recipes_summary.json、
      results/unmatched_names.csv(找不到 FDC 的食材,用來補 fdc_overrides.yaml)、
      results/parse_audit.csv(抽 50 行供人工核對公克數)
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from db.store import connect, insert_recipe
import yaml

from nutrition.fdc import FdcMatcher
from nutrition.recipe import NO_FOOD, OK, FryingSpec, compute_recipe
from nutrition.yields import load_yields
from retrieval.food101 import CLASSES
from training.common import DATA, RESULTS, ROOT, save_json
from training.recipe_classes import match_class

KCAL_MIN, KCAL_MAX = 10.0, 900.0


def parse_list(s: str) -> list[str]:
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return ast.literal_eval(s)


def load_frying(matcher: FdcMatcher, path: Path = ROOT / "nutrition" / "frying.yaml"):
    """回傳 ({類別: FryingSpec}, {確定油炸但無參考成品的類別})。參考成品必須存在於 FDC 資料中。"""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    by_desc = {f.description: f for f in matcher.foods.values()}
    oil, _ = matcher.match("oil")
    if oil is None:
        raise RuntimeError("fdc_overrides.yaml 需要有 oil 的對應,作為吸油的油品")
    specs = {}
    for cls, desc in (cfg.get("deep_fry") or {}).items():
        if cls not in CLASSES or desc not in by_desc:
            raise ValueError(f"frying.yaml:{cls!r} 或參考成品 {desc!r} 不存在")
        specs[cls] = FryingSpec(by_desc[desc], oil)
    return specs, set(cfg.get("deep_fry_without_reference") or [])


def mad_filter(values: np.ndarray, k: float = 3.0) -> np.ndarray:
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    if mad == 0:
        return np.ones(len(values), dtype=bool)
    return np.abs(values - med) <= k * 1.4826 * mad   # 1.4826:常態分布下 MAD 換算成標準差


def main() -> None:
    ap = argparse.ArgumentParser()
    # 官方檔名 full_dataset.csv;HF 鏡像(SandhyaKilari/RecipeNLG_dataset)為 RecipeNLG_dataset.csv,格式相同
    default_csv = next((p for p in (DATA / "recipenlg" / "full_dataset.csv",
                                    DATA / "recipenlg" / "RecipeNLG_dataset.csv") if p.exists()),
                       DATA / "recipenlg" / "full_dataset.csv")
    ap.add_argument("--recipenlg", default=str(default_csv))
    ap.add_argument("--fdc", default=str(DATA / "fdc" / "sr_legacy"))
    ap.add_argument("--db", default=str(ROOT / "recipes.db"))
    ap.add_argument("--max-candidates", type=int, default=400, help="每類最多計算幾筆候選")
    ap.add_argument("--keep", type=int, default=50, help="每類最多保留幾筆")
    ap.add_argument("--max-failed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="只讀前 N 筆(試跑用)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    db_path = Path(args.db)
    if db_path.exists():
        if not args.overwrite:
            raise SystemExit(f"{db_path} 已存在,加 --overwrite 才會重建")
        db_path.unlink()

    print("載入 USDA FDC …")
    matcher = FdcMatcher.from_files(args.fdc, ROOT / "nutrition" / "fdc_overrides.yaml")
    rules = load_yields()
    frying_specs, frying_fail = load_frying(matcher)
    print(f"FDC 食物 {len(matcher.foods)} 筆,烹煮係數規則 {len(rules)} 條,油炸參考 {len(frying_specs)} 類")
    if not rules:
        print("[注意] cooking_yields.yaml 沒有規則,成品總重 = 生料總重")

    csv.field_size_limit(2**31 - 1)
    candidates: dict[str, list[dict]] = defaultdict(list)
    status_counts: Counter = Counter()
    unmatched: Counter = Counter()
    matched: Counter = Counter()
    n_rows = 0
    with open(args.recipenlg, encoding="utf-8", newline="") as f:
        for row in tqdm(csv.DictReader(f), desc="RecipeNLG"):
            n_rows += 1
            if args.limit and n_rows > args.limit:
                break
            cls = match_class(row["title"])
            if cls is None or len(candidates[cls]) >= args.max_candidates:
                continue
            try:
                lines, steps, ner = (parse_list(row[k]) for k in ("ingredients", "directions", "NER"))
            except (ValueError, SyntaxError):
                continue
            res = compute_recipe(lines, ner, matcher, rules, frying=frying_specs.get(cls),
                                 frying_mode="fail" if cls in frying_fail else None)
            for l in res.lines:
                status_counts[l.status] += 1
                if l.status == NO_FOOD:
                    unmatched[l.parsed.name] += 1
                elif l.food is not None:
                    matched[(l.parsed.name, l.food.description)] += 1
            candidates[cls].append({"row": row, "steps": steps, "res": res})

    rng = random.Random(args.seed)
    conn = connect(db_path)
    summary, kept_ids = {}, []
    for cls in CLASSES:
        cands = candidates.get(cls, [])
        ok = [c for c in cands if c["res"].n_failed <= args.max_failed and c["res"].per_100g]
        plausible = [c for c in ok if KCAL_MIN <= c["res"].per_100g.kcal <= KCAL_MAX]
        if plausible:
            mask = mad_filter(np.array([c["res"].per_100g.kcal for c in plausible]))
            plausible = [c for c, m in zip(plausible, mask) if m]
        rng.shuffle(plausible)
        kept = plausible[: args.keep]
        for c in kept:
            r = c["row"]
            kept_ids.append(insert_recipe(conn, title=r["title"], cls=cls, result=c["res"],
                                          steps=c["steps"], source_id=r.get("") or r.get("Unnamed: 0") or None,
                                          link=r.get("link")))
        kcals = [c["res"].per_100g.kcal for c in kept]
        summary[cls] = {"candidates": len(cands), "all_lines_ok": len(ok),
                        "after_filters": len(plausible), "kept": len(kept),
                        "kcal_100g_median": round(float(np.median(kcals)), 1) if kcals else None}
    conn.commit()

    total_lines = sum(status_counts.values())
    save_json({
        "rows_read": n_rows, "classes_with_recipes": sum(1 for s in summary.values() if s["kept"]),
        "recipes_kept": len(kept_ids),
        "line_status": dict(status_counts),
        "line_failure_rate": round(1 - (status_counts[OK] + status_counts["ignored"]) / total_lines, 4)
        if total_lines else None,
        "per_class": summary,
    }, "build_recipes_summary.json")

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "unmatched_names.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "count"])
        w.writerows(unmatched.most_common(500))
    # 高頻食材目前對應到哪個 FDC 條目,用來檢查自動比對是否選錯(錯的補到 fdc_overrides.yaml)
    with open(RESULTS / "top_ingredients.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "fdc_desc", "count", "override"])
        w.writerows([(n, d, c, "y" if n in matcher.overrides else "")
                     for (n, d), c in matched.most_common(300)])

    audit = conn.execute(
        "SELECT recipe_id, line, name, qty, unit, grams, fdc_desc FROM ingredients "
        "WHERE status = 'ok' ORDER BY RANDOM() LIMIT 50").fetchall()
    with open(RESULTS / "parse_audit.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recipe_id", "line", "name", "qty", "unit", "grams", "fdc_desc",
                    "manual_grams", "fdc_correct(y/n)", "note"])
        w.writerows([tuple(r) + ("", "", "") for r in audit])
    conn.close()
    print(f"完成:保留 {len(kept_ids)} 筆食譜,寫入 {db_path}")


if __name__ == "__main__":
    main()
