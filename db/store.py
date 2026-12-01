"""SQLite 資料表與存取。"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Sequence

from nutrition.recipe import ABSORBED_OIL_NAME, RecipeResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS recipes (
    id            INTEGER PRIMARY KEY,
    source        TEXT NOT NULL,          -- 'recipenlg'
    source_id     TEXT,
    title         TEXT NOT NULL,
    class         TEXT,                   -- Food-101 類別
    link          TEXT,
    servings      REAL,                   -- RecipeNLG 沒有 → NULL,介面不顯示「1 人份」
    cooked_g      REAL NOT NULL,          -- 成品總重(估計)
    kcal          REAL, protein_g REAL, fat_g REAL, carb_g REAL,               -- 整份
    kcal_100g     REAL, protein_100g REAL, fat_100g REAL, carb_100g REAL,      -- 每 100 g
    n_lines       INTEGER, n_ok INTEGER, n_ignored INTEGER, n_failed INTEGER,
    yields_applied INTEGER                -- 套用烹煮係數的食材數
);
CREATE INDEX IF NOT EXISTS idx_recipes_class ON recipes(class);

CREATE TABLE IF NOT EXISTS ingredients (
    recipe_id   INTEGER NOT NULL REFERENCES recipes(id) ON DELETE CASCADE,
    pos         INTEGER NOT NULL,
    line        TEXT NOT NULL,
    name        TEXT,
    qty         REAL,
    unit        TEXT,
    grams       REAL,                     -- 生重
    yield_factor REAL,
    yield_source TEXT,
    fdc_id      INTEGER,
    fdc_desc    TEXT,
    kcal        REAL, protein_g REAL, fat_g REAL, carb_g REAL,
    status      TEXT NOT NULL,
    PRIMARY KEY (recipe_id, pos)
);

CREATE TABLE IF NOT EXISTS steps (
    recipe_id INTEGER NOT NULL REFERENCES recipes(id) ON DELETE CASCADE,
    pos       INTEGER NOT NULL,
    text      TEXT NOT NULL,
    PRIMARY KEY (recipe_id, pos)
);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def insert_recipe(conn: sqlite3.Connection, *, title: str, cls: str | None, result: RecipeResult,
                  steps: Sequence[str], source: str = "recipenlg", source_id: str | None = None,
                  link: str | None = None, servings: float | None = None) -> int:
    t, p = result.totals, result.per_100g
    cur = conn.execute(
        """INSERT INTO recipes (source, source_id, title, class, link, servings, cooked_g,
               kcal, protein_g, fat_g, carb_g, kcal_100g, protein_100g, fat_100g, carb_100g,
               n_lines, n_ok, n_ignored, n_failed, yields_applied)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (source, source_id, title, cls, link, servings, result.cooked_g,
         t.kcal, t.protein_g, t.fat_g, t.carb_g,
         p.kcal if p else None, p.protein_g if p else None, p.fat_g if p else None, p.carb_g if p else None,
         len(result.lines), result.n_ok, result.n_ignored, result.n_failed,
         sum(1 for l in result.lines if l.yield_source and l.parsed.name != ABSORBED_OIL_NAME)),
    )
    rid = cur.lastrowid
    rows = []
    for l in result.lines:
        ing = l.ingredient
        n = ing.totals if ing else None
        rows.append((rid, l.pos, l.parsed.raw, l.parsed.name, l.parsed.qty, l.parsed.unit, l.grams,
                     l.yield_factor, l.yield_source,
                     l.food.fdc_id if l.food else None, l.food.description if l.food else None,
                     n.kcal if n else None, n.protein_g if n else None,
                     n.fat_g if n else None, n.carb_g if n else None, l.status))
    conn.executemany("INSERT INTO ingredients VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.executemany("INSERT INTO steps VALUES (?,?,?)", [(rid, i, s) for i, s in enumerate(steps)])
    return rid


def get_recipe(conn: sqlite3.Connection, recipe_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM recipes WHERE id = ?", (recipe_id,)).fetchone()
    if row is None:
        return None
    rec = dict(row)
    rec["ingredients"] = [dict(r) for r in conn.execute(
        "SELECT * FROM ingredients WHERE recipe_id = ? ORDER BY pos", (recipe_id,))]
    rec["steps"] = [r["text"] for r in conn.execute(
        "SELECT text FROM steps WHERE recipe_id = ? ORDER BY pos", (recipe_id,))]
    return rec


def recipes_by_class(conn: sqlite3.Connection, cls: str) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT id, title, kcal_100g, protein_100g, fat_100g, carb_100g, cooked_g, servings "
        "FROM recipes WHERE class = ? ORDER BY id", (cls,))]
