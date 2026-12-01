import pytest

from nutrition.fdc import FdcFood, FdcMatcher, Portion
from nutrition.per100g import Nutrients

# 測試用的假資料:數值只為了驗證計算邏輯,不可當作真實營養資料引用


@pytest.fixture
def foods():
    return {
        1: FdcFood(1, "Wheat flour, white, all-purpose, enriched, bleached",
                   Nutrients(400, 10, 1, 80), [Portion(1, "cup", 125)]),
        2: FdcFood(2, "Butter, salted", Nutrients(700, 1, 80, 0),
                   [Portion(1, "tbsp", 14), Portion(1, "stick", 113)]),
        3: FdcFood(3, "Peanut butter, smooth style, with salt", Nutrients(600, 25, 50, 20),
                   [Portion(2, "tbsp", 32)]),
        4: FdcFood(4, "Egg, whole, raw, fresh", Nutrients(150, 12, 10, 1),
                   [Portion(1, "large", 50), Portion(1, "medium", 44)]),
        5: FdcFood(5, "Pasta, dry, enriched", Nutrients(370, 13, 1.5, 75), []),
        6: FdcFood(6, "Oil, canola", Nutrients(884, 0, 100, 0), [Portion(1, "tbsp", 14)]),
        7: FdcFood(7, "Fried thing, reference", Nutrients(300, 5, 15, 30), []),
    }


@pytest.fixture
def matcher(foods):
    return FdcMatcher(foods)
