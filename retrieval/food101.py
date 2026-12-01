"""Food-101 類別、中文名稱與 prompt 模板。純資料與字串函式,不依賴 torch。"""
from __future__ import annotations

# torchvision 以 Python sorted() 排序類別,label 索引即對應此順序("_" 排在字母前)
CLASSES: list[str] = [
    "apple_pie", "baby_back_ribs", "baklava", "beef_carpaccio", "beef_tartare",
    "beet_salad", "beignets", "bibimbap", "bread_pudding", "breakfast_burrito",
    "bruschetta", "caesar_salad", "cannoli", "caprese_salad", "carrot_cake",
    "ceviche", "cheese_plate", "cheesecake", "chicken_curry", "chicken_quesadilla",
    "chicken_wings", "chocolate_cake", "chocolate_mousse", "churros", "clam_chowder",
    "club_sandwich", "crab_cakes", "creme_brulee", "croque_madame", "cup_cakes",
    "deviled_eggs", "donuts", "dumplings", "edamame", "eggs_benedict",
    "escargots", "falafel", "filet_mignon", "fish_and_chips", "foie_gras",
    "french_fries", "french_onion_soup", "french_toast", "fried_calamari", "fried_rice",
    "frozen_yogurt", "garlic_bread", "gnocchi", "greek_salad", "grilled_cheese_sandwich",
    "grilled_salmon", "guacamole", "gyoza", "hamburger", "hot_and_sour_soup",
    "hot_dog", "huevos_rancheros", "hummus", "ice_cream", "lasagna",
    "lobster_bisque", "lobster_roll_sandwich", "macaroni_and_cheese", "macarons", "miso_soup",
    "mussels", "nachos", "omelette", "onion_rings", "oysters",
    "pad_thai", "paella", "pancakes", "panna_cotta", "peking_duck",
    "pho", "pizza", "pork_chop", "poutine", "prime_rib",
    "pulled_pork_sandwich", "ramen", "ravioli", "red_velvet_cake", "risotto",
    "samosa", "sashimi", "scallops", "seaweed_salad", "shrimp_and_grits",
    "spaghetti_bolognese", "spaghetti_carbonara", "spring_rolls", "steak", "strawberry_shortcake",
    "sushi", "tacos", "takoyaki", "tiramisu", "tuna_tartare",
    "waffles",
]
assert len(CLASSES) == 101

# 第一個是顯示名稱,其餘是查詢別名
ZH_NAMES: dict[str, list[str]] = {
    "apple_pie": ["蘋果派"],
    "baby_back_ribs": ["豬肋排", "烤豬肋排"],
    "baklava": ["果仁蜜餅", "巴克拉瓦"],
    "beef_carpaccio": ["生牛肉薄片"],
    "beef_tartare": ["韃靼牛肉", "生牛肉塔塔"],
    "beet_salad": ["甜菜沙拉", "甜菜根沙拉"],
    "beignets": ["貝涅餅", "法式炸甜甜圈"],
    "bibimbap": ["韓式拌飯", "石鍋拌飯"],
    "bread_pudding": ["麵包布丁"],
    "breakfast_burrito": ["早餐捲餅"],
    "bruschetta": ["義式烤麵包片", "普切塔"],
    "caesar_salad": ["凱薩沙拉"],
    "cannoli": ["西西里奶酪捲", "卡諾里"],
    "caprese_salad": ["卡布里沙拉", "番茄莫札瑞拉沙拉"],
    "carrot_cake": ["胡蘿蔔蛋糕", "紅蘿蔔蛋糕"],
    "ceviche": ["檸汁醃生魚", "秘魯醃生魚"],
    "cheesecake": ["起司蛋糕", "乳酪蛋糕"],
    "cheese_plate": ["起司拼盤", "乳酪拼盤"],
    "chicken_curry": ["咖哩雞"],
    "chicken_quesadilla": ["雞肉起司薄餅", "雞肉墨西哥餡餅"],
    "chicken_wings": ["雞翅", "炸雞翅", "烤雞翅"],
    "chocolate_cake": ["巧克力蛋糕"],
    "chocolate_mousse": ["巧克力慕斯"],
    "churros": ["吉拿棒"],
    "clam_chowder": ["蛤蜊巧達濃湯", "蛤蜊濃湯"],
    "club_sandwich": ["總匯三明治"],
    "crab_cakes": ["蟹肉餅"],
    "creme_brulee": ["烤布蕾"],
    "croque_madame": ["法式火腿起司蛋三明治", "庫克太太三明治"],
    "cup_cakes": ["杯子蛋糕"],
    "deviled_eggs": ["魔鬼蛋"],
    "donuts": ["甜甜圈"],
    "dumplings": ["水餃", "餃子"],
    "edamame": ["毛豆"],
    "eggs_benedict": ["班尼迪克蛋"],
    "escargots": ["法式焗蝸牛", "蝸牛"],
    "falafel": ["炸鷹嘴豆餅", "法拉費"],
    "filet_mignon": ["菲力牛排"],
    "fish_and_chips": ["炸魚薯條"],
    "foie_gras": ["鵝肝"],
    "french_fries": ["薯條"],
    "french_onion_soup": ["法式洋蔥湯", "洋蔥湯"],
    "french_toast": ["法式吐司", "法國吐司"],
    "fried_calamari": ["炸花枝圈", "炸魷魚圈"],
    "fried_rice": ["炒飯"],
    "frozen_yogurt": ["優格冰淇淋", "霜凍優格"],
    "garlic_bread": ["蒜香麵包", "蒜味麵包"],
    "gnocchi": ["義式麵疙瘩", "麵疙瘩"],
    "greek_salad": ["希臘沙拉"],
    "grilled_cheese_sandwich": ["烤起司三明治"],
    "grilled_salmon": ["烤鮭魚"],
    "guacamole": ["酪梨醬"],
    "gyoza": ["煎餃", "日式煎餃"],
    "hamburger": ["漢堡"],
    "hot_and_sour_soup": ["酸辣湯"],
    "hot_dog": ["熱狗", "熱狗堡"],
    "huevos_rancheros": ["墨西哥農夫蛋"],
    "hummus": ["鷹嘴豆泥"],
    "ice_cream": ["冰淇淋"],
    "lasagna": ["千層麵"],
    "lobster_bisque": ["龍蝦濃湯"],
    "lobster_roll_sandwich": ["龍蝦堡", "龍蝦捲"],
    "macaroni_and_cheese": ["起司通心粉", "焗烤通心粉"],
    "macarons": ["馬卡龍"],
    "miso_soup": ["味噌湯"],
    "mussels": ["淡菜", "貽貝"],
    "nachos": ["墨西哥玉米片", "玉米脆片"],
    "omelette": ["歐姆蛋", "蛋捲"],
    "onion_rings": ["洋蔥圈"],
    "oysters": ["生蠔", "牡蠣"],
    "pad_thai": ["泰式炒河粉"],
    "paella": ["西班牙海鮮燉飯", "西班牙燉飯"],
    "pancakes": ["美式鬆餅", "煎餅"],
    "panna_cotta": ["義式奶酪"],
    "peking_duck": ["北京烤鴨", "烤鴨"],
    "pho": ["越南河粉"],
    "pizza": ["披薩", "比薩"],
    "pork_chop": ["豬排", "煎豬排"],
    "poutine": ["肉汁起司薯條"],
    "prime_rib": ["烤牛肋排", "肋眼烤牛肉"],
    "pulled_pork_sandwich": ["手撕豬肉三明治", "手撕豬肉堡"],
    "ramen": ["拉麵"],
    "ravioli": ["義大利餃"],
    "red_velvet_cake": ["紅絲絨蛋糕"],
    "risotto": ["義式燉飯"],
    "samosa": ["印度咖哩角", "咖哩角"],
    "sashimi": ["生魚片"],
    "scallops": ["干貝", "扇貝"],
    "seaweed_salad": ["海藻沙拉", "海帶沙拉"],
    "shrimp_and_grits": ["鮮蝦玉米粥"],
    "spaghetti_bolognese": ["波隆那肉醬麵", "肉醬義大利麵"],
    "spaghetti_carbonara": ["培根蛋黃麵", "卡波納拉義大利麵"],
    "spring_rolls": ["春捲"],
    "steak": ["牛排"],
    "strawberry_shortcake": ["草莓奶油蛋糕", "草莓蛋糕"],
    "sushi": ["壽司"],
    "tacos": ["墨西哥夾餅", "塔可"],
    "takoyaki": ["章魚燒"],
    "tiramisu": ["提拉米蘇"],
    "tuna_tartare": ["韃靼鮪魚", "鮪魚塔塔"],
    "waffles": ["格子鬆餅", "鬆餅", "比利時鬆餅"],
}
assert set(ZH_NAMES) == set(CLASSES)

EN_TEMPLATES: list[str] = [
    "a photo of {}, a type of food.",
    "a photo of {}.",
    "a close-up photo of {}.",
    "a plate of {}.",
    "{}",
]

ZH_TEMPLATES: list[str] = [
    "一張{}的照片,一種食物。",
    "一張{}的照片。",
    "一盤{}。",
    "{}",
]


def en_name(cls: str) -> str:
    return cls.replace("_", " ")


def zh_name(cls: str) -> str:
    return ZH_NAMES[cls][0]


def class_prompts(cls: str, lang: str = "en") -> list[str]:
    if lang == "en":
        return [t.format(en_name(cls)) for t in EN_TEMPLATES]
    if lang == "zh":
        return [t.format(zh_name(cls)) for t in ZH_TEMPLATES]
    raise ValueError(f"unknown lang: {lang}")


def _alias_table() -> list[tuple[str, str]]:
    pairs = [(alias, en_name(c)) for c, names in ZH_NAMES.items() for alias in names]
    # 長的別名先比對,避免「鬆餅」先吃掉「格子鬆餅」
    return sorted(pairs, key=lambda p: len(p[0]), reverse=True)


_ALIASES = _alias_table()


def translate_zh(query: str) -> str:
    """「先翻譯再編碼」基線:把查詢中出現的中文菜名換成英文類別名稱。

    只處理字典內的菜名;其餘文字原樣保留。比對到的區段會被替換,不會重複比對。
    """
    out = query
    for alias, en in _ALIASES:
        if alias in out:
            out = out.replace(alias, f" {en} ")
    return " ".join(out.split())
