"""多語文字編碼器評估,以及「不在資料庫」門檻的設定。

1. 管線檢查:英文 prompt 下,多語模型(q8 ONNX)與 OpenAI 文字編碼器(fp32)的 cosine
2. Food-101 零樣本(test 全部 25,250 張):OpenAI 英文 / 多語英文 / 多語中文 prompt
3. 中文查詢 → 類別(純文字查詢,對網站的類別索引,w_img 同網站):
     current           字典翻譯 + OpenAI(網站目前做法;未翻到的中文直接送進 OpenAI)
     mclip_raw         多語模型直接吃原始中文
     mclip_translated  先字典翻譯(混合中英)再送多語模型
   查詢含乾淨菜名與加了贅字的句子(「我吃了一盤…」「好吃的…」「…,有點辣」)
4. 「不在資料庫」門檻(以 top-1 類別分數判斷):
     文字:in-scope = 各類中文菜名;out-of-scope = 不在 Food-101 的中式 / 台式菜名清單
     圖片:in-scope = Food-101 test(每類 10 張);out-of-scope 代理 = Nutrition5k test 自助餐盤
     圖片用瀏覽器同款 q8 ONNX 編碼。門檻取 in-scope 的第 5 百分位(95% 的 in-scope 不會被誤判)。

範例:
    python -m training.eval_multilingual
"""
from __future__ import annotations

import argparse

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm

from retrieval.clip_model import encode_texts, load_clip
from retrieval.food101 import CLASSES, EN_TEMPLATES, ZH_NAMES, ZH_TEMPLATES, class_prompts, en_name, translate_zh
from retrieval.fusion import l2_normalize
from retrieval.index import DishIndex
from retrieval.multilingual import MultilingualTextEncoder
from training.common import DATA, FEATURES, INDEX_DIR, feature_path, load_features, save_json, topk_accuracy
from training.eval_zeroshot import get_text_embeddings
from training.food101_hf import iter_images, shard_paths

NOISY = ["{}", "我吃了一盤{}", "好吃的{}", "{},有點辣"]

# 不在 Food-101 的中式 / 台式菜(刻意排除與 101 類重疊者,如水餃、春捲、炒飯、拉麵、北京烤鴨、酸辣湯)
OUT_OF_SCOPE = [
    "酸菜魚", "麻婆豆腐", "宮保雞丁", "滷肉飯", "牛肉麵", "蚵仔煎", "臭豆腐", "小籠包", "三杯雞", "鹹酥雞",
    "雞排", "蔥油餅", "蘿蔔糕", "肉圓", "刈包", "大腸麵線", "擔仔麵", "滷味", "炒米粉", "糖醋排骨",
    "紅燒肉", "回鍋肉", "魚香肉絲", "東坡肉", "番茄炒蛋", "地瓜球", "豆花", "燒餅油條", "飯糰", "蛋餅",
    "火鍋", "麻辣燙", "薑母鴨", "羊肉爐", "鳳梨酥", "豬血糕", "蚵仔麵線", "米糕", "筒仔米糕", "客家小炒",
]
# 同一份清單的常見英文名稱(用來測英文查詢的門檻)
OUT_OF_SCOPE_EN = [
    "boiled fish with pickled cabbage", "mapo tofu", "kung pao chicken", "braised pork rice", "beef noodle soup",
    "oyster omelette", "stinky tofu", "xiaolongbao soup dumplings", "three cup chicken", "taiwanese popcorn chicken",
    "fried chicken cutlet", "scallion pancake", "turnip cake", "bawan meatball", "gua bao pork belly bun",
    "intestine vermicelli", "danzai noodles", "lu wei braised snacks", "fried rice noodles", "sweet and sour pork ribs",
    "red braised pork belly", "twice cooked pork", "yu xiang shredded pork", "dongpo pork", "tomato and egg stir fry",
    "sweet potato balls", "douhua tofu pudding", "shaobing with youtiao", "rice ball onigiri", "egg crepe roll",
    "hot pot", "mala tang", "ginger duck soup", "mutton hot pot", "pineapple cake", "pig blood cake",
    "oyster vermicelli", "sticky rice cake", "tube rice pudding", "hakka stir fry",
]


def class_scores(idx: DishIndex, q: np.ndarray) -> np.ndarray:
    s, ids = idx.search_batch(q, len(CLASSES))
    full = np.empty((len(q), len(CLASSES)), np.float32)
    np.put_along_axis(full, ids, s, axis=1)
    return full


def threshold_report(in_scores: np.ndarray, out_scores: np.ndarray, pct: float = 5.0) -> dict:
    thr = float(np.percentile(in_scores, pct))
    return {"threshold": round(thr, 4), "in_scope_kept": round(float((in_scores >= thr).mean()), 3),
            "out_of_scope_flagged": round(float((out_scores < thr).mean()), 3),
            "in_median": round(float(np.median(in_scores)), 4), "out_median": round(float(np.median(out_scores)), 4)}


def q8_image_feats(enc, images: list[Image.Image]) -> np.ndarray:
    sess = ort.InferenceSession(hf_hub_download("Xenova/clip-vit-base-patch32", "onnx/vision_model_quantized.onnx"),
                                providers=["CPUExecutionProvider"])
    out = []
    for i in tqdm(range(0, len(images), 32), desc="q8 vision"):
        x = np.stack([enc.preprocess(im).numpy() for im in images[i:i + 32]])
        out.append(sess.run(["image_embeds"], {"pixel_values": x})[0])
    return l2_normalize(np.concatenate(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w-img", type=float, default=0.25)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    enc = load_clip("vitb32")
    ml = MultilingualTextEncoder("q8")
    idx = DishIndex.load(INDEX_DIR / "food101_vitb32_en.npz", w_img=args.w_img)
    res = {}

    # 1. 管線檢查
    en_prompts = [class_prompts(c, "en") for c in CLASSES]
    T_openai = get_text_embeddings(enc, "en")
    T_ml_en = ml.class_embeddings(en_prompts)
    cos = (T_openai * T_ml_en).sum(1)
    res["sanity_en_cosine"] = {"mean": round(float(cos.mean()), 3), "min": round(float(cos.min()), 3)}
    print("[1] 英文 prompt:多語 vs OpenAI cosine", res["sanity_en_cosine"])

    # 2. Food-101 零樣本
    feats, labels = load_features(feature_path("vitb32", "test"))
    T_ml_zh = ml.class_embeddings([class_prompts(c, "zh") for c in CLASSES])
    res["food101_zeroshot"] = {name: topk_accuracy(feats @ T.T, labels)
                               for name, T in [("openai_en", T_openai), ("mclip_en", T_ml_en), ("mclip_zh", T_ml_zh)]}
    print("[2] Food-101 零樣本", res["food101_zeroshot"])

    # 3. 中文查詢 → 類別
    queries, truth, noisy = [], [], []
    for ci, c in enumerate(CLASSES):
        for alias in ZH_NAMES[c]:
            for t in NOISY:
                queries.append(t.format(alias))
                truth.append(ci)
                noisy.append(t != "{}")
    truth, noisy = np.array(truth), np.array(noisy)

    def openai_q(qs):
        return encode_texts(enc, [f"a photo of {translate_zh(x)}, a type of food." for x in qs])

    methods = {
        "current": openai_q(queries),
        "mclip_raw": ml.encode(queries),
        "mclip_translated": ml.encode([translate_zh(x) for x in queries]),
    }
    res["zh_query_top1"] = {}
    in_text_scores = {}
    for name, q in methods.items():
        s = class_scores(idx, q)
        hit = s.argmax(1) == truth
        res["zh_query_top1"][name] = {"clean": round(float(hit[~noisy].mean()), 3),
                                      "noisy": round(float(hit[noisy].mean()), 3), "n": int(len(hit))}
        in_text_scores[name] = s.max(1)[~noisy]
    print("[3] 中文查詢 top-1", res["zh_query_top1"])

    # 4a. 文字的「不在資料庫」門檻
    res["ood_text"] = {}
    for name in ("mclip_raw", "mclip_translated"):
        q_out = ml.encode([translate_zh(x) if name == "mclip_translated" else x for x in OUT_OF_SCOPE])
        out_scores = class_scores(idx, q_out).max(1)
        res["ood_text"][name] = threshold_report(in_text_scores[name], out_scores)
        best = class_scores(idx, q_out).argmax(1)
        res["ood_text"][name]["out_examples"] = {OUT_OF_SCOPE[i]: ZH_NAMES[CLASSES[best[i]]][0] for i in range(8)}
    # 字典規則:翻譯後仍有中文 = 不在字典 = 不在資料庫
    has_cjk = lambda s: any("㐀" <= ch <= "鿿" for ch in s)
    res["ood_text"]["dictionary_rule"] = {
        "in_scope_kept": round(float(np.mean([not has_cjk(translate_zh(a)) for c in CLASSES for a in ZH_NAMES[c]])), 3),
        "out_of_scope_flagged": round(float(np.mean([has_cjk(translate_zh(x)) for x in OUT_OF_SCOPE])), 3)}
    # 英文查詢(網站的 OpenAI 文字路徑)
    q_in = encode_texts(enc, [f"a photo of {en_name(c)}, a type of food." for c in CLASSES])
    q_out = encode_texts(enc, [f"a photo of {x}, a type of food." for x in OUT_OF_SCOPE_EN])
    res["ood_text"]["openai_en"] = threshold_report(class_scores(idx, q_in).max(1), class_scores(idx, q_out).max(1))
    print("[4a] 文字門檻", res["ood_text"])

    # 4b. 圖片的「不在資料庫」門檻(瀏覽器同款 q8 視覺模型)
    data = np.load(feature_path("vitb32", "test", 10))
    keep = set(data["indices"].tolist())
    imgs_in = [im for _, im, _ in iter_images(shard_paths(DATA / "food101_hf", "test"), keep=keep)]
    n5k = (DATA / "nutrition5k" / "dish_ids/splits/depth_test_ids.txt").read_text().split()
    imgs_out = [Image.open(DATA / "nutrition5k" / "overhead" / d / "rgb.png").convert("RGB")
                for d in n5k if (DATA / "nutrition5k" / "overhead" / d / "rgb.png").exists()]
    s_in = class_scores(idx, q8_image_feats(enc, imgs_in)).max(1)
    s_out = class_scores(idx, q8_image_feats(enc, imgs_out)).max(1)
    res["ood_image"] = threshold_report(s_in, s_out)
    print("[4b] 圖片門檻", res["ood_image"])

    save_json(res, "multilingual_eval.json")


if __name__ == "__main__":
    main()
