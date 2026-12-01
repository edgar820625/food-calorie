import numpy as np
import pytest

from retrieval.food101 import CLASSES, ZH_NAMES, class_prompts, translate_zh
from retrieval.fusion import fuse_query, l2_normalize, softmax


def test_fuse_query_normalizes_each_side_first():
    img = np.array([10.0, 0.0])   # 長度不同不應影響權重
    txt = np.array([0.0, 1.0])
    q = fuse_query(img, txt, alpha=0.5)
    assert np.allclose(q, [np.sqrt(0.5), np.sqrt(0.5)], atol=1e-6)


def test_fuse_query_single_modality():
    assert np.allclose(fuse_query(img_vec=np.array([3.0, 4.0])), [0.6, 0.8])
    assert np.allclose(fuse_query(text_vec=np.array([0.0, 2.0])), [0.0, 1.0])
    with pytest.raises(ValueError):
        fuse_query()
    with pytest.raises(ValueError):
        fuse_query(np.ones(2), np.ones(2), alpha=1.5)


def test_softmax_sums_to_one():
    p = softmax(np.array([0.3, 0.2, 0.1]))
    assert p.sum() == pytest.approx(1.0) and p[0] > p[1] > p[2]


def test_classes_and_prompts():
    assert len(CLASSES) == 101 and CLASSES == sorted(CLASSES)
    assert class_prompts("fried_rice", "en")[0] == "a photo of fried rice, a type of food."
    assert "炒飯" in class_prompts("fried_rice", "zh")[0]


def test_zh_aliases_unique_display_names():
    display = [names[0] for names in ZH_NAMES.values()]
    assert len(display) == len(set(display))


def test_translate_zh_prefers_longer_alias():
    assert translate_zh("格子鬆餅") == "waffles"
    assert translate_zh("美式鬆餅") == "pancakes"
    assert translate_zh("一盤炒飯") == "一盤 fried rice"
    assert translate_zh("unknown dish") == "unknown dish"

