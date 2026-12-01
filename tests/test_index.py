import numpy as np
import pytest

pytest.importorskip("faiss")

from retrieval.fusion import l2_normalize  # noqa: E402
from retrieval.index import DishIndex  # noqa: E402


def _toy_index(w_img=0.5):
    text = np.eye(3, 4, dtype=np.float32)                       # a=e0, b=e1, c=e2
    img = np.roll(np.eye(3, 4, dtype=np.float32), 1, axis=1)    # a=e1, b=e2, c=e3
    return DishIndex(["a", "b", "c"], text, img, w_img=w_img)


def test_index_score_is_linear_mix():
    idx = _toy_index(w_img=0.25)
    q = l2_normalize(np.array([1.0, 1.0, 0.0, 0.0]))
    hits = idx.search(q, k=3)
    score_a = next(h.score for h in hits if h.label == "a")
    assert score_a == pytest.approx(0.75 * q[0] + 0.25 * q[1], abs=1e-6)
    assert sum(h.prob for h in hits) == pytest.approx(1.0, abs=1e-5)


def test_index_w_img_extremes():
    q = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    assert _toy_index(0.0).search(q, 1)[0].label == "b"   # 只看文字
    assert _toy_index(1.0).search(q, 1)[0].label == "a"   # 只看圖片


def test_index_save_load_roundtrip(tmp_path):
    idx = _toy_index(0.3)
    idx.save(tmp_path / "i.npz")
    loaded = DishIndex.load(tmp_path / "i.npz")
    assert loaded.labels == idx.labels and loaded.w_img == pytest.approx(0.3)
    text_only = DishIndex(["x"], np.ones((1, 4)))
    text_only.save(tmp_path / "t.npz")
    assert DishIndex.load(tmp_path / "t.npz").img_vecs is None
