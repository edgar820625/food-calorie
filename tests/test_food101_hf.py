import io
import json

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402

from retrieval.food101 import CLASSES  # noqa: E402
from training.food101_hf import iter_images, label_remap, read_labels  # noqa: E402

# HF 沿用 classes.txt 的順序:cheesecake 在 cheese_plate 前
HF_NAMES = list(CLASSES)
i, j = HF_NAMES.index("cheese_plate"), HF_NAMES.index("cheesecake")
HF_NAMES[i], HF_NAMES[j] = HF_NAMES[j], HF_NAMES[i]


def test_label_remap_swaps_cheese_classes():
    m = label_remap(HF_NAMES)
    assert CLASSES[m[HF_NAMES.index("cheesecake")]] == "cheesecake"
    assert CLASSES[m[HF_NAMES.index("cheese_plate")]] == "cheese_plate"
    assert sorted(m.tolist()) == list(range(101))


def test_label_remap_rejects_wrong_names():
    with pytest.raises(ValueError):
        label_remap(HF_NAMES[:-1] + ["not_a_food"])


def _jpeg(color):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="JPEG")
    return buf.getvalue()


def _write_shard(path, hf_labels):
    images = [{"bytes": _jpeg((10 * k, 0, 0)), "path": f"{k}.jpg"} for k in range(len(hf_labels))]
    table = pa.table({"image": images, "label": pa.array(hf_labels, pa.int64())})
    meta = {"info": {"features": {"image": {"_type": "Image"},
                                  "label": {"_type": "ClassLabel", "names": HF_NAMES}}}}
    table = table.replace_schema_metadata({"huggingface": json.dumps(meta)})
    pq.write_table(table, path)


def test_read_labels_and_iter_images(tmp_path):
    cake, plate = HF_NAMES.index("cheesecake"), HF_NAMES.index("cheese_plate")
    p1, p2 = tmp_path / "validation-0.parquet", tmp_path / "validation-1.parquet"
    _write_shard(p1, [0, cake])
    _write_shard(p2, [plate, 100])
    labels = read_labels([p1, p2])
    expected = [0, CLASSES.index("cheesecake"), CLASSES.index("cheese_plate"), 100]
    assert labels.tolist() == expected

    got = list(iter_images([p1, p2], keep={1, 2}, batch_rows=1))
    assert [g for g, _, _ in got] == [1, 2]
    assert [l for _, _, l in got] == expected[1:3]
    assert got[0][1].size == (8, 8)
    assert np.array_equal(labels[[g for g, _, _ in got]], [l for _, _, l in got])
