from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import fake_image_encoder, fake_text_encoder

from shagent.data.splits import make_splits
from shagent.features.cache import ContentCache
from shagent.features.dataset import build_feature_set
from shagent.features.embed import embed_items
from shagent.features.tabular import TabularEncoder


def test_content_cache_persists_and_reports_missing(tmp_path):
    cache = ContentCache(tmp_path)
    cache.add(["a", "b"], np.eye(2))
    assert cache.missing(["a", "c", "c", "b", "d"]) == ["c", "d"]
    reloaded = ContentCache(tmp_path)
    assert len(reloaded) == 2
    np.testing.assert_array_equal(reloaded.lookup(["b", "a"]), np.eye(2)[::-1])
    with pytest.raises(KeyError):
        reloaded.lookup(["zzz"])


def test_embed_items_only_reembeds_changed_content(prepared, tmp_path):
    items, processed = prepared
    calls = {"image": 0, "text": 0}

    def count(kind, fn):
        def wrapped(batch):
            calls[kind] += len(batch)
            return fn(batch)

        return wrapped

    kw = dict(cache_root=tmp_path / "cache", model_tag="fake", batch_size=16, shard_size=32)
    enc_img, enc_txt = count("image", fake_image_encoder), count("text", fake_text_encoder)
    emb = embed_items(items, processed, enc_img, enc_txt, **kw)
    assert emb["image"].shape == (90, 8) and emb["text"].shape == (90, 4)
    first = dict(calls)

    # Change one image and one text: exactly one new embedding each.
    edited = items.copy()
    edited.loc[0, "text"] = "completely new description"
    (processed / edited.loc[1, "image_path"]).write_bytes(
        (processed / edited.loc[2, "image_path"]).read_bytes()  # duplicate content -> cache hit
    )
    (processed / edited.loc[3, "image_path"]).write_bytes(
        (processed / edited.loc[3, "image_path"]).read_bytes() + b"\x00"
    )
    embed_items(edited, processed, enc_img, enc_txt, **kw)
    assert calls["text"] - first["text"] == 1
    assert calls["image"] - first["image"] == 1


def test_tabular_encoder_uses_train_statistics_only():
    train = pd.DataFrame({"g": ["a", "b", None], "y": [1.0, 2.0, 3.0]})
    val = pd.DataFrame({"g": ["new_category"], "y": [100.0]})
    enc = TabularEncoder(["g"], ["y"]).fit(train)
    out = enc.transform(val)
    assert out.shape == (1, 4)  # a, b, __missing__, y
    np.testing.assert_array_equal(out[0, :3], 0)  # unseen category -> all zeros
    expected = (100 - 2.0) / np.std([1.0, 2.0, 3.0])
    assert out[0, 3] == pytest.approx(expected, rel=1e-5)


def test_build_feature_set_aligns_blocks_labels_and_splits(prepared, contract, tmp_path):
    items, processed = prepared
    emb = embed_items(
        items,
        processed,
        fake_image_encoder,
        fake_text_encoder,
        cache_root=tmp_path / "c",
        model_tag="fake",
    )
    splits = make_splits(items, "id", "articleType")
    classes = ["Shirts", "Shoes", "Watches"]
    fs = build_feature_set(items, splits, emb, contract, classes)
    assert sum(len(s.y) for s in fs.splits.values()) == 90
    for split in fs.splits.values():
        assert {m: len(b) for m, b in split.blocks.items()} == dict.fromkeys(fs.dims, len(split.y))
    # row alignment: the label of a test id matches the items table
    te = fs.splits["test"]
    label_of = items.set_index("id")["articleType"]
    assert [classes[i] for i in te.y] == label_of.loc[te.ids].tolist()
    assert not any("masterCategory" in n for n in fs.tabular_feature_names)
