"""Hostile and messy uploads, contract proposals and dataset building."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from world import fake_image_encoder, fake_text_encoder

from shagent.diagnostics.base import Context
from shagent.diagnostics.checks import missing_modality
from shagent.features.embed import embed_items
from shagent.uploads.build import build
from shagent.uploads.ingest import Limits, UploadError, extract_images, read_table
from shagent.uploads.job import Options, Progress, _csv_safe, inspect, run_job
from shagent.uploads.propose import propose


def embed(ds, cache):
    return embed_items(ds.items, ds.base_dir, fake_image_encoder, fake_text_encoder, cache, "fake")


def table(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    return pd.DataFrame(
        {
            "customer_id": [f"c{i}" for i in range(n)],
            "amount": y * 2.0 + rng.normal(0, 0.6, n),
            "age": rng.integers(18, 80, n).astype(float),
            "plan": np.where(rng.random(n) < 0.8, np.array(["a", "b", "c"])[y], "a"),
            "always": 1,
            "label": np.array(["low", "mid", "high"])[y],
        }
    )


def png(colour=(200, 0, 0)):
    b = io.BytesIO()
    Image.new("RGB", (16, 16), colour).save(b, "PNG")
    return b.getvalue()


def zip_of(path, files):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files:
            z.writestr(name, data)
    return path


def make_job(tmp_path, df, code=None):
    (tmp_path / "in").mkdir()
    df.to_csv(tmp_path / "in" / "table.csv", index=False)
    if code:
        (tmp_path / "in" / "user_pipeline.py").write_text(code)
    return tmp_path


# tables --------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name, data, match",
    [
        ("t.csv", b"", "empty"),
        ("t.exe", b"MZ", "only .csv"),
        ("t.csv", b"\x00\x01\x02\x00", "binary"),
        ("t.parquet", b"not parquet", "not a readable Parquet"),
        ("t.csv", b"a,b\n", "no rows"),
        ("t.csv", b'a,b\n1,2\n"1,2\n3', "not a valid CSV"),
    ],
)
def test_bad_tables(tmp_path, name, data, match):
    (tmp_path / name).write_bytes(data)
    with pytest.raises(UploadError, match=match):
        read_table(tmp_path / name, name)


@pytest.mark.parametrize("enc", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_encodings_and_separators(tmp_path, enc):
    (tmp_path / "t.csv").write_bytes("name;v\ncafé;1\nx;2\n".encode(enc))
    df = read_table(tmp_path / "t.csv", "t.csv")
    assert list(df.columns) == ["name", "v"] and df["name"][0] == "café"


def test_table_limits(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text(",".join(f"c{i}" for i in range(11)) + "\n" + ",".join("1" * 11))
    with pytest.raises(UploadError, match="11 columns"):
        read_table(p, "t.csv", Limits(columns=10))
    with pytest.raises(UploadError, match="MB"):
        read_table(p, "t.csv", Limits(table_bytes=10))


# images --------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name", ["../evil.png", "/abs.png", "a/../../b.png", "C:/x.png", "..\\evil.png"]
)
def test_zip_paths_cannot_escape(tmp_path, name):
    z = zip_of(tmp_path / "i.zip", [("ok.png", png()), (name, png())])
    with pytest.raises(UploadError, match="unsafe path"):
        extract_images(z, tmp_path / "out" / "images")
    assert not (tmp_path / "evil.png").exists() and not (tmp_path / "out" / "evil.png").exists()


def test_zip_links_and_bombs(tmp_path):
    link = zipfile.ZipInfo("l.png")
    link.external_attr = 0o120777 << 16
    with zipfile.ZipFile(tmp_path / "l.zip", "w") as z:
        z.writestr(link, "/etc/passwd")
    with pytest.raises(UploadError, match="link"):
        extract_images(tmp_path / "l.zip", tmp_path / "o1")
    bomb = zip_of(tmp_path / "b.zip", [("b.png", b"\0" * 5_000_000)])
    with pytest.raises(UploadError, match="bomb"):
        extract_images(bomb, tmp_path / "o2")
    many = zip_of(tmp_path / "m.zip", [(f"{i}.png", png()) for i in range(5)])
    with pytest.raises(UploadError, match="limit is 4"):
        extract_images(many, tmp_path / "o3", Limits(images=4))
    (tmp_path / "n.zip").write_bytes(b"nope")
    with pytest.raises(UploadError, match="not a valid ZIP"):
        extract_images(tmp_path / "n.zip", tmp_path / "o4")


def test_zip_undecodable_and_other_files(tmp_path):
    z = zip_of(tmp_path / "i.zip", [("a/x.png", png()), ("bad.jpg", b"zzz"), ("run.py", b"1")])
    names, notes = extract_images(z, tmp_path / "images")
    assert names == {"a/x.png": "000000.png"} and len(notes) == 2
    assert [p.name for p in (tmp_path / "images").iterdir()] == ["000000.png"]


# proposal and build --------------------------------------------------------------------
def test_proposal():
    df = table()
    df["label_code"] = df["label"].map({"low": 1, "mid": 2, "high": 3})
    df["when"] = pd.date_range("2024-01-01", periods=len(df)).astype(str)
    df["amount_txt"] = df["amount"].astype(str)
    p = propose(df)
    assert p.target == "label" and p.task == "multiclass" and p.id_column == "customer_id"
    assert p.numeric == ["amount", "age", "amount_txt"] and p.categorical == ["plan"]
    assert "leak" in p.excluded["label_code"] and "constant" in p.excluded["always"]
    assert "time" in p.excluded["when"]


def test_row_numbers_are_not_features():
    df = table()
    df.insert(0, "No.", range(1, len(df) + 1))
    df["year"] = [2000 + i % 20 for i in range(len(df))]
    p = propose(df, "label")
    assert "row number" in p.excluded["No."] and "year" in p.numeric


def test_build_splits_are_disjoint_and_locked(tmp_path):
    df = table()
    df.loc[:4, "label"] = None
    df.loc[5:9, "label"] = "rare"
    b = build(df, propose(df, "label"), tmp_path)
    split = b.ds.splits.set_index("row_id")["split"]
    assert set(split) == {"train", "val", "test"} and split.index.is_unique
    assert "rare" not in b.classes and len(b.ds.items) == len(df) - 10
    assert build(df, propose(df, "label"), tmp_path).test_hash == b.test_hash
    assert any("without a label" in n for n in b.notes) and any("fewer than" in n for n in b.notes)


def test_modalities_the_upload_never_had_are_not_reported_missing(tmp_path):
    b = build(table(), propose(table()), tmp_path)
    ctx = Context(ds=b.ds, contract=b.contract, classes=b.classes)
    f = missing_modality(ctx)
    assert not f.fired and "image" not in f.summary and "image" not in f.evidence["missing_rate"]


def test_uneven_classes_are_mentioned(tmp_path):
    df = table()
    df = df[(df["label"] != "low") | (df.groupby("label").cumcount() < 20)]
    df = pd.concat([df, df[df["label"] == "high"]], ignore_index=True).drop(columns="customer_id")
    b = build(df, propose(df, "label"), tmp_path)
    assert any("uneven" in n for n in b.notes)
    assert not any("uneven" in n for n in build(table(), propose(table()), tmp_path).notes)


def test_build_keeps_duplicates_together(tmp_path):
    df = pd.concat([table(400), table(400).head(60)], ignore_index=True)
    df = df.drop(columns="customer_id")
    b = build(df, propose(df), tmp_path)
    s = b.ds.items.assign(split=b.ds.split_of().to_numpy())
    assert s["dup_group"].duplicated().sum() == 60
    assert s.groupby("dup_group")["split"].nunique().max() == 1


def test_build_holdout_time_and_sampling(tmp_path):
    df, hold = table(), table(100, seed=5)
    hold["customer_id"] = "h" + hold["customer_id"]
    b = build(df, propose(df), tmp_path, holdout=hold)
    assert sorted(b.ds.ids_in("test")) == sorted(hold["customer_id"])
    df["when"] = pd.date_range("2024-01-01", periods=len(df)).astype(str)
    p = propose(df).model_copy(update={"time_column": "when", "id_column": None})
    b = build(df, p, tmp_path)
    assert min(b.ds.ids_in("test")) > max(b.ds.ids_in("train"))
    b = build(df, propose(df), tmp_path, limits=Limits(rows=300))
    assert 280 <= len(b.ds.items) <= 320 and any("sample" in n for n in b.notes)


@pytest.mark.parametrize(
    "change, match",
    [
        ({"target": None}, "choose the target"),
        ({"target": "customer_id", "id_column": None}, "regression|two or more"),
        ({"numeric": ["label"]}, "cannot also be a feature"),
        ({"numeric": ["nope"]}, "not in the table"),
        ({"numeric": [], "categorical": []}, "at least one feature"),
        ({"task": "regression"}, "only binary"),
        ({"image_column": "always"}, "no image ZIP"),
    ],
)
def test_bad_contracts(tmp_path, change, match):
    df = table()
    with pytest.raises(UploadError, match=match):
        build(df, propose(df).model_copy(update=change), tmp_path)


def test_formula_cells_are_quoted():
    out = _csv_safe(pd.DataFrame({"a": ["=cmd()", "ok"], "n": [-1, 2]}))
    assert "'=cmd()" in out and "ok,2" in out and "'-1" not in out


# whole jobs ----------------------------------------------------------------------------
def test_image_job(tmp_path):
    rng = np.random.default_rng(0)
    colours = {"red": (200, 30, 30), "blue": (30, 30, 200)}
    rows, files = [], []
    for i in range(160):
        c = ["red", "blue"][i % 2]
        jitter = tuple(int(v + rng.integers(-25, 25)) for v in colours[c])
        files.append((f"pics/{i}.png", png(jitter)))
        rows.append({"file": f"{i}.png", "size": float(rng.normal()), "label": c})
    job = make_job(tmp_path, pd.DataFrame(rows))
    zip_of(job / "in" / "images.zip", files)
    p, _, _ = inspect(job)
    assert p.image_column == "file" and p.task == "binary"
    r = run_job(job, p, Options(mode="auto", max_steps=2), Progress(), embed)
    assert r["final"]["test_macro_f1"] > 0.8


def test_missing_table(tmp_path):
    with pytest.raises(UploadError, match="no table"):
        inspect(tmp_path)
