"""Turn the raw parquet shards into a clean items table plus one image file per item.

Output:
    data/processed/items.parquet   id, image_path, text, tabular columns, target, excluded columns
    data/processed/images/<id>.jpg
    data/processed/metadata.json   classes and row counts
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from shagent import config
from shagent.data.contract import Contract, load_contract, validate
from shagent.data.dedup import duplicate_groups
from shagent.data.masking import build_pattern, mask_terms, mask_text

_JPEG_MAGIC = b"\xff\xd8\xff"


def _image_bytes(cell) -> bytes:
    """Hugging Face stores images as {"bytes": ..., "path": ...}."""
    data = cell.get("bytes") if isinstance(cell, dict) else cell
    if not data:
        raise ValueError("empty image")
    return data


def _write_image(data: bytes, path: Path) -> None:
    if data[:3] == _JPEG_MAGIC:
        path.write_bytes(data)
    else:  # re-encode PNG etc. so every file is a JPEG
        Image.open(io.BytesIO(data)).convert("RGB").save(path, format="JPEG", quality=95)


def prepare(
    raw_dir: Path = config.RAW_DIR,
    processed_dir: Path = config.PROCESSED_DIR,
    contract: Contract | None = None,
) -> pd.DataFrame:
    contract = contract or load_contract(config.CONTRACT_PATH)
    shards = sorted(raw_dir.rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet files under {raw_dir}. Run `download` first.")

    raw = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
    n_raw = len(raw)
    raw = raw.rename(columns={"productDisplayName": "text"})

    target = contract.target.column
    raw["text"] = raw["text"].astype("string").str.strip()
    raw = raw[raw["text"].notna() & (raw["text"] != "") & raw[target].notna()]
    raw = raw.drop_duplicates(subset=contract.id_column)

    counts = raw[target].value_counts()
    k = contract.target.top_k_classes
    classes = sorted(counts.index[:k] if k else counts.index)
    items = raw[raw[target].isin(classes)].copy()

    images_dir = processed_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    image_paths = []
    for item_id, cell in zip(items[contract.id_column], items["image"], strict=True):
        rel = Path("images") / f"{item_id}.jpg"
        dest = processed_dir / rel
        if not dest.exists():
            _write_image(_image_bytes(cell), dest)
        image_paths.append(rel.as_posix())
    items["image_path"] = image_paths
    items["text"] = items["text"].astype(str)

    masking = contract.text_masking
    if masking:
        values = [v for c in masking.terms_from_columns for v in raw[c].dropna().unique()]
        pattern = build_pattern(mask_terms(values, masking.extra_terms))
        if masking.keep_original_as:
            items[masking.keep_original_as] = items["text"]
        items["text"] = mask_text(items["text"], pattern)

    # near-duplicate re-listings share a group, so splitting never separates them
    texts = items["text"].str.lower().to_numpy()
    groups = duplicate_groups(texts, [processed_dir / p for p in items["image_path"]])
    items["dup_group"] = items[contract.id_column].to_numpy()[groups]
    n_dup = int(len(items) - len(np.unique(groups)))

    keep = [contract.id_column, "image_path", "text", *contract.tabular.columns, target]
    keep += [e.column for e in contract.excluded_columns if e.column in items.columns]
    items = items[keep].sort_values(contract.id_column).reset_index(drop=True)

    violations = validate(items, contract, classes=classes)
    if violations:
        lines = "\n".join(f"  - {v.column}: {v.check} ({v.detail})" for v in violations)
        raise ValueError(f"Prepared data violates the contract:\n{lines}")

    processed_dir.mkdir(parents=True, exist_ok=True)
    items.to_parquet(processed_dir / "items.parquet", index=False)
    metadata = {
        "dataset": config.HF_DATASET,
        "revision": config.HF_REVISION,
        "rows_raw": n_raw,
        "rows_kept": len(items),
        "target": target,
        "classes": classes,
        "class_counts": {c: int(counts[c]) for c in classes},
        "near_duplicate_rows": n_dup,
    }
    (processed_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"[prepare] kept {len(items)}/{n_raw} rows, {len(classes)} classes, "
        f"{n_dup} rows are near-duplicates of another row (grouped for splitting)"
    )
    return items


def load_items(processed_dir: Path = config.PROCESSED_DIR) -> tuple[pd.DataFrame, list[str]]:
    items = pd.read_parquet(processed_dir / "items.parquet")
    meta = json.loads((processed_dir / "metadata.json").read_text(encoding="utf-8"))
    return items, meta["classes"]
