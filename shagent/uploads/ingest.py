"""Read uploaded files defensively. Everything here treats its input as hostile.

- tables: CSV or Parquet only, size / row / column limits, several text encodings;
- image ZIPs: capped file count, per-file and total uncompressed size and compression
  ratio, image extensions only, no absolute paths, ``..`` or links, and every image must
  decode. Files are written under names we choose, never under names from the archive.
"""

from __future__ import annotations

import io
import re
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pandas as pd
from PIL import Image

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class UploadError(ValueError):
    """A problem with the upload that the user can fix; the message is shown to them."""


@dataclass(frozen=True)
class Limits:
    table_bytes: int = 200 * 1024**2
    zip_bytes: int = 1024**3
    rows: int = 100_000
    columns: int = 200
    images: int = 100_000
    image_bytes: int = 20 * 1024**2
    images_total_bytes: int = 4 * 1024**3
    image_pixels: int = 40_000_000
    max_ratio: float = 200.0  # uncompressed / compressed, above it is a ZIP bomb
    code_bytes: int = 200 * 1024


def read_table(path: Path, name: str, limits: Limits = Limits()) -> pd.DataFrame:  # noqa: B008
    size = path.stat().st_size
    if size == 0:
        raise UploadError(f"{name} is empty")
    if size > limits.table_bytes:
        raise UploadError(f"{name} is {size / 1e6:.0f} MB; the limit is "
                          f"{limits.table_bytes / 1e6:.0f} MB")  # fmt: skip
    ext = Path(name).suffix.lower()
    if ext == ".parquet":
        import pyarrow.parquet as pq

        try:  # check the declared size first: parquet compresses very well
            meta = pq.ParquetFile(path).metadata
            _check_shape(meta.num_rows, meta.num_columns, name, limits, hard_rows=True)
            df = pd.read_parquet(path)
        except UploadError:
            raise
        except Exception as exc:
            raise UploadError(f"{name} is not a readable Parquet file: {_short(exc)}") from exc
    elif ext in (".csv", ".tsv"):
        df = _read_csv(path, name, limits, "\t" if ext == ".tsv" else None)
    else:
        raise UploadError(f"{name}: only .csv, .tsv and .parquet tables are supported")
    _check_shape(len(df), len(df.columns), name, limits, hard_rows=True)
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        dup = df.columns[df.columns.duplicated()].tolist()
        raise UploadError(f"{name} has duplicate column names: {dup[:5]}")
    nested = [c for c in df.columns if df[c].map(lambda v: isinstance(v, dict | list)).any()]
    if nested:
        raise UploadError(f"{name}: nested values are not supported (columns {nested[:5]})")
    return df


def _check_shape(rows: int, cols: int, name: str, limits: Limits, hard_rows: bool) -> None:
    if rows == 0:
        raise UploadError(f"{name} has no rows")
    if cols > limits.columns:
        raise UploadError(f"{name} has {cols} columns; the limit is {limits.columns}")
    if hard_rows and rows > 20 * limits.rows:
        raise UploadError(f"{name} has {rows:,} rows; the limit is {20 * limits.rows:,}")


def _read_csv(path: Path, name: str, limits: Limits, sep: str | None) -> pd.DataFrame:
    raw = path.read_bytes()
    if b"\x00" in raw[:4096] and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise UploadError(f"{name} looks like a binary file, not a CSV")
    encodings = ["utf-16"] if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else ["utf-8-sig"]
    encodings.append("cp1252")
    for enc in encodings:
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise UploadError(f"{name}: unknown text encoding (use UTF-8)")
    if sep is None:
        head = text.split("\n", 1)[0]
        sep = max((",", ";", "\t", "|"), key=head.count)
    try:
        return pd.read_csv(io.StringIO(text), sep=sep, nrows=20 * limits.rows + 1)
    except Exception as exc:
        raise UploadError(f"{name} is not a valid CSV: {_short(exc)}") from exc


def extract_images(path: Path, out_dir: Path, limits: Limits = Limits()):  # noqa: B008
    """Unpack an image ZIP. Returns ({name in the archive: file name in out_dir}, warnings)."""
    if path.stat().st_size > limits.zip_bytes:
        raise UploadError(f"the image ZIP is larger than {limits.zip_bytes / 1e9:.1f} GB")
    try:
        z = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise UploadError("the image archive is not a valid ZIP file") from exc
    out_dir.mkdir(parents=True, exist_ok=True)
    names, bad, skipped, total = {}, [], 0, 0
    with z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        if len(infos) > limits.images:
            raise UploadError(f"the ZIP holds {len(infos):,} files; the limit is {limits.images:,}")
        if sum(i.file_size for i in infos) > limits.images_total_bytes:
            raise UploadError("the ZIP is too large once unpacked")
        for i in infos:
            name = _safe_name(i)
            ext = PurePosixPath(name).suffix.lower()
            if ext not in IMAGE_EXT or name.startswith("__MACOSX/"):
                skipped += 1
                continue
            if i.file_size > limits.image_bytes:
                raise UploadError(f"{name!r} is larger than {limits.image_bytes / 1e6:.0f} MB")
            if i.file_size > 1e6 and i.file_size > limits.max_ratio * max(i.compress_size, 1):
                raise UploadError(f"{name!r} is compressed suspiciously well (ZIP bomb?)")
            try:  # the header may lie about the size, so cap what is actually read
                with z.open(i) as f:
                    data = f.read(limits.image_bytes + 1)
            except Exception as exc:  # bad CRC, encrypted entry, unknown compression
                raise UploadError(f"cannot read {name!r} from the ZIP: {_short(exc)}") from exc
            total += len(data)
            if len(data) > limits.image_bytes or total > limits.images_total_bytes:
                raise UploadError("the ZIP is too large once unpacked")
            if not _decodes(data, limits):
                bad.append(name)
                continue
            target = f"{len(names):06d}{ext}"
            (out_dir / target).write_bytes(data)
            names[name] = target
    if not names:
        raise UploadError("the ZIP holds no readable images")
    notes = []
    if bad:
        notes.append(f"{len(bad)} images could not be decoded and count as missing: {bad[:5]}")
    if skipped:
        notes.append(f"{skipped} files in the ZIP are not images and were ignored")
    return names, notes


def _safe_name(info: zipfile.ZipInfo) -> str:
    name = info.filename.replace("\\", "/")
    parts = PurePosixPath(name).parts
    if name.startswith("/") or ".." in parts or re.match(r"^[A-Za-z]:", name) or "\x00" in name:
        raise UploadError(f"unsafe path in the ZIP: {info.filename[:80]!r}")
    if (info.external_attr >> 16) & 0o170000 == 0o120000:
        raise UploadError(f"the ZIP contains a link: {info.filename[:80]!r}")
    return name


def _decodes(data: bytes, limits: Limits) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(io.BytesIO(data)) as im:
                if im.width * im.height > limits.image_pixels or min(im.size) < 2:
                    return False
                im.convert("RGB").load()
        return True
    except Exception:
        return False


def _short(exc: Exception) -> str:
    return str(exc).strip().split("\n")[0][:200]
