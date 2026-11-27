"""Download the raw dataset (parquet shards) from the pinned Hugging Face revision."""

from __future__ import annotations

from pathlib import Path

from shagent import config


def download_raw(raw_dir: Path = config.RAW_DIR) -> list[Path]:
    from huggingface_hub import HfApi, hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    files = [
        f
        for f in HfApi().list_repo_files(
            config.HF_DATASET, repo_type="dataset", revision=config.HF_REVISION
        )
        if f.endswith(".parquet")
    ]
    paths = []
    for name in sorted(files):
        local = hf_hub_download(
            config.HF_DATASET,
            name,
            repo_type="dataset",
            revision=config.HF_REVISION,
            local_dir=raw_dir,
        )
        paths.append(Path(local))
        print(f"[download] {name}")
    return paths
