"""Command line entry point.

python -m shagent.cli download    # fetch raw parquet shards (pinned revision)
python -m shagent.cli prepare     # items.parquet + image files, contract check
python -m shagent.cli split       # create (first time) or verify the locked splits
python -m shagent.cli embed       # CLIP image + text embeddings (cached, resumable)
python -m shagent.cli baseline    # clean baselines -> results/baseline_clean.{json,md}
python -m shagent.cli all         # everything above, in order
python -m shagent.cli bench-detect [--only F1 F2]   # week 2 fault bench
python -m shagent.cli heal [--only F1 F7] [--policy rules|llm|random]   # week 3 agent
python -m shagent.cli profile         # reference profile of the clean data (week 4)
python -m shagent.cli bench-unknown   # fault-agnostic detection bench (week 4)
"""

from __future__ import annotations

import argparse
import sys

from shagent import config
from shagent.data.contract import load_contract


def _items_and_splits():
    from shagent.data.prepare import load_items
    from shagent.data.splits import create_or_load_splits

    contract = load_contract(config.CONTRACT_PATH)
    items, classes = load_items()
    splits = create_or_load_splits(items, contract.id_column, contract.target.column)
    return contract, items, classes, splits


def cmd_download(_args) -> None:
    from shagent.data.download import download_raw

    download_raw()


def cmd_prepare(_args) -> None:
    from shagent.data.prepare import prepare

    prepare()


def cmd_split(_args) -> None:
    _, _, _, splits = _items_and_splits()
    print(f"[splits] ok: {splits['split'].value_counts().to_dict()}")


def _embeddings(items, batch_size: int, base_dir=None):
    from shagent.features.embed import ClipEmbedder, embed_items

    embedder = None

    def lazy(kind):
        def encode(batch):
            nonlocal embedder
            if embedder is None:  # only load CLIP if something actually needs embedding
                embedder = ClipEmbedder()
            if kind == "image":
                return embedder.encode_images(batch)
            return embedder.encode_texts(batch)

        return encode

    return embed_items(
        items, base_dir or config.PROCESSED_DIR, lazy("image"), lazy("text"), batch_size=batch_size
    )


def cmd_embed(args) -> None:
    _, items, _, _ = _items_and_splits()
    emb = _embeddings(items, args.batch_size)
    print(f"[embed] image {emb['image'].shape}, text {emb['text'].shape}")


def cmd_baseline(args) -> None:
    from shagent.baseline import run_baselines, save
    from shagent.features.dataset import build_feature_set

    contract, items, classes, splits = _items_and_splits()
    emb = _embeddings(items, args.batch_size)
    fs = build_feature_set(items, splits, emb, contract, classes)
    save(run_baselines(fs, models=tuple(args.models), seeds=tuple(args.seeds)))


def cmd_bench_detect(args) -> None:
    from shagent.fault_bench import run_bench, save
    from shagent.faults import Dataset

    contract, items, classes, splits = _items_and_splits()
    ds = Dataset(items, splits, config.PROCESSED_DIR, contract.id_column)

    def embed(d):
        return _embeddings(d.items, args.batch_size, d.base_dir)

    save(
        run_bench(
            ds,
            contract,
            classes,
            embed,
            only=args.only,
            seed=args.seeds[0],
            train=not args.no_train,
        )
    )


def cmd_heal(args) -> None:
    from shagent.agent.policy import LLMPolicy, RandomPolicy, RulePolicy
    from shagent.faults import Dataset
    from shagent.heal_bench import run_heal_bench, save

    contract, items, classes, splits = _items_and_splits()
    ds = Dataset(items, splits, config.PROCESSED_DIR, contract.id_column)

    def embed(d):
        return _embeddings(d.items, args.batch_size, d.base_dir)

    def make_policy():
        if args.policy == "llm":
            from shagent.agent.llm import CachedLLM, GroqClient

            return LLMPolicy(CachedLLM(GroqClient()))
        if args.policy == "random":
            return RandomPolicy(seed=args.seeds[0])
        return RulePolicy()

    save(
        run_heal_bench(
            ds,
            contract,
            classes,
            embed,
            make_policy,
            only=args.only,
            seed=args.seeds[0],
            max_steps=args.max_steps,
            tag=args.policy,
        ),
        merge=bool(args.only),
    )


def _dataset():
    from shagent.faults import Dataset

    contract, items, classes, splits = _items_and_splits()
    return Dataset(items, splits, config.PROCESSED_DIR, contract.id_column), contract, classes


def cmd_profile(args) -> None:
    from shagent.unknown_bench import build

    ds, contract, classes = _dataset()
    build(
        ds,
        contract,
        classes,
        lambda d: _embeddings(d.items, args.batch_size, d.base_dir),
        seed=args.seeds[0],
    )


def cmd_bench_unknown(args) -> None:
    from shagent.generic.reference import Reference
    from shagent.unknown_bench import REFERENCE_DIR, run_unknown_bench, save

    ds, contract, classes = _dataset()
    if not (REFERENCE_DIR / "reference.json").is_file():
        raise SystemExit("no reference profile: run `python -m shagent.cli profile` first")
    ref = Reference.load(REFERENCE_DIR)
    save(
        run_unknown_bench(
            ds,
            contract,
            classes,
            lambda d: _embeddings(d.items, args.batch_size, d.base_dir),
            ref,
            seed=args.seeds[0],
            agent=not args.no_train,
            only=args.only,
        )
    )


def cmd_bench(args) -> None:
    from shagent.benchmark import report, run_benchmark
    from shagent.generic.reference import Reference
    from shagent.unknown_bench import REFERENCE_DIR

    ds, contract, classes = _dataset()
    if not (REFERENCE_DIR / "reference.json").is_file():
        raise SystemExit("no reference profile: run `python -m shagent.cli profile` first")
    run_benchmark(
        ds,
        contract,
        classes,
        lambda d: _embeddings(d.items, args.batch_size, d.base_dir),
        Reference.load(REFERENCE_DIR),
        policies=args.policies,
        seeds=args.seeds,
        only=args.only,
        max_steps=args.max_steps,
    )
    report()


def cmd_bench_report(args) -> None:
    from shagent.benchmark import report

    report()


def cmd_all(args) -> None:
    for step in (cmd_download, cmd_prepare, cmd_split, cmd_embed, cmd_baseline):
        step(args)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="shagent")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn in [
        ("download", cmd_download),
        ("prepare", cmd_prepare),
        ("split", cmd_split),
        ("embed", cmd_embed),
        ("baseline", cmd_baseline),
        ("all", cmd_all),
        ("bench-detect", cmd_bench_detect),
        ("heal", cmd_heal),
        ("profile", cmd_profile),
        ("bench-unknown", cmd_bench_unknown),
        ("bench", cmd_bench),
        ("bench-report", cmd_bench_report),
    ]:
        p = sub.add_parser(name)
        p.set_defaults(func=fn)
        p.add_argument("--batch-size", type=int, default=64)
        p.add_argument("--models", nargs="+", default=["mlp", "lgbm"], choices=["mlp", "lgbm"])
        p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
        p.add_argument("--only", nargs="+", default=None, help="bench-detect: e.g. F1 F2")
        p.add_argument("--no-train", action="store_true", help="bench-detect: detection only")
        p.add_argument("--policy", default="rules", choices=["rules", "llm", "random"])
        p.add_argument("--max-steps", type=int, default=6, help="heal: repair steps per run")
        p.add_argument(
            "--policies",
            nargs="+",
            default=["random", "rules", "llm_nomem", "llm"],
            choices=["random", "rules", "llm_nomem", "llm"],
            help="bench: policies to run",
        )
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows consoles: never die on a symbol
        stream.reconfigure(errors="replace")
    args.func(args)


if __name__ == "__main__":
    main()
