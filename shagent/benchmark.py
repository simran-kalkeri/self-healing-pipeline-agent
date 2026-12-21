"""Week 5: the full benchmark (BUILD_PLAN sections 8 and 14.4).

Every scenario (clean, the known faults F1-F8, and the held-out faults U1-U8 that no
part of the agent was developed on) is run with every policy and seed:

- ``none``: no fix, the broken data is used as is (the "test F1 broken" column);
- ``random``: a random valid repair per step, same budget;
- ``rules``: the rule policy (fixed priority + playbook, skills, escalation);
- ``llm_nomem``: the LLM without memory (no action scores, no history);
- ``llm``: the full agent.

Each run is saved on its own under ``results/bench/raw`` and skipped when it is already
there, so a long benchmark resumes after an interruption (laptop sleep, an LLM rate
limit). ``python -m shagent.cli bench-report`` turns the raw runs into the tables.

    python -m shagent.cli bench --policies rules random --seeds 42 43 44
    python -m shagent.cli bench --policies llm llm_nomem --seeds 42 --only U1 U2
    python -m shagent.cli bench-report
"""

from __future__ import annotations

import json
import random
import statistics
from collections.abc import Callable

from shagent import config
from shagent.agent.graph import run_agent
from shagent.agent.llm import RateLimited
from shagent.agent.schemas import Budget
from shagent.agent.skills import SkillLibrary
from shagent.agent.trace import _plain
from shagent.fault_bench import SCENARIOS as KNOWN
from shagent.faults import inject
from shagent.heal_bench import MIN_LOSS, _slug, recovery

BENCH_DIR = config.RESULTS_DIR / "bench"
RAW_DIR = BENCH_DIR / "raw"
POLICIES = ("random", "rules", "llm_nomem", "llm")

# name, code, params, group ("seen" / "unseen"), where the fault is (view columns)
UNSEEN = [
    ("U1 year in two digits 50%", "U1", {}, ["year"]),
    ("U2 baseColour/season swapped 50%", "U2", {}, ["baseColour", "season"]),
    ("U3 RGB/BGR swap 30%", "U3", {}, ["image"]),
    ("U4 one class's titles in Spanish", "U4", {}, ["text"]),
    ("U5 conflicting duplicates 10%", "U5", {}, ["label", "image", "text"]),
    ("U6 shifted class ids 30%", "U6", {}, ["label"]),
    ("U7 year offset +5 50%", "U7", {}, ["year"]),
    ("U8 placeholder titles 30%", "U8", {}, ["text"]),
]
SEEN_WHERE = {
    "F1": ["label"], "F2": ["image"], "F3": ["text", "image"], "F4": ["label"],
    "F5": ["image", "text"], "F6": ["gender", "image"], "F7": ["year", "usage"],
    "F8": ["usage", "image"],
}  # fmt: skip
SCENARIOS = (
    [("clean", None, {}, "clean", [])]
    + [(n, c, p, "seen", SEEN_WHERE[c]) for n, c, p, _ in KNOWN if c]
    + [(n, c, p, "unseen", w) for n, c, p, w in UNSEEN]
)


def scenario_key(name: str) -> str:
    return "clean" if name == "clean" else name.split()[0]


def make_policy(name: str, seed: int):
    from shagent.agent.policy import LLMPolicy, RandomPolicy, RulePolicy

    if name == "random":
        return RandomPolicy(seed=seed)
    if name == "rules":
        return RulePolicy()
    from shagent.agent.llm import CachedLLM, GroqClient

    p = LLMPolicy(CachedLLM(GroqClient()), use_memory=name == "llm")
    p.name = name
    return p


def _view_column(c: str, target: str) -> str:
    return "label" if c == target else c


def detection(result: dict, truth, group: str, expected_tool: str | None, target: str) -> dict:
    """What the first diagnosis found, against the ground truth."""
    found = {n: f for n, f in result.get("initial_findings", {}).items() if f["fired"]}
    where = {_view_column(c, target) for c in truth.columns} if truth else set()
    columns = set()
    for n, f in found.items():
        columns |= {"label"} if n in ("label_issues", "class_balance") else set(f["columns"])
    tools = (
        [expected_tool] if group == "seen" and expected_tool else ["profile_shift", "error_slices"]
    )
    rows = set()
    for n in tools:
        if n in found:
            rows |= set(found[n]["rows"])
    truth_rows = set(truth.rows) if truth else set()
    hit = len(rows & truth_rows)
    return {
        "fired": sorted(found),
        "noticed": bool(found),
        "right_tool": (expected_tool in found) if group == "seen" and expected_tool else None,
        "located": bool(where & columns) if where else None,
        "row_recall": hit / len(truth_rows)
        if truth_rows and rows
        else (0.0 if truth_rows else None),
        "row_precision": hit / len(rows) if rows and truth_rows else None,
    }


def run_one(
    ds, contract, classes, embed, ref, scenario, seed, policy, max_steps, make=make_policy
) -> dict:
    name, code, params, group, where = scenario
    broken, truth = (ds, None) if code is None else inject(code, ds, contract, seed=seed, **params)
    run_dir = config.ROOT / "runs" / "bench" / policy / str(seed) / _slug(name)
    r = run_agent(
        broken,
        contract,
        classes,
        embed,
        policy=make(policy, seed),
        # wall time is not a budget here: a sleeping laptop would end runs early
        budget=Budget(max_steps=max_steps, max_seconds=7 * 24 * 3600),
        run_dir=run_dir,
        seed=seed,
        echo=False,
        reference=ref,
        skills=SkillLibrary(None),  # every run starts without skills: runs are independent
    )
    expected_tool = next((t for n, c, p, t in KNOWN if n == name), None)
    events = [json.loads(x) for x in open(run_dir / "trace.jsonl", encoding="utf-8")]
    sources = [e["decision"]["source"] for e in events if e["node"] == "decide"]
    return {
        "scenario": name,
        "fault": code,
        "group": group,
        "policy": policy,
        "seed": seed,
        "test_broken": r["initial"]["test_macro_f1"],
        "test_after": r["final"]["test_macro_f1"],
        "crashed_before": bool(r["initial"]["crashed"]),
        "stop": r["stop_reason"],
        "kept": r["kept_actions"],
        "tried": [h["action"] for h in r["history"] if h["action"]],
        "steps": r["steps"],
        "incident": bool(r.get("incident")),
        "llm_calls": r["budget"]["llm_calls"],
        "tokens": r["budget"]["tokens"],
        "seconds": r["budget"]["seconds"],
        "fallbacks": sources.count("fallback"),
        "decision_sources": sources,
        "detection": detection(r, truth, group, expected_tool, contract.target.column),
        "changelog": r["changelog"],
        "run_dir": str(run_dir.relative_to(config.ROOT)),
    }


def raw_path(policy: str, seed: int, name: str):
    return RAW_DIR / f"{policy}__{seed}__{_slug(name)}.json"


def run_benchmark(
    ds,
    contract,
    classes,
    embed: Callable,
    ref,
    policies=POLICIES,
    seeds=(42, 43, 44),
    only: list[str] | None = None,
    max_steps: int = 6,
    make: Callable = make_policy,
) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    blocked: set[str] = set()  # LLM policies that hit a rate limit this session
    for seed in seeds:
        for sc in SCENARIOS:
            if only and scenario_key(sc[0]) not in only and sc[1] is not None:
                continue
            for policy in policies:
                path = raw_path(policy, seed, sc[0])
                if path.is_file() or policy in blocked:
                    continue
                print(f"[bench] seed {seed} {policy:9s} {sc[0]}", flush=True)
                try:
                    row = run_one(
                        ds, contract, classes, embed, ref, sc, seed, policy, max_steps, make
                    )
                except RateLimited as exc:
                    print(f"[bench] {policy}: {exc}; skipping its remaining runs", flush=True)
                    blocked.add(policy)
                    continue
                path.write_text(json.dumps(_plain(row), indent=1, default=str), encoding="utf-8")
                print(
                    f"[bench]   test F1 {row['test_broken']} -> {row['test_after']} "
                    f"{row['stop']} kept={row['kept']} {row['seconds']:.0f}s",
                    flush=True,
                )


# report --------------------------------------------------------------------------------
def load_raw() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RAW_DIR.glob("*.json"))]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def _std(xs):
    xs = [x for x in xs if x is not None]
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def summarize(rows: list[dict]) -> dict:
    """Per scenario x policy: recovery (mean, std over seeds), safety and cost."""
    clean = {
        r["seed"]: r["test_broken"] for r in rows if r["scenario"] == "clean" and r["test_broken"]
    }
    cells: dict = {}
    for r in rows:
        c = clean.get(r["seed"])
        rec = recovery(c, r["test_broken"], r["test_after"]) if r["fault"] else None
        b, a = r["test_broken"], r["test_after"]
        worse = (a is None and b is not None) or (
            a is not None and b is not None and a < b - MIN_LOSS
        )
        if r["fault"] is None and c is not None and a is not None:
            worse = a < c - MIN_LOSS
        cells.setdefault((r["scenario"], r["policy"]), []).append(
            r | {"recovery": rec, "worse": worse}
        )
    out = {}
    for (scenario, policy), rs in cells.items():
        recs = [x["recovery"] for x in rs]
        out[(scenario, policy)] = {
            "n": len(rs),
            "recovery": _mean(recs),
            "recovery_std": _std(recs),
            "recovery_n": sum(x is not None for x in recs),
            "restored": all(x["crashed_before"] and x["test_after"] is not None for x in rs),
            "broken": _mean([x["test_broken"] for x in rs]),
            "after": _mean([x["test_after"] for x in rs]),
            "worse": sum(x["worse"] for x in rs),
            "stops": sorted({x["stop"] for x in rs}),
            "llm_calls": _mean([x["llm_calls"] for x in rs]),
            "tokens": _mean([x["tokens"] for x in rs]),
            "seconds": _mean([x["seconds"] for x in rs]),
            "fallbacks": sum(x["fallbacks"] for x in rs),
            "detection": rs[0]["detection"],
            "group": rs[0]["group"],
        }
    return out


def pooled(rows: list[dict], group: str, policy: str, draws: int = 2000) -> dict | None:
    """Total F1 won back / total F1 lost, over every run of a group that has both scores.

    A mean of per-fault percentages is dominated by faults that cost almost nothing. The
    95% interval on the mean gain resamples whole faults: seeds of one fault are related.
    """
    clean = {r["seed"]: r["test_broken"] for r in rows if r["fault"] is None}
    by: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        if r["policy"] != policy or r["group"] != group or not r["fault"]:
            continue
        c, b, a = clean.get(r["seed"]), r["test_broken"], r["test_after"]
        if None not in (c, b, a):
            by.setdefault(r["scenario"], []).append((c - b, a - b))
    runs = [x for v in by.values() for x in v]
    if not runs:
        return None
    lost, won = sum(x[0] for x in runs), sum(x[1] for x in runs)
    rng, faults, means = random.Random(0), list(by.values()), []
    for _ in range(draws):
        pick = [x[1] for v in rng.choices(faults, k=len(faults)) for x in v]
        means.append(sum(pick) / len(pick))
    means.sort()
    return {
        "n": len(runs),
        "recovery": won / lost if lost > 0 else None,
        "gain": won / len(runs),
        "low": means[int(0.025 * draws)],
        "high": means[int(0.975 * draws) - 1],
    }


def _pct(x) -> str:
    return "—" if x is None else f"{x:.0%}"


def _cell(s: dict | None) -> str:
    if not s:
        return "·"
    if s["restored"]:
        return "restored"
    if s["recovery"] is None:
        d = None if s["after"] is None or s["broken"] is None else s["after"] - s["broken"]
        return "no loss" if d is None else f"no loss ({d:+.3f})"
    txt = _pct(s["recovery"])
    if s["recovery_n"] > 1:
        txt += f" ± {s['recovery_std'] * 100:.0f}"
    if s["recovery_n"] < s["n"]:
        txt += f" ({s['recovery_n']} of {s['n']} seeds)"
    return txt + (" ⚠" if s["worse"] else "")


def to_markdown(rows: list[dict]) -> str:
    summ = summarize(rows)
    policies = [p for p in POLICIES if any(k[1] == p for k in summ)]
    seeds = sorted({r["seed"] for r in rows})
    names = [sc[0] for sc in SCENARIOS if any(k[0] == sc[0] for k in summ)]
    out = [
        "# Benchmark: recovery of lost test macro-F1",
        "",
        f"Seeds {', '.join(map(str, seeds))}. Recovery = (F1 after − F1 broken) / (F1 clean − "
        f"F1 broken) on the locked clean test split, mean ± std (points) over seeds; only "
        f"when the fault costs ≥ {MIN_LOSS} F1 (cells say so when some seeds did not). "
        "⚠ = at least one run ended worse than the "
        "broken model. *Seen* faults are the families the diagnostics were written for; "
        "*unseen* (U1–U8) are held out: never used to develop or tune the agent.",
        "",
        "| Scenario | Test F1 broken (no fix) | " + " | ".join(policies) + " |",
        "|---|---|" + "---|" * len(policies),
    ]
    group = None
    for n in names:
        g = next(sc[3] for sc in SCENARIOS if sc[0] == n)
        if g != group:
            out.append(f"| **{g}** |  |" + " |" * len(policies))
            group = g
        any_s = next(summ[(n, p)] for p in policies if (n, p) in summ)
        broken = "crash" if any_s["broken"] is None else f"{any_s['broken']:.4f}"
        out.append(
            f"| {n} | {broken} | " + " | ".join(_cell(summ.get((n, p))) for p in policies) + " |"
        )

    out += [
        "",
        "## Seen vs unseen",
        "",
        "Pooled recovery = total F1 won back / total F1 lost over all runs. Gain = mean change "
        "in test F1 per run, with a 95% bootstrap interval over faults.",
        "",
        "| Policy | Seen: pooled recovery | Seen: gain | Unseen: pooled recovery | "
        "Unseen: gain | Runs worse than broken | Clean data changed | LLM calls / run | "
        "Tokens / run | Minutes / run |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in policies:
        mine = {k[0]: v for k, v in summ.items() if k[1] == p}

        def pool(group, p=p):
            x = pooled(rows, group, p)
            if x is None:
                return "— | —"
            return f"{_pct(x['recovery'])} | {x['gain']:+.4f} [{x['low']:+.4f}, {x['high']:+.4f}]"

        runs = [r for r in rows if r["policy"] == p]
        worse = sum(v["worse"] for v in mine.values())
        clean_changed = sum(1 for r in runs if r["fault"] is None and r["kept"])
        out.append(
            f"| {p} | {pool('seen')} | {pool('unseen')} | {worse} / {len(runs)} | "
            f"{clean_changed} / {sum(1 for r in runs if r['fault'] is None)} | "
            f"{_mean([r['llm_calls'] for r in runs]):.1f} | "
            f"{_mean([r['tokens'] for r in runs]):.0f} | "
            f"{_mean([r['seconds'] for r in runs]) / 60:.1f} |"
        )
    fb = sum(r["fallbacks"] for r in rows if r["policy"].startswith("llm"))
    if fb:
        out += ["", f"LLM decisions that fell back to the rules (invalid answer or outage): {fb}."]

    out += [
        "",
        "## Detection (first diagnosis, seed " + str(seeds[0]) + ")",
        "",
        "| Scenario | Tools that fired | Right tool | Located | Row recall | Row precision |",
        "|---|---|---|---|---|---|",
    ]
    first = {r["scenario"]: r for r in rows if r["seed"] == seeds[0] and r["policy"] == "rules"}
    for n in names:
        if n not in first or first[n]["fault"] is None:
            continue
        d = first[n]["detection"]
        yn = {True: "yes", False: "**no**", None: "—"}
        out.append(
            f"| {n} | {', '.join(d['fired']) or 'none'} | {yn[d['right_tool']]} | "
            f"{yn[d['located']]} | {_pct(d['row_recall'])} | {_pct(d['row_precision'])} |"
        )
    out.append("")
    return "\n".join(out)


CHART_LOSS = 0.01
PALETTE = {"random": "#9aa0a6", "rules": "#4c78a8", "llm_nomem": "#f2b134", "llm": "#e45756"}


def to_svg(rows: list[dict]) -> str:
    """Grouped bars: pooled recovery per fault that costs >= CHART_LOSS F1 on average."""
    summ = summarize(rows)
    clean = _mean([r["test_broken"] for r in rows if r["fault"] is None])

    def share(n, p):  # ratio of means: stable, unlike a mean of per-seed ratios
        c = summ.get((n, p))
        if clean is None or not c or c["broken"] is None or c["after"] is None:
            return None
        lost = clean - c["broken"]
        return (c["after"] - c["broken"]) / lost if lost >= CHART_LOSS else None

    policies = [p for p in POLICIES if any(k[1] == p for k in summ)]
    names = [sc[0] for sc in SCENARIOS if any(share(sc[0], p) is not None for p in policies)]
    bar, gap, left, top, h = 9, 14, 250, 40, 200
    row_h = bar * len(policies) + gap
    height = top + row_h * len(names) + 50
    width = left + h * 2 + 140
    x0 = left + h  # 0% line; bars from -100% to +100%
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'font-family="system-ui, sans-serif" font-size="11">',
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
        f'<text x="{left}" y="20" font-size="13" font-weight="600">Recovery of lost test '
        f"macro-F1, faults that cost at least {CHART_LOSS}</text>",
    ]
    for pct in (-100, -50, 0, 50, 100):
        x = x0 + pct / 100 * h
        parts.append(
            f'<line x1="{x}" y1="{top - 5}" x2="{x}" y2="{height - 40}" stroke="#ddd"/>'
            f'<text x="{x}" y="{height - 26}" text-anchor="middle" fill="#666">{pct}%</text>'
        )
    for i, n in enumerate(names):
        y = top + i * row_h
        parts.append(
            f'<text x="{left - 8}" y="{y + row_h / 2}" text-anchor="end" '
            f'dominant-baseline="middle">{n}</text>'
        )
        for j, p in enumerate(policies):
            rec = share(n, p)
            if rec is None:
                continue
            v = max(-1.0, min(1.0, rec))
            x, w = (x0, v * h) if v >= 0 else (x0 + v * h, -v * h)
            parts.append(
                f'<rect x="{x:.1f}" y="{y + j * bar:.1f}" width="{w:.1f}" height="{bar - 1}" '
                f'fill="{PALETTE[p]}"><title>{n} / {p}: {rec:.0%}</title></rect>'
            )
    for j, p in enumerate(policies):
        y = top + 10 + j * 16
        parts.append(
            f'<rect x="{x0 + h + 20}" y="{y}" width="10" height="10" fill="{PALETTE[p]}"/>'
            f'<text x="{x0 + h + 36}" y="{y + 9}">{p}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def report() -> None:
    rows = load_raw()
    if not rows:
        raise SystemExit(f"no runs in {RAW_DIR}")
    (config.RESULTS_DIR / "bench_table.md").write_text(to_markdown(rows), encoding="utf-8")
    (config.RESULTS_DIR / "bench_recovery.svg").write_text(to_svg(rows), encoding="utf-8")
    print(f"[bench] {len(rows)} runs -> {config.RESULTS_DIR / 'bench_table.md'}")
