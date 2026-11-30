"""Week 3 bench: let the agent repair each injected fault, measured on the locked test split.

For every scenario of the fault bench:
  1. inject the fault (train/val only, except schema breaks which hit every row),
  2. run the agent loop (diagnose -> decide -> repair -> measure, with rollback),
  3. score the initial (no-fix) and the final version once on the clean test split.

    recovery = (F1_after - F1_broken) / (F1_clean - F1_broken)

Recovery is only reported when the fault cost at least ``MIN_LOSS`` test macro-F1;
smaller losses are within seed noise, and then only the change is shown.

    python -m shagent.cli heal                     # all scenarios, rule policy
    python -m shagent.cli heal --only F1 F7 --policy llm
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from shagent import config
from shagent.agent.graph import run_agent
from shagent.agent.schemas import Budget
from shagent.agent.trace import _plain
from shagent.data.contract import Contract
from shagent.fault_bench import SCENARIOS, _scenario_key
from shagent.faults import Dataset, inject

MIN_LOSS = 0.005


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def recovery(clean: float | None, broken: float | None, after: float | None) -> float | None:
    if clean is None or after is None:
        return None
    broken = 0.0 if broken is None else broken  # a crashed pipeline scores nothing
    lost = clean - broken
    return None if lost < MIN_LOSS else (after - broken) / lost


def run_heal_bench(
    ds: Dataset,
    contract: Contract,
    classes: list[str],
    embed: Callable[[Dataset], dict],
    make_policy: Callable[[], object],
    only: list[str] | None = None,
    seed: int = 42,
    max_steps: int = 6,
    tag: str = "rules",
) -> dict:
    rows, clean_f1 = [], None
    for name, code, params, expected in SCENARIOS:
        if only and _scenario_key(name) not in only and name != "clean":
            continue
        broken = ds if code is None else inject(code, ds, contract, seed=seed, **params)[0]
        run_dir = config.ROOT / "runs" / "heal" / tag / _slug(name)
        print(f"[heal] === {name} ===", flush=True)
        r = run_agent(
            broken,
            contract,
            classes,
            embed,
            policy=make_policy(),
            budget=Budget(max_steps=max_steps),
            run_dir=run_dir,
            seed=seed,
        )
        before, after = r["initial"]["test_macro_f1"], r["final"]["test_macro_f1"]
        if code is None:
            clean_f1 = before
        rows.append(
            {
                "scenario": name,
                "fault": code,
                "expected": expected,
                "test_broken": before,
                "test_after": after,
                "recovery": recovery(clean_f1, before, after) if code else None,
                "crashed_before": bool(r["initial"]["crashed"]),
                "actions": r["kept_actions"],
                "tried": [h["action"] for h in r["history"] if h["action"]],
                "stop_reason": r["stop_reason"],
                "steps": r["steps"],
                "rows_dropped": r["train_rows_dropped"],
                "changelog": r["changelog"],
                "llm_calls": r["budget"]["llm_calls"],
                "tokens": r["budget"]["tokens"],
                "seconds": r["budget"]["seconds"],
                "run_dir": str(run_dir.relative_to(config.ROOT)),
            }
        )
    return {"seed": seed, "policy": tag, "clean_test_f1": clean_f1, "scenarios": rows}


def _f(x) -> str:
    return "crash" if x is None else f"{x:.4f}"


def to_markdown(result: dict) -> str:
    clean = result["clean_test_f1"]
    out = [
        f"# Heal bench: agent repairs on the real data (policy `{result['policy']}`)",
        "",
        f"Seed {result['seed']}. Clean test macro-F1 {_f(clean)}. Each fault is injected, the "
        "agent repairs train/val (rolling back any repair that makes val worse), and the "
        "initial and final versions are scored once on the locked clean test split. "
        f"Recovery = share of the lost test F1 won back; shown only when the fault cost ≥ "
        f"{MIN_LOSS} F1 (smaller losses are seed noise).",
        "",
        "| Scenario | Test F1 broken | Test F1 after | Δ | Recovery | Repairs kept "
        "| Tried, rolled back | Stop |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in result["scenarios"]:
        b, a = r["test_broken"], r["test_after"]
        delta = "—" if a is None or b is None else f"{a - b:+.4f}"
        rec = "—" if r["recovery"] is None else f"{r['recovery']:.0%}"
        if r["crashed_before"] and a is not None:
            rec = "restored"
        failed = [x for x in r["tried"] if x not in r["actions"]]
        out.append(
            f"| {r['scenario']} | {_f(b)} | {_f(a)} | {delta} | {rec} | "
            f"{', '.join(r['actions']) or '—'} | {', '.join(failed) or '—'} | "
            f"{r['stop_reason']} |"
        )
    out += ["", "## What the agent changed", ""]
    for r in result["scenarios"]:
        if r["changelog"]:
            out.append(f"- **{r['scenario']}**: " + "; ".join(r["changelog"]))
    out.append("")
    return "\n".join(out)


def _merge(old: dict, new: dict) -> dict:
    """Rerun of some scenarios (``--only``): replace them, keep the others."""
    by_name = {r["scenario"]: r for r in old["scenarios"]} | {
        r["scenario"]: r for r in new["scenarios"]
    }
    order = [name for name, *_ in SCENARIOS]
    rows = [by_name[n] for n in order if n in by_name]
    return new | {"scenarios": rows}


def save(result: dict, merge: bool = False) -> None:
    stem = f"heal_bench_{result['policy']}"
    existing = config.RESULTS_DIR / f"{stem}.json"
    if merge and existing.is_file():
        result = _merge(json.loads(existing.read_text(encoding="utf-8")), result)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / f"{stem}.json").write_text(
        json.dumps(_plain(result), indent=2, default=str), encoding="utf-8"
    )
    (config.RESULTS_DIR / f"{stem}.md").write_text(to_markdown(result), encoding="utf-8")
    print(f"[heal] wrote {config.RESULTS_DIR / f'{stem}.md'}")
