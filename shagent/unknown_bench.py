"""Week 4 bench: does the fault-agnostic layer notice and locate faults it knows
nothing about?

For each scenario (clean, dev faults D1-D5, and the known faults F1-F8 as a second
test), it reports:

- which *known* tools fire (a D fault that fires none of them is truly unknown);
- whether ``profile_shift`` / ``error_slices`` fire and name the right place;
- for D faults, what the rule agent does with the reference profile: without an LLM
  it cannot write a repair, so the correct outcome is an escalation (with an incident
  report) and no harmful change.

    python -m shagent.cli profile          # build the reference from the clean data
    python -m shagent.cli bench-unknown
"""

from __future__ import annotations

import json
import time

from shagent import config
from shagent.agent.graph import run_agent
from shagent.agent.schemas import Budget
from shagent.agent.skills import SkillLibrary
from shagent.agent.trace import _plain
from shagent.agent.training import train_eval
from shagent.diagnostics import Context, run_all
from shagent.faults import inject
from shagent.generic.signals import error_slices, make_reference, profile_shift
from shagent.generic.view import build_view
from shagent.repairs import Version

REFERENCE_DIR = config.PROCESSED_DIR / "reference"

# name, code, params, where the fault is (view base columns, any one counts)
SCENARIOS = [
    ("clean", None, {}, []),
    ("D1 dark photos (usage=Sports)", "D1", {}, ["image", "usage"]),
    ("D2 stale default year 40%", "D2", {}, ["year"]),
    ("D3 truncated titles (gender=Women)", "D3", {}, ["text", "gender"]),
    ("D4 season re-coded 60%", "D4", {}, ["season"]),
    ("D5 label noise in season=Winter", "D5", {}, ["season", "label"]),
    ("F1 label noise 20%", "F1", {"rate": 0.2}, ["label"]),
    ("F2 corrupt images 25%", "F2", {"rate": 0.25}, ["image"]),
    ("F3 missing text 40%", "F3", {"modality": "text", "rate": 0.4}, ["text"]),
    ("F4 3 classes at 5%", "F4", {}, ["label"]),
    ("F5 val->train leak 10%", "F5", {}, ["image", "text"]),
    ("F6 drop 90% of women", "F6", {"kind": "subpopulation"}, ["gender"]),
    ("F6 colour cast 30%", "F6", {"kind": "colour_cast", "rate": 0.3}, ["image"]),
    ("F7 year as text", "F7", {"kind": "type", "column": "year"}, ["year"]),
    ("F8 leaked usage codes", "F8", {"kind": "tabular"}, ["usage"]),
    ("F8 watermark 6 classes", "F8", {"kind": "image"}, ["image"]),
]


# extra healthy models in the reference; never used as benchmark seeds
HEALTHY_SEEDS = (101, 102, 103, 104)


def build(ds, contract, classes, embed, seed: int = 42):
    emb = embed(ds)
    ctx = Context(ds, contract, classes, emb, seed=seed)
    run_all(ctx)
    trained = train_eval(Version(ds, contract), emb, classes, seed)
    ref = make_reference(
        ds,
        contract,
        classes,
        emb,
        trained,
        ctx._cache["label_suggestions"]["id"],
        seed=seed,
        healthy_runs=[train_eval(Version(ds, contract), emb, classes, s) for s in HEALTHY_SEEDS],
    )
    ref.save(REFERENCE_DIR)
    print(f"[profile] reference saved to {REFERENCE_DIR} (val F1 {trained.val_f1:.4f})")
    return ref


def run_unknown_bench(
    ds,
    contract,
    classes,
    embed,
    ref,
    seed: int = 42,
    agent: bool = True,
    only: list[str] | None = None,
) -> dict:
    rows = []
    for name, code, params, where in SCENARIOS:
        if only and code not in only and code is not None:
            continue
        t0 = time.time()
        broken = ds if code is None else inject(code, ds, contract, seed=seed, **params)[0]
        emb = embed(broken)
        ctx = Context(broken, contract, classes, emb, seed=seed)
        known = [f.diagnostic for f in run_all(ctx) if f.fired]
        view = build_view(broken, contract, set(ref.vocab))
        shift = profile_shift(view, ref, emb, seed)
        row = {
            "scenario": name,
            "fault": code,
            "known_fired": known,
            "shift": shift.fired,
            "shift_columns": shift.columns,
            "shift_summary": shift.summary,
        }
        t = train_eval(Version(broken, contract), emb, classes, seed)
        if t.crashed:
            row |= {"slices": None, "slice_columns": [], "slices_summary": t.crashed}
        else:
            sug = ctx._cache.get("label_suggestions")
            sl = error_slices(
                view,
                ref,
                emb,
                classes,
                t.val_ids,
                t.val_y,
                t.val_proba,
                None if sug is None else sug["id"],
            )
            row |= {"slices": sl.fired, "slice_columns": sl.columns, "slices_summary": sl.summary}
        found = set(row["shift_columns"]) | set(row["slice_columns"])
        row["generic_fired"] = bool(shift.fired or row["slices"])
        row["located"] = bool(set(where) & found) if where else None
        if agent and code and code.startswith("D"):
            r = run_agent(
                broken,
                contract,
                classes,
                embed,
                budget=Budget(max_steps=4),
                run_dir=config.ROOT / "runs" / "unknown" / code,
                seed=seed,
                reference=ref,
                skills=SkillLibrary(None),
            )
            row["agent"] = {
                "stop": r["stop_reason"],
                "kept": r["kept_actions"],
                "test_before": r["initial"]["test_macro_f1"],
                "test_after": r["final"]["test_macro_f1"],
                "incident": bool(r.get("incident")),
            }
        row["seconds"] = round(time.time() - t0, 1)
        print(
            f"[unknown] {name:36s} known={known} shift={shift.fired} "
            f"slices={row['slices']} located={row['located']}",
            flush=True,
        )
        rows.append(row)
    return {"seed": seed, "scenarios": rows}


def _yn(v) -> str:
    return "—" if v is None else ("yes" if v else "**no**")


def to_markdown(result: dict) -> str:
    out = [
        "# Unknown-fault bench: fault-agnostic detection",
        "",
        f"Seed {result['seed']}. The reference profile is the clean dataset and the model "
        "trained on it. *Known tools*: the eight fault-specific diagnostics. *Generic*: "
        "`profile_shift` (data vs reference) and `error_slices` (model behaviour vs "
        "reference, per slice). *Located*: a generic signal names the column/modality or "
        "slice where the fault is.",
        "",
        "| Scenario | Known tools that fire | profile_shift | error_slices | Located "
        "| Agent (rules, no LLM) |",
        "|---|---|---|---|---|---|",
    ]
    for r in result["scenarios"]:
        a = r.get("agent")
        agent = (
            "—"
            if not a
            else (
                f"{a['stop']}"
                + (", incident report" if a["incident"] else "")
                + (f", kept {', '.join(a['kept'])}" if a["kept"] else "")
            )
        )
        out.append(
            f"| {r['scenario']} | {', '.join(r['known_fired']) or 'none'} | "
            f"{_yn(r['shift'])} {', '.join(r['shift_columns'])} | "
            f"{_yn(r['slices'])} {', '.join(r['slice_columns'])} | {_yn(r['located'])} | "
            f"{agent} |"
        )
    out += ["", "## What the generic signals said", ""]
    for r in result["scenarios"]:
        out.append(
            f"- **{r['scenario']}**: shift: {r['shift_summary']}; slices: {r['slices_summary']}"
        )
    out.append("")
    return "\n".join(out)


def save(result: dict) -> None:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "unknown_bench.json").write_text(
        json.dumps(_plain(result), indent=2, default=str), encoding="utf-8"
    )
    (config.RESULTS_DIR / "unknown_bench.md").write_text(to_markdown(result), encoding="utf-8")
    print(f"[unknown] wrote {config.RESULTS_DIR / 'unknown_bench.md'}")
