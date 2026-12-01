"""Incident report for a human, written when the agent stops without fixing everything
(ESCALATED, NOTHING_LEFT, STAGNATION or a budget limit with open findings)."""

from __future__ import annotations


def incident_markdown(result: dict, report, investigations: list[dict]) -> str:
    open_ = [f for f in report.findings if f.fired and not f.handled]
    out = [
        "# Incident report",
        "",
        f"The agent stopped with **{result['stop_reason']}** after {result['steps']} "
        "repair steps and needs a human.",
        "",
    ]
    out += ["## What is still wrong", ""]
    for f in open_ or []:
        out.append(f"- **{f.diagnostic}** ({f.fault_hint}): {f.summary}")
    if not open_:
        out.append("- no open finding; the run stopped on a limit")
    shift = next((f for f in report.findings if f.diagnostic == "profile_shift"), None)
    if shift and shift.fired:
        out += ["", "## What changed vs the healthy reference", ""]
        for s in (
            shift.evidence.get("signals", [])[:8]
            if isinstance(shift.evidence.get("signals"), list)
            else []
        ):
            out.append(
                f"- {s['split']} `{s['column']}`: {s['metric']} {s['ref']} -> "
                f"{s['cur']} ({s.get('n_rows', 0)} rows)"
            )
    slices = next((f for f in report.findings if f.diagnostic == "error_slices"), None)
    if slices and slices.fired:
        out += ["", "## Where errors cluster", ""]
        for s in (
            slices.evidence.get("slices", [])[:6]
            if isinstance(slices.evidence.get("slices"), list)
            else []
        ):
            out.append(
                f"- {s['kind']} in `{s['slice']}`: {s['ref_rate']:.0%} -> "
                f"{s['rate']:.0%} (n={s['n']})"
            )
    out += ["", "## What the agent tried", ""]
    tried = [h for h in result["history"] if h["action"]]
    for h in tried:
        res = "kept" if h["success"] else ("rolled back" if h["rolled_back"] else "skipped")
        out.append(
            f"- step {h['step']}: {h['action']} on {h['target'] or '-'} -> {res}"
            + (f" ({'; '.join(h['changes'])})" if h["changes"] else "")
        )
    if not tried:
        out.append("- nothing (no known or generated repair applied)")
    if investigations:
        out += ["", "## Hypotheses", ""]
        for inv in investigations:
            verdict = {v.get("id"): v for v in inv.get("verdicts", [])}
            for h in inv.get("hypotheses", []):
                v = verdict.get(h.get("id"), {})
                mark = {True: "supported", False: "rejected"}.get(v.get("supported"), "untested")
                out.append(f"- {h.get('statement', '')} — **{mark}** {v.get('why', '')}")
            if inv.get("error"):
                out.append(f"- investigation error: {inv['error']}")
    out += ["", "The repaired version (if any) is kept; nothing above was applied silently.", ""]
    return "\n".join(out)
