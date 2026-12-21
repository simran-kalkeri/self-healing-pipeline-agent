"""One upload from files to a downloadable bundle.

``job_dir`` layout: ``in/`` (uploaded files), ``data/`` (unpacked images, repairs, caches),
``run/`` (trace and reports), ``bundle.zip``. Deleting the folder deletes every trace of it.

A job can stop for the user twice: on each repair (approve mode) and on a code patch
(always). ``Progress`` holds what is needed to carry on; see ``shagent/agent/journal.py``.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from shagent.agent.graph import Agent, to_markdown
from shagent.agent.journal import Journal, Mode
from shagent.agent.policy import LLMPolicy, RulePolicy
from shagent.agent.schemas import Budget
from shagent.agent.trace import Tracer, _plain
from shagent.generic.reference import Reference
from shagent.uploads.build import ID, Built, build
from shagent.uploads.ingest import Limits, UploadError, extract_images, read_table
from shagent.uploads.propose import Proposal, profile, propose
from shagent.uploads.usercode import CodeReport, Patch, check_source, propose_patch, run_code


class PatchNeedsApproval(Exception):  # noqa: N818 - control flow, not an error
    pass


@dataclass
class Progress:
    """Everything that must survive a pause or a crash (stored with the job)."""

    journal: list[dict] = field(default_factory=list)
    code: dict | None = None  # {"report", "patch", "why_none", "approved", "tokens"}


@dataclass
class Options:
    mode: Mode = "approve"
    use_llm: bool = False
    share_rows: bool = False  # may a few scrubbed example rows be sent to the LLM?
    max_steps: int = 6
    max_tokens: int = 60_000


def _find(folder: Path, stem: str) -> Path | None:
    return next((p for p in sorted(folder.glob(f"{stem}.*")) if p.is_file()), None)


def inspect(job_dir: Path, target: str | None = None, limits: Limits = Limits()):  # noqa: B008
    """Read the upload and propose a contract. Returns (Proposal, column profile, notes)."""
    inp = job_dir / "in"
    table = _find(inp, "table")
    if table is None:
        raise UploadError("no table was uploaded")
    df = read_table(table, table.name, limits)
    if target and target not in df.columns:
        raise UploadError(f"the table has no column {target!r}")
    notes, has_images = [], False
    if (inp / "images.zip").is_file():
        names, notes = extract_images(inp / "images.zip", job_dir / "data" / "images", limits)
        (job_dir / "data" / "names.json").write_text(json.dumps(names), encoding="utf-8")
        has_images = True
    if (holdout := _find(inp, "holdout")) is not None:
        read_table(holdout, holdout.name, limits)
    if (inp / "user_pipeline.py").is_file():
        check_source((inp / "user_pipeline.py").read_bytes(), limits)
    return propose(df, target, has_images), profile(df), notes


def load(job_dir: Path, proposal: Proposal, limits: Limits = Limits()) -> Built:  # noqa: B008
    inp, data = job_dir / "in", job_dir / "data"
    data.mkdir(exist_ok=True)
    table, holdout = _find(inp, "table"), _find(inp, "holdout")
    names = data / "names.json"
    return build(
        read_table(table, table.name, limits),
        proposal,
        data,
        json.loads(names.read_text(encoding="utf-8")) if names.is_file() else None,
        read_table(holdout, holdout.name, limits) if holdout else None,
        limits,
    )


def run_job(
    job_dir: Path,
    proposal: Proposal,
    options: Options,
    progress: Progress,
    embed: Callable,  # embed(ds, cache_dir) -> {"image": ..., "text": ...}
    llm=None,
    save: Callable[[Progress], None] = lambda p: None,
    reference: Reference | None = None,
    limits: Limits = Limits(),  # noqa: B008
    seed: int = 42,
) -> dict:
    """Raises ApprovalNeeded / PatchNeedsApproval when the user has to decide."""
    built = load(job_dir, proposal, limits)
    ds, contract, classes = built.ds, built.contract, built.classes
    llm = llm if options.use_llm else None

    code_path = job_dir / "in" / "user_pipeline.py"
    code = check_source(code_path.read_bytes(), limits) if code_path.is_file() else None
    if code is not None:
        if progress.code is None:
            progress.code = _check_code(code, ds, contract, classes, llm, options)
            save(progress)
        if progress.code["patch"] and progress.code["approved"] is None:
            raise PatchNeedsApproval

    def save_journal(entries):
        progress.journal = entries
        save(progress)

    agent = Agent(
        classes,
        lambda d: embed(d, job_dir / "data" / "cache"),
        LLMPolicy(llm) if llm is not None else RulePolicy(),
        Budget(max_steps=options.max_steps, max_tokens=options.max_tokens),
        seed,
        Tracer(job_dir / "run", echo=False),
        reference=reference,
        journal=Journal(options.mode, progress.journal, save_journal),
        share_rows=options.share_rows,
    )
    result = agent.run(ds, contract) | {"notes": built.notes, "test_ids_sha256": built.test_hash}
    version, trained = agent.final
    if set(version.ds.ids_in("test")) != set(ds.ids_in("test")):
        raise RuntimeError("the locked test split changed")  # must never happen

    if code is not None:
        result["code"] = _finish_code(code, progress.code, ds, version, classes)
    result["llm_tokens_total"] = result["budget"]["tokens"] + (progress.code or {}).get("tokens", 0)
    agent.tracer.write("report.json", json.dumps(_plain(result), indent=2, default=str))
    agent.tracer.write("report.md", report_markdown(result, options, proposal))
    _bundle(job_dir, ds, version, trained, classes, progress, proposal)
    return json.loads(json.dumps(_plain(result), default=str))


def _check_code(code, ds, contract, classes, llm, options: Options) -> dict:
    report = run_code(code, ds, contract, classes)
    patch, why, tokens = None, "", 0
    if not report.clean:
        why = "no LLM is enabled for this job, so no fix was proposed"
        if llm is not None and options.mode != "report":
            patch, why, tokens = propose_patch(llm, code, report, ds, contract, classes)
    return {
        "report": report.model_dump(),
        "patch": patch.model_dump() if patch else None,
        "why_none": why,
        "approved": None,
        "tokens": tokens,
    }


def _finish_code(code: str, state: dict, ds, version, classes) -> dict:
    """The user's own pipeline on the repaired data (with the patch, if accepted)."""
    patch = Patch.model_validate(state["patch"]) if state["patch"] else None
    accepted = patch is not None and state["approved"] is True
    before = CodeReport.model_validate(state["report"])
    final = run_code(patch.code if accepted else code, version.ds, version.contract, classes)
    return {
        "before": before.model_dump(),
        "after": final.model_dump(),
        "patch_accepted": accepted if patch else None,
        "explanation": patch.explanation if patch else "",
        "why_no_patch": state["why_none"],
    }


# outputs -------------------------------------------------------------------------------
def changes(before, after) -> pd.DataFrame:
    """Cell-level difference between the uploaded and the repaired rows."""
    a, b = before.items.set_index(ID), after.items.set_index(ID)
    gone = a.index.difference(b.index)
    rows = [pd.DataFrame({"row_id": gone, "column": "(row)", "before": "present",
                          "after": "removed"})]  # fmt: skip
    a = a.loc[b.index]
    for c in a.columns.difference(["dup_group"]):
        if c not in b.columns:
            continue
        x, y = a[c].astype(object), b[c].astype(object)
        diff = (x.astype(str) != y.astype(str)) & ~(x.isna() & y.isna())
        cells = {"row_id": b.index[diff], "column": c, "before": x[diff], "after": y[diff]}
        rows.append(pd.DataFrame(cells))
    return pd.concat(rows, ignore_index=True)


def _csv_safe(df: pd.DataFrame) -> str:
    """Text cells that a spreadsheet would run as a formula are quoted."""
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].map(
                lambda v: "'" + v if isinstance(v, str) and v[:1] in ("=", "@", "+", "-") else v
            )
    return out.to_csv(index=False)


def _bundle(job_dir, ds, version, trained, classes, progress: Progress, proposal) -> None:
    run = job_dir / "run"
    items = version.ds.items.drop(columns=["dup_group"], errors="ignore")
    items = items.assign(split=version.ds.split_of().to_numpy())
    items = items.dropna(axis=1, how="all")
    tmp = job_dir / "bundle.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("repaired.csv", _csv_safe(items))
        z.writestr("repaired.parquet", items.to_parquet(index=False))  # exact values
        z.writestr("changes.csv", _csv_safe(changes(ds, version.ds)))
        z.writestr("contract.json", version.contract.model_dump_json(indent=2))
        z.writestr("proposal.json", proposal.model_dump_json(indent=2))
        if version.sample_weights is not None:
            w = version.sample_weights.rename("weight").rename_axis("row_id").reset_index()
            z.writestr("sample_weights.csv", w.to_csv(index=False))
        for name in ("report.md", "report.json", "trace.jsonl", "incident.md"):
            if (run / name).is_file():
                z.write(run / name, name)
        if "image_path" in items:  # only images that a repair rewrote; the rest are yours
            for rel in items["image_path"].dropna():
                if not rel.startswith("images/") and (ds.base_dir / rel).is_file():
                    z.write(ds.base_dir / rel, rel)
        if progress.code and progress.code["patch"]:
            z.writestr("user_pipeline.diff", progress.code["patch"]["diff"])
            if progress.code["approved"]:
                z.writestr("user_pipeline.py", progress.code["patch"]["code"])
        _add_model(z, trained, version, classes)
    tmp.replace(job_dir / "bundle.zip")


def _add_model(z: zipfile.ZipFile, trained, version, classes) -> None:
    model = trained.model
    if model is None:
        return
    meta = {"classes": classes, "config": version.config.model_dump()}
    if getattr(model, "net", None) is not None:
        import io

        import torch

        buf = io.BytesIO()
        torch.save(model.net.state_dict(), buf)  # weights only: loads with weights_only=True
        z.writestr("model/fusion_mlp.pt", buf.getvalue())
        meta["input_dims"] = {m: int(b.shape[1]) for m, b in trained.test[0].items()}
    elif getattr(model, "clf", None) is not None:
        z.writestr("model/lightgbm.txt", model.clf.booster_.model_to_string())
    z.writestr("model/model.json", json.dumps(meta, indent=2))


def report_markdown(r: dict, options: Options, proposal: Proposal) -> str:
    out = [to_markdown(r, "Self-healing report").rstrip(), "", "## About your data", ""]
    out += [f"- {n}" for n in r["notes"]] or ["- nothing unusual while reading the files"]
    out += [f"- column `{c}` was not used: {why}" for c, why in proposal.excluded.items()]
    c = r.get("code")
    if c:
        b, a = c["before"], c["after"]
        out += ["", "## Your training code", ""]
        out += [f"- found: {f['summary']}" for f in b["findings"]] or ["- no problem found"]
        if c["patch_accepted"] is True:
            out.append(f"- fix accepted (`user_pipeline.diff`): {c['explanation']}")
        elif c["patch_accepted"] is False:
            out.append("- the proposed fix was rejected, your file is unchanged")
        elif c["why_no_patch"]:
            out.append(f"- {c['why_no_patch']}")
        out += [
            "",
            "| Your pipeline | Val macro-F1 | Test macro-F1 |",
            "|---|---|---|",
            f"| before (uploaded data and code) | {_n(b['val_f1'])} | {_n(b['test_f1'])} |",
            f"| after | {_n(a['val_f1'])} | {_n(a['test_f1'])} |",
        ]
        if any(f["check"] != "crash" for f in b["findings"]):
            out += ["", "The score before the fix is inflated if the code leaked information."]
    sent = "nothing was sent to a language model"
    if options.use_llm:
        sent = "column names, statistics" + (
            ", your training file" if c else ""
        ) + (" and a few example rows (emails and phone numbers removed)" if options.share_rows
             else ", but no example rows")  # fmt: skip
        sent = f"sent to the language model: {sent}"
    out += [
        "",
        "## Limits of this report",
        "",
        "- Uploads have no ground truth: the agent can show that a score changed, not that it "
        "found every problem.",
        "- The test split was locked before the first step and scored once, at the end.",
        f"- Privacy: {sent}.",
        "",
    ]
    return "\n".join(out)


def _n(x) -> str:
    return "—" if x is None else f"{x:.4f}"
