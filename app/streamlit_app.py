"""Demo and front end.

streamlit run app/streamlit_app.py

"Watch a run" and "Benchmark" only read committed files, so they work anywhere.
"Your data" talks to the job API (SHAGENT_API_URL); without one it says so.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
API = os.environ.get("SHAGENT_API_URL", "").rstrip("/")
ICONS = {
    "contract_check": "📋 Check the data contract",
    "diagnose": "🔎 Diagnose",
    "train_eval": "🏋️ Train and score",
    "error_slices": "🧩 Look for weak groups",
    "record": "⚖️ Judge the last repair",
    "investigate": "🧪 Investigate",
    "decide": "🧠 Decide",
    "repair": "🔧 Repair",
    "final_report": "🏁 Final report",
}


STOPS = {
    "HEALTHY": "no open findings are left",
    "ESCALATED": "the agent handed the problem to a human",
    "MAX_STEPS": "the step budget ran out",
    "STAGNATION": "three repairs in a row did not help",
    "NOTHING_LEFT": "every repair it knows was tried",
}


def f1(x) -> str:
    return "crash" if x is None else f"{x:.3f}"


def show_scores(before, after) -> None:
    a, b = st.columns(2)
    a.metric("Test macro-F1 before", f1(before))
    delta = f"{after - before:+.3f}" if before is not None and after is not None else None
    b.metric("Test macro-F1 after", f1(after), delta)


def show_event(e: dict) -> None:
    if e["node"] == "validate" and not e["message"]:
        return
    st.markdown(f"**{ICONS.get(e['node'], e['node'])}** · step {e['step']}")
    if e["node"] == "decide" and e.get("decision"):
        d = e["decision"]
        st.write(d["diagnosis"])
        st.caption(f"Action: {d['action']} · decided by: {d['source']}")
        if d.get("evidence"):
            st.caption("Evidence: " + ", ".join(map(str, d["evidence"])))
    elif e["node"] == "diagnose" and e.get("findings"):
        fired = re.findall(r"'(\w+)'", e["message"])
        st.write("Found something: " + ", ".join(fired) if fired else "Nothing unusual.")
        with st.expander("What each tool said"):
            st.table(pd.Series(e["findings"], name="finding"))
    elif e["node"] == "investigate":
        for h in e.get("hypotheses", []):
            st.write("• " + str(h.get("statement", "")))
            if h.get("verdict"):
                st.caption(f"Verdict: {h['verdict']}")
    else:
        st.text(e["message"] or "ok")
    if e.get("code"):
        with st.expander("Generated repair code"):
            st.code(e["code"], language="python")


# watch a run ---------------------------------------------------------------------------
def replay_tab() -> None:
    st.write(
        "Recorded runs from the benchmark: a fault is planted in 37,390 fashion products, and "
        "the agent has to find it and fix it. Some of these runs fail."
    )
    demos = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((ROOT / "app" / "demo").glob("*.json"))
    }
    order = sorted(demos, key=lambda s: demos[s]["order"])
    slug = st.selectbox("Scenario", order, format_func=lambda s: demos[s]["title"])
    demo = demos[slug]
    live = st.toggle("Play step by step", value=False)
    if live and not st.button("Play"):
        return
    if not live:
        show_outcome(demo)
    st.subheader("What the agent did")
    for e in demo["events"]:
        show_event(e)
        if live:
            time.sleep(0.6)
    if live:
        show_outcome(demo)


def show_outcome(demo: dict) -> None:
    st.subheader("Outcome")
    show_scores(demo["before"], demo["after"])
    st.write(f"Stopped because: {STOPS.get(demo['stop'], demo['stop'])}.")
    for c in demo["changelog"] or ["nothing was changed"]:
        st.write("• Kept: " + c if demo["changelog"] else "• " + c)


# benchmark -----------------------------------------------------------------------------
def benchmark_tab() -> None:
    st.write(
        "22 scenarios × 4 policies × 3 seeds, scored on a test split the agent never sees. "
        "On test F1 the four policies cannot be told apart with this many runs."
    )
    st.image((ROOT / "results" / "bench_recovery.svg").read_text(encoding="utf-8"), width="stretch")
    text = (ROOT / "results" / "bench_table.md").read_text(encoding="utf-8")
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)\n?", "", text)  # the chart is already above
    st.markdown(re.sub(r"^# .*\n", "", text))


# your data -----------------------------------------------------------------------------
def call(method: str, path: str, key: str, **kw):
    """Returns the response, or None after showing the error."""
    try:
        r = httpx.request(method, API + path, headers={"X-API-Key": key}, timeout=300, **kw)
    except httpx.HTTPError as exc:
        st.error(f"The API cannot be reached ({type(exc).__name__}).")
        return None
    if r.is_error:
        try:
            detail = r.json()["detail"]
        except (ValueError, KeyError):
            detail = r.text[:300]
        st.error(f"{r.status_code}: {detail}")
        return None
    return r


def upload_form(key: str) -> None:
    with st.form("upload"):
        table = st.file_uploader("Table (CSV, TSV or Parquet)", ["csv", "tsv", "parquet"])
        images = st.file_uploader("Images (ZIP, optional)", ["zip"])
        holdout = st.file_uploader("Own test table (optional)", ["csv", "tsv", "parquet"])
        code = st.file_uploader("Training code: user_pipeline.py (optional)", ["py"])
        target = st.text_input("Label column (leave empty to guess)")
        if not st.form_submit_button("Upload") or table is None:
            return
    files = {"table": table, "images": images, "holdout": holdout, "code": code}
    files = {k: (f.name, f.getvalue()) for k, f in files.items() if f is not None}
    r = call("POST", "/jobs", key, files=files, data={"target": target} if target else {})
    if r is not None:
        st.session_state.job = r.json()["id"]
        st.rerun()


def confirm_form(job: dict, key: str) -> None:
    p, details = job["proposal"], job["details"]
    st.subheader("Is this how your data should be read?")
    for n in details["notes"]:
        st.warning(n)
    names = [c["column"] for c in details["columns"]]
    st.dataframe(
        pd.DataFrame(
            [
                {k: str(v) if isinstance(v, dict | list) else v for k, v in c.items()}
                for c in details["columns"]
            ]
        ),
        hide_index=True,
    )
    if p["excluded"]:
        st.write("Left out: " + "; ".join(f"`{c}` ({why})" for c, why in p["excluded"].items()))

    def pick(label, value):
        opts = [None, *names]
        return st.selectbox(label, opts, opts.index(value), format_func=lambda x: x or "(none)")

    with st.form("confirm"):
        target = pick("Label", p["target"])
        numeric = st.multiselect("Number columns", names, p["numeric"])
        categorical = st.multiselect("Category columns", names, p["categorical"])
        text = pick("Text column", p["text_column"])
        image = pick("Image file name column", p["image_column"])
        when = pick("Split by time on", p["time_column"])
        ask = "Ask me before every change"
        modes = {"approve": ask, "auto": "Repair on its own", "report": "Only report"}
        mode = st.radio("How should the agent work?", list(modes), format_func=modes.get)
        use_llm = st.checkbox(
            "Use the language model (sends column names, statistics and any code)"
        )
        share = st.checkbox("It may also see a few example rows")
        if not st.form_submit_button("Start"):
            return
    contract = p | {
        "target": target,
        "numeric": numeric,
        "categorical": categorical,
        "text_column": text,
        "image_column": image,
        "time_column": when,
    }
    body = {"contract": contract, "mode": mode, "use_llm": use_llm, "share_rows": share}
    if call("POST", f"/jobs/{job['id']}/start", key, json=body) is not None:
        st.rerun()


def question(job: dict, key: str) -> None:
    p = job["pending"]
    st.subheader("The agent asks for your approval")
    if p["type"] == "code":
        for f in p["findings"]:
            st.write("• " + f["summary"])
        st.write(p["explanation"])
        st.code(p["diff"], language="diff")
        st.caption(f"Validation F1 {f1(p['val_f1_before'])} → {f1(p['val_f1_after'])}")
    else:
        st.write(p["diagnosis"])
        st.write(f"Repair: **{p['action']}** {p['params'] or ''}")
        st.caption("Evidence: " + ", ".join(map(str, p["evidence"])))
    yes, no = st.columns(2)
    for col, label, value in ((yes, "Approve", True), (no, "Reject", False)):
        if col.button(label, width="stretch"):
            if call("POST", f"/jobs/{job['id']}/answer", key, json={"approved": value}):
                st.rerun()


def job_view(key: str) -> None:
    job_id = st.session_state.job
    r = call("GET", f"/jobs/{job_id}", key)
    if st.button("Back to all jobs"):
        del st.session_state.job
        st.rerun()
    if r is None:
        return
    job = r.json()
    status = job["status"]
    st.caption(f"Job {job_id[:8]} · {status}")
    if status == "created":
        confirm_form(job, key)
    elif status in ("queued", "running"):
        with st.status("Working…"):
            time.sleep(2)
        st.rerun()
    elif status == "waiting":
        question(job, key)
    elif status == "failed":
        st.error(job["error"])
    elif status == "done" and job["kind"] == "heal":
        res = job["result"]
        show_scores(res["initial"]["test_macro_f1"], res["final"]["test_macro_f1"])
        report = call("GET", f"/jobs/{job_id}/report", key)
        bundle = call("GET", f"/jobs/{job_id}/artifacts", key)
        if bundle is not None:
            st.download_button("Download everything (ZIP)", bundle.content, f"{job_id[:8]}.zip")
        if report is not None:
            st.markdown(report.text)
    elif status == "done":
        st.json(job["result"])
    if status in ("done", "failed", "cancelled"):
        if st.button("Delete this job and its files"):
            if call("DELETE", f"/jobs/{job_id}", key) is not None:
                del st.session_state.job
                st.rerun()
    elif st.button("Cancel"):
        call("POST", f"/jobs/{job_id}/cancel", key)
        st.rerun()


def data_tab() -> None:
    if not API:
        st.info(
            "This public demo has no server behind it. Run the service yourself with Docker "
            "Compose (see the README) to repair your own dataset."
        )
        return
    key = st.text_input("API key", type="password")
    if not key:
        return
    if "job" in st.session_state:
        job_view(key)
        return
    r = call("GET", "/jobs", key)
    if r is None:
        return
    for j in r.json():
        a, b = st.columns([4, 1])
        when = time.strftime("%d %b %H:%M", time.localtime(j["created"]))
        a.write(f"{j['id'][:8]} · {j['kind']} · {j['status']} · {when}")
        if b.button("Open", key=j["id"]):
            st.session_state.job = j["id"]
            st.rerun()
    upload_form(key)


st.set_page_config("Self-healing ML agent", "🩹")
st.title("Self-healing ML agent")
st.write("Finds out why a multimodal ML pipeline got worse, repairs it, and checks that it helped.")
watch, bench, own = st.tabs(["Watch a run", "Benchmark", "Your data"])
with watch:
    replay_tab()
with bench:
    benchmark_tab()
with own:
    data_tab()
