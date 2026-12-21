"""Condense benchmark traces into app/demo/*.json for the replay tab.

python app/build_demo.py runs/bench_server/llm/42

Keeps messages, statistics and decisions. Example rows are dropped: no dataset content is
committed to this repository.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# picked to show successes, failures and doing nothing, not only the best runs
SCENARIOS = {
    "f7-column-renamed": "A column is renamed and training crashes",
    "f8-watermark-6-classes": "A watermark gives six classes away",
    "f4-3-classes-at-5": "Three classes lose 95% of their rows",
    "f1-label-noise-20": "20% of the training labels are wrong",
    "u6-shifted-class-ids-30": "Unseen fault: 30% of class ids are shifted",
    "u4-one-class-s-titles-in-spanish": "Unseen fault: one class's titles are in Spanish",
    "u2-basecolour-season-swapped-50": "Unseen fault: two columns are swapped in half the rows",
    "clean": "Nothing is wrong",
}


def slim(e: dict) -> dict:
    out = {k: e[k] for k in ("node", "step", "message", "t")}
    if e["node"] == "decide":
        d = e["decision"]
        keys = ("diagnosis", "evidence", "action", "params", "target", "confidence", "source")
        out["decision"] = {k: d.get(k) for k in keys}
    elif e["node"] == "diagnose":
        out["findings"] = {n: s for n, s in e["findings"].items() if s and s != "ok"}
    elif e["node"] == "investigate":
        out["hypotheses"] = []
        for h in e["hypotheses"]:
            h, test = dict(h), h.get("test") or {}
            if test.get("tool") == "sample_rows":
                h["result"] = "(example rows are not published)"
            out["hypotheses"].append(h)
    elif e["node"] == "repair":
        r = e.get("result") or {}
        out["changes"] = r.get("changes", [])
        out["code"] = (r.get("skill") or {}).get("code")
    return out


def main(src: Path) -> None:
    out = ROOT / "app" / "demo"
    out.mkdir(exist_ok=True)
    for order, (slug, title) in enumerate(SCENARIOS.items()):
        lines = (src / slug / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines if line.strip()]
        r = events[-1]["result"]
        demo = {
            "title": title,
            "order": order,
            "policy": r["policy"],
            "stop": r["stop_reason"],
            "before": r["initial"]["test_macro_f1"],
            "after": r["final"]["test_macro_f1"],
            "changelog": r["changelog"],
            "events": [slim(e) for e in events],
        }
        text = json.dumps(demo, ensure_ascii=False, indent=1)
        (out / f"{slug}.json").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
