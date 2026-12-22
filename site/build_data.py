"""Write site/js/runs.js from the committed benchmark runs, so the page shows no typed-in results.

python site/build_data.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shagent.benchmark import load_raw, pooled, summarize  # noqa: E402

# scenario -> (what flows in the broken pipe, what happened, in plain words), in page order
FAULTS = {
    "F2 corrupt images 25%": ("photos", "A quarter of the photos are ruined."),
    "F3 missing image 30%": ("photos", "Three in ten photos are missing."),
    "F6 colour cast 30% (train)": ("photos", "Three in ten photos have the wrong tint."),
    "F8 watermark 6 classes": ("photos", "Six kinds of clothes have a stamp in the corner."),
    "U3 RGB/BGR swap 30%": ("photos", "Red and blue are swapped in three in ten photos."),
    "F3 missing text 40%": ("titles", "Four in ten titles are missing."),
    "U4 one class's titles in Spanish": ("titles", "One kind of clothes has Spanish titles."),
    "U8 placeholder titles 30%": ("titles", "Three in ten titles are only filler text."),
    "F7 column renamed": ("table", "A column has a new name, and training crashes."),
    "F7 usage all null": ("table", "A whole column is empty."),
    "F7 year as text": ("table", "The years are stored as words, not numbers."),
    "F8 leaked usage codes": ("table", "A column gives the right answer away."),
    "F6 drop 90% of women (train)": ("table", "Nine in ten women's items are gone."),
    "F5 val->train leak 10%": ("table", "Items kept for checking were copied into training."),
    "U1 year in two digits 50%": ("table", "Half of the years have only two digits."),
    "U2 baseColour/season swapped 50%": ("table", "Colour and season are swapped in half."),
    "U7 year offset +5 50%": ("table", "Half of the years are five too high."),
    "F1 label noise 20%": ("answers", "One in five answers is wrong."),
    "F4 3 classes at 5%": ("answers", "Three kinds of clothes have almost no examples left."),
    "U5 conflicting duplicates 10%": ("answers", "Some items appear twice with different answers."),
    "U6 shifted class ids 30%": ("answers", "Three in ten answers slipped to the next kind."),
}  # fmt: skip
HERO = {
    "table": "f7-column-renamed",
    "photos": "f8-watermark-6-classes",
    "answers": "f1-label-noise-20",
    "titles": "u4-one-class-s-titles-in-spanish",
}


def build() -> str:
    rows = load_raw()
    summ = summarize(rows)
    faults = []
    for name, (pipe, words) in FAULTS.items():
        s = summ[(name, "rules")]
        runs = [r for r in rows if r["scenario"] == name and r["policy"] == "rules"]
        faults.append(
            {
                "pipe": pipe,
                "words": words,
                "secret": s["group"] == "unseen",
                "found": sum(bool(r["detection"]["located"]) for r in runs),
                "runs": len(runs),
                "restored": s["restored"],
                "back": None if s["recovery"] is None else round(100 * s["recovery"]),
            }
        )
    hero = {}
    for pipe, slug in HERO.items():
        d = json.loads((ROOT / "app" / "demo" / f"{slug}.json").read_text(encoding="utf-8"))
        hero[pipe] = {"before": d["before"], "after": d["after"], "stop": d["stop"]}
    healthy = json.loads((ROOT / "app" / "demo" / "clean.json").read_text(encoding="utf-8"))
    data = {
        "healthy": healthy["before"],
        "hero": hero,
        "faults": faults,
        "back": {g: round(100 * pooled(rows, g, "rules")["recovery"]) for g in ("seen", "unseen")},
    }
    return (
        "// Written by site/build_data.py from results/bench/raw and app/demo. Do not edit.\n"
        "export default " + json.dumps(data, indent=1) + "\n"
    )


if __name__ == "__main__":
    (ROOT / "site" / "js" / "runs.js").write_text(build(), encoding="utf-8", newline="\n")
