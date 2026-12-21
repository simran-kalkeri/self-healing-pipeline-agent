"""End-to-end check of a running service: python docker/smoke.py http://127.0.0.1:8000

Needs SHAGENT_API_KEY. Uploads a small table with a broken value in one column and a training
file that leaks batch statistics, approves the repairs, downloads the bundle and deletes the job.
"""

import io
import os
import sys
import time
import zipfile

import httpx
import numpy as np
import pandas as pd

CODE = """from sklearn.linear_model import LogisticRegression


def preprocess(df, fit, state):
    out = df[["age", "amount", "label"]].copy()
    out["amount"] = out["amount"].astype(str).replace("unknown", "0").astype(float)
    out["amount"] = (out["amount"] - out["amount"].mean()) / out["amount"].std()
    return out, state


def train(train_df, val_df, config):
    y = train_df["label"].map({c: i for i, c in enumerate(config["classes"])})
    return LogisticRegression(max_iter=500).fit(train_df[["age", "amount"]], y)


def predict(model, df):
    return model.predict_proba(df[["age", "amount"]])
"""


def main(url: str) -> None:
    api = httpx.Client(
        base_url=url, headers={"X-API-Key": os.environ["SHAGENT_API_KEY"]}, timeout=60
    )
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    df = pd.DataFrame(
        {
            "amount": (y * 2.0 + rng.normal(0, 0.6, 600)).round(4).astype(str),
            "age": rng.integers(18, 80, 600),
            "label": np.array(["low", "mid", "high"])[y],
        }
    )
    df.loc[:29, "amount"] = "unknown"
    files = {
        "table": ("t.csv", df.to_csv(index=False).encode()),
        "code": ("user_pipeline.py", CODE.encode()),
    }
    r = api.post("/jobs", files=files)
    assert r.status_code == 201, r.text
    job, contract = r.json()["id"], r.json()["proposal"]
    assert api.post(f"/jobs/{job}/start", json={"contract": contract}).status_code == 200
    asked, deadline = [], time.time() + 240
    while time.time() < deadline:
        j = api.get(f"/jobs/{job}").json()
        if j["status"] == "waiting":
            asked.append(j["pending"].get("action", "code patch"))
            api.post(f"/jobs/{job}/answer", json={"approved": True}).raise_for_status()
        elif j["status"] in ("done", "failed"):
            break
        time.sleep(1)
    assert j["status"] == "done", j["error"] or j["status"]
    res = j["result"]
    found = {f["check"] for f in res["code"]["before"]["findings"]}
    assert "batch_statistics" in found, res["code"]["before"]  # so the user code really ran
    assert asked and res["kept_actions"], (asked, res["kept_actions"])
    with zipfile.ZipFile(io.BytesIO(api.get(f"/jobs/{job}/artifacts").content)) as z:
        assert "report.md" in z.namelist() and "repaired.csv" in z.namelist()
    assert "event: trace" in api.get(f"/jobs/{job}/events").text
    assert api.delete(f"/jobs/{job}").status_code == 204
    print(f"ok: approved {asked}, test F1 {res['final']['test_macro_f1']:.3f}, code: {found}")


if __name__ == "__main__":
    main(sys.argv[1])
