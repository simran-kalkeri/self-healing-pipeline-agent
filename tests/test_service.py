"""The HTTP API, the queue and the worker (needs the ``service`` extra)."""

import dataclasses
import json
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
from fastapi.testclient import TestClient  # noqa: E402

from shagent.service.api import create_app  # noqa: E402
from shagent.service.db import Database  # noqa: E402
from shagent.service.settings import Settings  # noqa: E402
from shagent.service.worker import Worker  # noqa: E402
from shagent.uploads.ingest import Limits  # noqa: E402
from tests.test_uploads import embed, table  # noqa: E402


@pytest.fixture
def svc(tmp_path, monkeypatch):
    monkeypatch.setenv("SHAGENT_SANDBOX", "off")
    s = Settings(storage=tmp_path, database_url="", requests_per_minute=1000)
    app = create_app(s)
    db = app.state.db
    keys = {n: db.add_user(n, admin=n == "root") for n in ("ann", "bob", "root")}
    clients = {n: TestClient(app, headers={"X-API-Key": k}) for n, k in keys.items()}
    return s, db, clients, Worker(s, db, embed, llm=lambda _: None), app


def csv(df):
    return {"table": ("../../t.csv", df.to_csv(index=False).encode())}


def broken():
    df = table()
    df["amount"] = df["amount"].astype(str)
    df.loc[df.index[:40], "amount"] = "unknown"
    return df


def start(c, df=None, **opts):
    r = c.post("/jobs", files=csv(table() if df is None else df))
    assert r.status_code == 201, r.text
    j = r.json()
    r = c.post(f"/jobs/{j['id']}/start", json={"contract": j["proposal"], "max_steps": 2, **opts})
    assert r.status_code == 200, r.text
    return j["id"]


def finish(c, worker, job, approve=True):
    for _ in range(12):
        worker.run_once()
        j = c.get(f"/jobs/{job}").json()
        if j["status"] != "waiting":
            return j
        c.post(f"/jobs/{job}/answer", json={"approved": approve})
    raise AssertionError("never finished")


def test_auth_and_ownership(svc):
    s, db, c, w, app = svc
    anon, bob = TestClient(app), c["bob"]
    assert anon.get("/health").status_code == 200
    assert anon.get("/jobs").status_code == 401
    assert anon.post("/jobs", files=csv(table())).status_code == 401
    assert TestClient(app, headers={"X-API-Key": "shk_x"}).get("/jobs").status_code == 401
    job = start(c["ann"])
    for path in ("", "/events", "/artifacts", "/report", "/audit"):
        assert bob.get(f"/jobs/{job}{path}").status_code == 404
    assert bob.post(f"/jobs/{job}/cancel").status_code == 404
    assert bob.delete(f"/jobs/{job}").status_code == 404
    assert bob.get("/jobs").json() == []
    assert c["ann"].get("/metrics").status_code == 403
    assert "shagent_jobs" in c["root"].get("/metrics").text
    with db.engine.connect() as conn:  # keys are stored hashed only
        assert "shk_" not in str(conn.exec_driver_sql("select * from users").fetchall())


def test_job_from_upload_to_deletion(svc):
    s, db, c, w, app = svc
    ann = c["ann"]
    job = start(ann, mode="auto")
    assert ann.get(f"/jobs/{job}/artifacts").status_code == 404
    j = finish(ann, w, job)
    assert j["status"] == "done", j["error"]
    assert j["result"]["final"]["test_macro_f1"] > 0.6
    assert "progress" not in j and "worker" not in j
    assert ann.get(f"/jobs/{job}/artifacts").content[:2] == b"PK"
    assert "# Self-healing report" in ann.get(f"/jobs/{job}/report").text
    ev = ann.get(f"/jobs/{job}/events").text
    assert '"status": "done"' in ev and "event: trace" in ev
    log = {a["event"] for a in ann.get(f"/jobs/{job}/audit").json()}
    assert {"uploaded", "started", "status"} <= log
    assert ann.delete(f"/jobs/{job}").status_code == 204
    assert not s.job_dir(job).exists() and ann.get(f"/jobs/{job}").status_code == 404


def test_approval_round_trip(svc):
    s, db, c, w, app = svc
    ann, df = c["ann"], broken()
    job = start(ann, df)
    assert ann.post(f"/jobs/{job}/answer", json={"approved": True}).status_code == 409
    w.run_once()
    j = ann.get(f"/jobs/{job}").json()
    assert j["status"] == "waiting", j
    assert j["pending"]["action"] and j["pending"]["evidence"]
    assert finish(ann, w, job)["result"]["kept_actions"]
    assert "approved" in {a["event"] for a in ann.get(f"/jobs/{job}/audit").json()}
    j = finish(ann, w, start(ann, df), approve=False)
    assert j["status"] == "done" and not j["result"]["kept_actions"]


def test_bad_uploads_leave_nothing_behind(svc):
    s, db, c, w, app = svc
    ok = ("t.csv", b"a,b\n1,2")
    for files in (
        {"table": ("t.csv", b"")},
        {"table": ("t.exe", b"x")},
        {"table": ok, "images": ("i.zip", b"nope")},
        {"table": ok, "code": ("c.py", b"def f(:")},
    ):
        r = c["ann"].post("/jobs", files=files)
        assert r.status_code == 422 and r.json()["detail"]
    assert not list((s.storage / "jobs").iterdir()) and c["ann"].get("/jobs").json() == []


def test_contract_is_checked_on_start(svc):
    ann = svc[2]["ann"]
    j = ann.post("/jobs", files=csv(table())).json()
    bad = j["proposal"] | {"numeric": ["nope"]}
    assert ann.post(f"/jobs/{j['id']}/start", json={"contract": bad}).status_code == 422


def test_quota_size_and_rate_limits(svc):
    s, db, c, w, app = svc
    for _ in range(s.max_active_jobs):
        start(c["ann"])
    assert c["ann"].post("/jobs", files=csv(table())).status_code == 429
    small = Limits(table_bytes=10, zip_bytes=10, code_bytes=10)
    s = dataclasses.replace(s, requests_per_minute=3, limits=small)
    bob = TestClient(create_app(s, db), headers=c["bob"].headers)
    assert bob.post("/jobs", files=csv(table())).status_code == 422
    big = {"table": ("t.csv", b"x" * (1024**2 + 100))}
    assert bob.post("/jobs", files=big).status_code == 413
    bob.get("/jobs")
    assert bob.get("/jobs").status_code == 429


def test_claim_is_exclusive_and_dead_workers_are_replaced(svc):
    s, db, c, w, app = svc
    job = start(c["ann"], mode="auto")
    assert db.claim("w1")["id"] == job and db.claim("w2") is None
    assert not db.update_job(job, "w2", error="x")
    db.update_job(job, "w1", heartbeat=time.time() - 1000)
    assert finish(c["ann"], w, job)["status"] == "done"  # requeued, then run by w
    job = start(c["ann"], mode="auto")
    for _ in range(s.max_attempts):
        assert db.claim("w1")["id"] == job
        db.update_job(job, "w1", heartbeat=0)
        db.requeue_stale(s.stale_seconds, s.max_attempts)
    assert db.job(job)["status"] == "failed"


def test_cancel_while_running(svc):
    s, db, c, w, app = svc
    job, heal = start(c["ann"], mode="auto"), w._heal

    def cancelled(j):
        assert c["ann"].post(f"/jobs/{job}/cancel").status_code == 200
        return heal(j)

    w._heal = cancelled
    w.run_once()
    j = c["ann"].get(f"/jobs/{job}").json()
    assert j["status"] == "cancelled" and j["result"] is None
    assert c["ann"].delete(f"/jobs/{job}").status_code == 204


def test_internal_errors_do_not_leak(svc):
    s, db, c, w, app = svc
    job = start(c["ann"], mode="auto")

    def boom(_):
        raise RuntimeError("secret path")

    w._heal = boom
    w.run_once()
    j = c["ann"].get(f"/jobs/{job}").json()
    assert j["status"] == "failed" and "secret" not in json.dumps(j)


def test_monitor_flags_a_shifted_batch(svc):
    s, db, c, w, app = svc
    ann = c["ann"]
    job = start(ann, mode="auto")
    finish(ann, w, job)
    m = ann.post("/monitors", json={"job_id": job, "name": "m"}).json()
    assert finish(ann, w, m["job_id"])["status"] == "done"

    def batch(df):
        r = ann.post(f"/monitors/{m['id']}/batches", files=csv(df))
        assert r.status_code == 202, r.text
        return finish(ann, w, r.json()["id"])

    fresh = table(500, seed=9)
    j = batch(fresh)
    assert j["status"] == "done" and not j["result"]["changed"], j
    j = batch(fresh.drop(columns="label").assign(amount=lambda d: d["amount"] * 100))
    assert j["result"]["changed"] and "amount" in json.dumps(j["result"]), j
    assert "at least" in batch(fresh.head(10))["error"]
    assert c["bob"].delete(f"/monitors/{m['id']}").status_code == 404
    assert ann.delete(f"/monitors/{m['id']}").status_code == 204


def test_retention(svc):
    s, db, c, w, app = svc
    job = start(c["ann"], mode="auto")
    finish(c["ann"], w, job)
    w.purge()
    assert db.job(job)
    w.s = dataclasses.replace(s, retention_days=-1)
    w.purge()
    assert db.job(job) is None and not s.job_dir(job).exists()


def test_database_url_wins(tmp_path):
    url = f"sqlite:///{(tmp_path / 'x.db').as_posix()}"
    Database(Settings(storage=tmp_path, database_url=url).db).ping()
    assert (tmp_path / "x.db").exists()
