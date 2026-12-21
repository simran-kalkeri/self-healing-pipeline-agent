"""The Streamlit app renders every demo and the no-server message."""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app"
DEMOS = sorted(p.stem for p in (APP / "demo").glob("*.json"))


def test_app_renders(monkeypatch):
    monkeypatch.delenv("SHAGENT_API_URL", raising=False)
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception and len(DEMOS) == 8
    assert "no server behind it" in at.info[0].value
    for slug in DEMOS:
        at.selectbox[0].select(slug).run()
        assert not at.exception, slug
        assert at.metric[0].label == "Test macro-F1 before"


def test_your_data_tab(tmp_path, monkeypatch):
    """Confirm, approve, read the result and delete, against a real server."""
    pytest.importorskip("fastapi")
    import socket
    import threading
    import time

    import httpx
    import uvicorn

    from shagent.service.api import create_app
    from shagent.service.settings import Settings
    from shagent.service.worker import Worker
    from tests.test_service import broken, csv
    from tests.test_uploads import embed

    s = Settings(storage=tmp_path, database_url="")
    api = create_app(s)
    db = api.state.db
    key, worker = db.add_user("ann"), Worker(s, db, embed, llm=lambda _: None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(api, "127.0.0.1", port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    url = f"http://127.0.0.1:{port}"
    job = httpx.post(url + "/jobs", files=csv(broken()), headers={"X-API-Key": key}).json()["id"]
    monkeypatch.setenv("SHAGENT_API_URL", url)

    def click(at, label):
        next(b for b in at.button if b.label == label).click()

    try:
        at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
        at.text_input[0].set_value("shk_wrong").run()
        assert "401" in at.error[0].value
        at.text_input[0].set_value(key).run()
        click(at, "Open")
        at.run()
        assert any("read?" in h.value for h in at.subheader)
        options = {"contract": db.job(job)["proposal"], "max_steps": 2}
        httpx.post(f"{url}/jobs/{job}/start", json=options, headers={"X-API-Key": key})
        worker.run_once()
        at.run()
        assert any("approval" in h.value for h in at.subheader)
        assert {"Approve", "Reject"} <= {b.label for b in at.button}
        httpx.post(f"{url}/jobs/{job}/answer", json={"approved": True}, headers={"X-API-Key": key})
        while db.job(job)["status"] != "done":
            if db.job(job)["status"] == "waiting":
                path = f"{url}/jobs/{job}/answer"
                httpx.post(path, json={"approved": True}, headers={"X-API-Key": key})
            worker.run_once()
        at.run()
        assert not at.exception
        assert any("Self-healing report" in m.value for m in at.markdown)
        click(at, "Delete this job and its files")
        at.run()
        assert db.job(job) is None and not at.exception
    finally:
        server.should_exit = True


def test_demos_hold_no_dataset_rows():
    for slug in DEMOS:
        for e in json.loads((APP / "demo" / f"{slug}.json").read_text(encoding="utf-8"))["events"]:
            for h in e.get("hypotheses", []):
                if (h.get("test") or {}).get("tool") == "sample_rows":
                    assert isinstance(h["result"], str)
