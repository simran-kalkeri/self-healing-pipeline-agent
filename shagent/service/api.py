"""HTTP API.

uvicorn --factory shagent.service.api:create_app

Every route except /health and the docs needs an ``X-API-Key`` header, checked *before* the
request body is read. Users only ever see their own jobs; another user's id answers 404.
"""

import asyncio
import json
import shutil
import time
from collections import defaultdict
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from shagent import __version__
from shagent.service.db import FINISHED, Database, new_id
from shagent.service.settings import Settings
from shagent.uploads.build import check_proposal
from shagent.uploads.ingest import UploadError
from shagent.uploads.job import inspect
from shagent.uploads.propose import Proposal

TABLE_EXT = (".csv", ".tsv", ".parquet")
PUBLIC = ("/health", "/docs", "/openapi.json")


class Confirm(BaseModel):
    """The user's confirmation: the (edited) contract and how the job may run."""

    contract: Proposal
    mode: Literal["auto", "approve", "report"] = "approve"
    use_llm: bool = False
    share_rows: bool = False
    max_steps: int = Field(6, ge=1, le=12)


class Answer(BaseModel):
    approved: bool


class NewMonitor(BaseModel):
    job_id: str
    name: str = Field(min_length=1, max_length=100)


class RateLimiter:
    """Requests per user and minute, per API process."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute, self.window, self.hits = per_minute, 0, defaultdict(int)

    def allow(self, key: str) -> bool:
        window = int(time.time() // 60)
        if window != self.window:
            self.window, self.hits = window, defaultdict(int)
        self.hits[key] += 1
        return self.hits[key] <= self.per_minute


def create_app(settings: Settings | None = None, db: Database | None = None) -> FastAPI:
    s = settings or Settings()
    s.storage.mkdir(parents=True, exist_ok=True)
    db = db or Database(s.db)
    limiter = RateLimiter(s.requests_per_minute)
    max_body = 2 * s.limits.table_bytes + s.limits.zip_bytes + s.limits.code_bytes + 1024**2
    app = FastAPI(title="Self-healing ML agent", version=__version__)
    app.state.db, app.state.settings = db, s

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.path in PUBLIC:
            return await call_next(request)
        key = request.headers.get("x-api-key", "")
        user = await run_in_threadpool(db.user_by_key, key) if key else None
        if user is None:
            return JSONResponse({"detail": "missing or unknown API key"}, 401)
        if not limiter.allow(user["id"]):
            return JSONResponse({"detail": "too many requests"}, 429, {"Retry-After": "60"})
        if "transfer-encoding" in request.headers:
            return JSONResponse({"detail": "Content-Length is required"}, 411)
        length = request.headers.get("content-length", "0")
        if not length.isdigit() or int(length) > max_body:
            return JSONResponse({"detail": "the upload is too large"}, 413)
        request.state.user = user
        return await call_next(request)

    @app.exception_handler(UploadError)
    async def upload_error(_request, exc: UploadError):
        return JSONResponse({"detail": str(exc)}, 422)

    def own_job(request: Request, job_id: str) -> dict:
        job = db.job(job_id, request.state.user["id"])
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    def own_monitor(request: Request, monitor_id: str) -> dict:
        m = db.monitor(monitor_id, request.state.user["id"])
        if m is None:
            raise HTTPException(404, "no such monitor")
        return m

    def receive(user: dict, files: dict[str, UploadFile | None]) -> str:
        """Store the uploaded files under names we choose, in a new job folder."""
        if db.active_jobs(user["id"]) >= s.max_active_jobs:
            raise HTTPException(429, f"you already have {s.max_active_jobs} unfinished jobs")
        job_id = new_id()
        folder = s.job_dir(job_id) / "in"
        folder.mkdir(parents=True)
        caps = {"images": s.limits.zip_bytes, "code": s.limits.code_bytes}
        try:
            for role, f in files.items():
                if f is None or not f.filename:
                    continue
                name = {"images": "images.zip", "code": "user_pipeline.py"}.get(role)
                if name is None:
                    ext = "." + f.filename.rsplit(".", 1)[-1].lower()
                    if ext not in TABLE_EXT:
                        raise UploadError(f"{role}: only {', '.join(TABLE_EXT)} are supported")
                    name = role + ext
                cap, size = caps.get(role, s.limits.table_bytes), 0
                with open(folder / name, "wb") as out:
                    while chunk := f.file.read(1024 * 1024):
                        size += len(chunk)
                        if size > cap:
                            raise UploadError(f"{role} is too large (limit {cap / 1e6:.0f} MB)")
                        out.write(chunk)
        except BaseException:
            shutil.rmtree(s.job_dir(job_id), ignore_errors=True)
            raise
        return job_id

    # service ---------------------------------------------------------------------------
    @app.get("/health")
    def health():
        try:
            db.ping()
        except Exception as exc:
            raise HTTPException(503, "database unreachable") from exc
        return {"status": "ok", "version": __version__}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics(request: Request):
        if not request.state.user["admin"]:
            raise HTTPException(403, "admin key needed")
        lines = ["# TYPE shagent_jobs gauge"]
        lines += [f'shagent_jobs{{status="{k}"}} {n}' for k, n in sorted(db.counts().items())]
        seconds, tokens = db.usage()
        lines += ["# TYPE shagent_worker_seconds gauge", f"shagent_worker_seconds {seconds:.1f}"]
        lines += ["# TYPE shagent_llm_tokens gauge", f"shagent_llm_tokens {tokens}"]
        return "\n".join(lines) + "\n"

    # jobs ------------------------------------------------------------------------------
    @app.post("/jobs", status_code=201)
    def create_job(
        request: Request,
        table: Annotated[UploadFile, File()],
        images: Annotated[UploadFile | None, File()] = None,
        holdout: Annotated[UploadFile | None, File()] = None,
        code: Annotated[UploadFile | None, File()] = None,
        target: Annotated[str | None, Form()] = None,
        monitor_id: Annotated[str | None, Form()] = None,
    ):
        """Upload. Nothing runs yet: the answer is a proposed contract to confirm."""
        user = request.state.user
        monitor = own_monitor(request, monitor_id) if monitor_id else None
        files = {"table": table, "images": images, "holdout": holdout, "code": code}
        job_id = receive(user, files)
        try:
            proposal, columns, notes = inspect(s.job_dir(job_id), target or None, s.limits)
            if monitor:
                proposal = Proposal.model_validate(monitor["proposal"])
        except BaseException:
            shutil.rmtree(s.job_dir(job_id), ignore_errors=True)
            raise
        details = {"columns": columns, "notes": notes}
        db.add_job(
            job_id,
            user["id"],
            "heal",
            "created",
            options={},
            monitor_id=monitor_id or None,
            proposal=proposal.model_dump(),
            details=details,
        )
        db.log("uploaded", job_id, user["id"])
        return {"id": job_id, "status": "created", "proposal": proposal, **details}

    @app.post("/jobs/{job_id}/start")
    def start(request: Request, job_id: str, body: Confirm):
        """Confirm the contract. Only now does the job run."""
        job = own_job(request, job_id)
        if job["status"] != "created":
            raise HTTPException(409, f"the job is {job['status']}")
        check_proposal(body.contract, [c["column"] for c in job["details"]["columns"]])
        options = body.model_dump(exclude={"contract"})
        contract = body.contract.model_dump()
        if not db.move(job_id, ("created",), "queued", options=options, proposal=contract):
            raise HTTPException(409, "the job was already started")
        db.log("started", job_id, request.state.user["id"], **options)
        return {"id": job_id, "status": "queued"}

    @app.get("/jobs")
    def list_jobs(request: Request):
        return db.jobs_of(request.state.user["id"])

    @app.get("/jobs/{job_id}")
    def get_job(request: Request, job_id: str):
        job = own_job(request, job_id)
        hidden = ("user_id", "worker", "heartbeat", "progress")
        return {k: v for k, v in job.items() if k not in hidden}

    @app.post("/jobs/{job_id}/answer")
    def answer(request: Request, job_id: str, body: Answer):
        """Approve or reject the repair or code patch the job is waiting on."""
        job = own_job(request, job_id)
        if job["status"] != "waiting":
            raise HTTPException(409, "the job is not waiting for an answer")
        progress, pending = job["progress"], job["pending"]
        if pending["type"] == "code":
            progress["code"]["approved"] = body.approved
        else:
            progress["journal"][-1]["approved"] = body.approved
        # attempts counts crashes in a row, so an answered question starts it again
        if not db.move(job_id, ("waiting",), "queued", progress=progress, pending=None, attempts=0):
            raise HTTPException(409, "the job was already answered")
        db.log(
            "approved" if body.approved else "rejected",
            job_id,
            request.state.user["id"],
            what=pending.get("action", "code patch"),
            diagnosis=pending.get("diagnosis"),
        )
        return {"id": job_id, "status": "queued"}

    @app.post("/jobs/{job_id}/cancel")
    def cancel(request: Request, job_id: str):
        job = own_job(request, job_id)
        if not db.move(job_id, ("created", "queued", "running", "waiting"), "cancelled"):
            raise HTTPException(409, f"the job is {job['status']}")
        db.log("cancelled", job_id, request.state.user["id"])
        return {"id": job_id, "status": "cancelled"}

    @app.delete("/jobs/{job_id}", status_code=204)
    def delete(request: Request, job_id: str):
        """Delete the uploaded files, the results and the job itself."""
        job = own_job(request, job_id)
        if job["status"] not in FINISHED:
            raise HTTPException(409, "cancel the job first")
        if job["worker"] and time.time() - (job["heartbeat"] or 0) < s.stale_seconds:
            raise HTTPException(409, "the worker is still stopping, try again in a moment")
        shutil.rmtree(s.job_dir(job_id), ignore_errors=True)
        db.delete_job(job_id)
        db.log("deleted", job_id, request.state.user["id"])

    @app.get("/jobs/{job_id}/audit")
    def audit(request: Request, job_id: str):
        own_job(request, job_id)
        return db.audit_of(job_id)

    @app.get("/jobs/{job_id}/report", response_class=PlainTextResponse)
    def report(request: Request, job_id: str):
        path = s.job_dir(own_job(request, job_id)["id"]) / "run" / "report.md"
        if not path.is_file():
            raise HTTPException(404, "there is no report yet")
        return path.read_text(encoding="utf-8")

    @app.get("/jobs/{job_id}/artifacts")
    def artifacts(request: Request, job_id: str):
        path = s.job_dir(own_job(request, job_id)["id"]) / "bundle.zip"
        if not path.is_file():
            raise HTTPException(404, "there are no artifacts yet")
        return FileResponse(path, media_type="application/zip", filename=f"{job_id[:8]}.zip")

    @app.get("/jobs/{job_id}/events")
    def events(request: Request, job_id: str, after: int = 0):
        """Live trace as server-sent events. Reconnect with ?after=<last id>."""
        own_job(request, job_id)
        path = s.job_dir(job_id) / "run" / "trace.jsonl"

        async def stream():
            sent, last = max(after, 0), None
            while not await request.is_disconnected():
                job = await run_in_threadpool(db.job, job_id)
                status = job["status"] if job else "deleted"
                if status != last:
                    yield f"event: status\ndata: {json.dumps({'status': status})}\n\n"
                    last = status
                lines = await run_in_threadpool(_lines, path)
                for i, line in enumerate(lines[sent:], start=sent + 1):
                    yield f"id: {i}\nevent: trace\ndata: {line}\n\n"
                sent = max(sent, len(lines))  # a resumed job rewrites the same lines
                if status not in ("queued", "running"):
                    return
                await asyncio.sleep(0.5)

        return StreamingResponse(stream(), media_type="text/event-stream")

    # monitoring ------------------------------------------------------------------------
    @app.post("/monitors", status_code=202)
    def add_monitor(request: Request, body: NewMonitor):
        """Use a finished job's uploaded data as the healthy reference for later batches."""
        job, user = own_job(request, body.job_id), request.state.user
        if job["kind"] != "heal" or job["status"] != "done":
            raise HTTPException(409, "the job has to be finished first")
        monitor_id, ref_job = new_id(), new_id()
        db.add_monitor(
            monitor_id,
            user_id=user["id"],
            name=body.name,
            job_id=job["id"],
            proposal=job["proposal"],
        )
        s.job_dir(ref_job).mkdir(parents=True)
        db.add_job(
            ref_job,
            user["id"],
            "reference",
            "queued",
            options={"job_id": job["id"]},
            proposal=job["proposal"],
            monitor_id=monitor_id,
        )
        db.log("monitor", job["id"], user["id"], monitor=monitor_id, name=body.name)
        return {"id": monitor_id, "job_id": ref_job}

    @app.get("/monitors")
    def list_monitors(request: Request):
        return db.monitors_of(request.state.user["id"])

    @app.post("/monitors/{monitor_id}/batches", status_code=202)
    def add_batch(
        request: Request,
        monitor_id: str,
        table: Annotated[UploadFile, File()],
        images: Annotated[UploadFile | None, File()] = None,
    ):
        """Compare a new batch with the reference; the job result says what changed."""
        m, user = own_monitor(request, monitor_id), request.state.user
        if not (s.monitor_dir(monitor_id) / "reference.json").is_file():
            raise HTTPException(409, "the reference profile is not ready yet")
        job_id = receive(user, {"table": table, "images": images})
        try:
            inspect(s.job_dir(job_id), None, s.limits)
        except BaseException:
            shutil.rmtree(s.job_dir(job_id), ignore_errors=True)
            raise
        db.add_job(
            job_id,
            user["id"],
            "batch",
            "queued",
            options={},
            proposal=m["proposal"],
            monitor_id=monitor_id,
        )
        return {"id": job_id, "status": "queued"}

    @app.delete("/monitors/{monitor_id}", status_code=204)
    def delete_monitor(request: Request, monitor_id: str):
        own_monitor(request, monitor_id)
        shutil.rmtree(s.monitor_dir(monitor_id), ignore_errors=True)
        db.delete_monitor(monitor_id)

    return app


def _lines(path) -> list[str]:
    """Complete lines only: the worker may be in the middle of writing the last one."""
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    return text[: text.rfind("\n") + 1].splitlines()
