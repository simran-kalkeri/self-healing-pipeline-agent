"""Tables and queries. SQLite by default, Postgres in Docker Compose.

The jobs table is also the queue: a worker claims a job with one conditional UPDATE, so two
workers can never get the same one, and there is no second system to keep in step.
"""

from __future__ import annotations

import hashlib
import secrets
import time
import uuid

import sqlalchemy as sa

meta = sa.MetaData()

users = sa.Table(
    "users", meta,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("name", sa.String(100), nullable=False, unique=True),
    sa.Column("key_hash", sa.String(64), nullable=False, unique=True),
    sa.Column("admin", sa.Boolean, nullable=False, default=False),
    sa.Column("created", sa.Float, nullable=False),
)  # fmt: skip
jobs = sa.Table(
    "jobs", meta,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("user_id", sa.String(32), nullable=False, index=True),
    sa.Column("kind", sa.String(16), nullable=False),  # heal | reference | batch
    sa.Column("status", sa.String(20), nullable=False, index=True),
    sa.Column("options", sa.JSON, nullable=False),
    sa.Column("proposal", sa.JSON),  # the contract: proposed, then confirmed
    sa.Column("details", sa.JSON),  # column profile and notes for the confirmation screen
    sa.Column("progress", sa.JSON),  # decision journal and code patch
    sa.Column("pending", sa.JSON),  # what the user is asked to approve
    sa.Column("result", sa.JSON),
    sa.Column("error", sa.Text),
    sa.Column("monitor_id", sa.String(32)),
    sa.Column("attempts", sa.Integer, nullable=False, default=0),
    sa.Column("worker", sa.String(64)),
    sa.Column("heartbeat", sa.Float),
    sa.Column("created", sa.Float, nullable=False),
    sa.Column("updated", sa.Float, nullable=False),
    sa.Column("seconds", sa.Float, nullable=False, default=0.0),  # worker time used
)  # fmt: skip
monitors = sa.Table(
    "monitors", meta,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("user_id", sa.String(32), nullable=False, index=True),
    sa.Column("name", sa.String(100), nullable=False),
    sa.Column("proposal", sa.JSON, nullable=False),
    sa.Column("job_id", sa.String(32), nullable=False),
    sa.Column("created", sa.Float, nullable=False),
)  # fmt: skip
audit = sa.Table(
    "audit", meta,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("at", sa.Float, nullable=False),
    sa.Column("user_id", sa.String(32)),  # null: the service itself
    sa.Column("job_id", sa.String(32), index=True),
    sa.Column("event", sa.String(40), nullable=False),
    sa.Column("detail", sa.JSON),
)  # fmt: skip

ACTIVE = ("created", "queued", "running", "waiting")
FINISHED = ("done", "failed", "cancelled")


def new_id() -> str:
    return uuid.uuid4().hex


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()  # keys are random, so no salt is needed


class Database:
    def __init__(self, url: str) -> None:
        kw = {"connect_args": {"timeout": 30}} if url.startswith("sqlite") else {}
        self.engine = sa.create_engine(url, pool_pre_ping=True, **kw)
        if url.startswith("sqlite"):

            @sa.event.listens_for(self.engine, "connect")
            def _wal(conn, _):  # readers do not block the worker's writes
                conn.execute("PRAGMA journal_mode=WAL")

        meta.create_all(self.engine, checkfirst=True)

    # generic -------------------------------------------------------------------------
    def _one(self, query) -> dict | None:
        with self.engine.connect() as c:
            row = c.execute(query).mappings().first()
        return dict(row) if row else None

    def _all(self, query) -> list[dict]:
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(query).mappings()]

    def _run(self, stmt) -> int:
        with self.engine.begin() as c:
            return c.execute(stmt).rowcount

    def ping(self) -> None:
        with self.engine.connect() as c:
            c.execute(sa.select(1))

    # users ---------------------------------------------------------------------------
    def add_user(self, name: str, admin: bool = False) -> str:
        """Returns the API key. Only its hash is stored, so it cannot be shown again."""
        key = "shk_" + secrets.token_urlsafe(32)
        self._run(users.insert().values(id=new_id(), name=name, key_hash=hash_key(key),
                                        admin=admin, created=time.time()))  # fmt: skip
        return key

    def user_by_key(self, key: str) -> dict | None:
        return self._one(sa.select(users).where(users.c.key_hash == hash_key(key)))

    def remove_user(self, name: str) -> bool:
        return self._run(users.delete().where(users.c.name == name)) == 1

    # jobs ----------------------------------------------------------------------------
    def add_job(self, job_id: str, user_id: str, kind: str, status: str, **values) -> None:
        now = time.time()
        self._run(jobs.insert().values(id=job_id, user_id=user_id, kind=kind, status=status,
                                       attempts=0, seconds=0.0, created=now, updated=now,
                                       **values))  # fmt: skip

    def job(self, job_id: str, user_id: str | None = None) -> dict | None:
        q = sa.select(jobs).where(jobs.c.id == job_id)
        return self._one(q if user_id is None else q.where(jobs.c.user_id == user_id))

    def jobs_of(self, user_id: str, limit: int = 50) -> list[dict]:
        cols = [jobs.c[k] for k in ("id", "kind", "status", "created", "updated", "error")]
        return self._all(sa.select(*cols).where(jobs.c.user_id == user_id)
                         .order_by(jobs.c.created.desc()).limit(limit))  # fmt: skip

    def active_jobs(self, user_id: str) -> int:
        q = sa.select(sa.func.count().label("n")).select_from(jobs)
        return self._one(q.where(jobs.c.user_id == user_id, jobs.c.status.in_(ACTIVE)))["n"]

    def move(self, job_id: str, frm: tuple[str, ...], to: str, **values) -> bool:
        """Change status only if it is still one of *frm* (compare and set)."""
        stmt = jobs.update().where(jobs.c.id == job_id, jobs.c.status.in_(frm))
        return self._run(stmt.values(status=to, updated=time.time(), **values)) == 1

    def update_job(self, job_id: str, owner: str, **values) -> bool:
        """Write from a worker, refused once the job was taken away from it."""
        stmt = jobs.update().where(jobs.c.id == job_id, jobs.c.worker == owner,
                                   jobs.c.status == "running")  # fmt: skip
        return self._run(stmt.values(updated=time.time(), **values)) == 1

    def release(self, job_id: str, worker: str) -> None:
        """A worker lets go of a job that was cancelled while it ran."""
        stmt = jobs.update().where(jobs.c.id == job_id, jobs.c.worker == worker)
        self._run(stmt.values(worker=None))

    def claim(self, worker: str) -> dict | None:
        while True:
            q = sa.select(jobs.c.id).where(jobs.c.status == "queued")
            row = self._one(q.order_by(jobs.c.updated).limit(1))
            if row is None:
                return None
            now = time.time()
            if self.move(row["id"], ("queued",), "running", worker=worker, heartbeat=now,
                         attempts=jobs.c.attempts + 1, pending=None):  # fmt: skip
                return self.job(row["id"])

    def requeue_stale(self, older_than: float, max_attempts: int) -> list[str]:
        """Jobs whose worker died go back to the queue, or fail after too many tries."""
        q = sa.select(jobs.c.id, jobs.c.attempts).where(
            jobs.c.status == "running", jobs.c.heartbeat < time.time() - older_than
        )
        moved = []
        for r in self._all(q):
            if r["attempts"] >= max_attempts:
                ok = self.move(r["id"], ("running",), "failed", worker=None,
                               error="the job stopped its worker several times")  # fmt: skip
            else:
                ok = self.move(r["id"], ("running",), "queued", worker=None)
            moved += [r["id"]] if ok else []
        return moved

    def expired(self, before: float) -> list[str]:
        q = sa.select(jobs.c.id).where(jobs.c.updated < before, jobs.c.status != "running")
        return [r["id"] for r in self._all(q)]

    def delete_job(self, job_id: str) -> None:
        self._run(jobs.delete().where(jobs.c.id == job_id))

    def counts(self) -> dict[str, int]:
        q = sa.select(jobs.c.status, sa.func.count().label("n")).group_by(jobs.c.status)
        return {r["status"]: r["n"] for r in self._all(q)}

    def usage(self) -> tuple[float, int]:
        """Worker seconds and LLM tokens of the jobs that still exist."""
        rows = self._all(sa.select(jobs.c.seconds, jobs.c.result))
        tokens = sum((r["result"] or {}).get("llm_tokens_total", 0) for r in rows)
        return sum(r["seconds"] for r in rows), int(tokens)

    # monitors and audit --------------------------------------------------------------
    def add_monitor(self, monitor_id: str, **values) -> None:
        self._run(monitors.insert().values(id=monitor_id, created=time.time(), **values))

    def monitor(self, monitor_id: str, user_id: str) -> dict | None:
        q = sa.select(monitors).where(monitors.c.id == monitor_id, monitors.c.user_id == user_id)
        return self._one(q)

    def monitors_of(self, user_id: str) -> list[dict]:
        return self._all(sa.select(monitors).where(monitors.c.user_id == user_id))

    def delete_monitor(self, monitor_id: str) -> None:
        self._run(monitors.delete().where(monitors.c.id == monitor_id))

    def log(self, event: str, job_id: str | None, user_id: str | None = None, **detail) -> None:
        self._run(audit.insert().values(at=time.time(), user_id=user_id, job_id=job_id,
                                        event=event, detail=detail))  # fmt: skip

    def audit_of(self, job_id: str) -> list[dict]:
        return self._all(sa.select(audit).where(audit.c.job_id == job_id).order_by(audit.c.id))
