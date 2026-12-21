"""Worker process: takes queued jobs and runs the agent.

python -m shagent.service.worker [--once]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from shagent.agent.journal import ApprovalNeeded
from shagent.generic.reference import Reference
from shagent.generic.signals import make_reference, profile_shift
from shagent.generic.view import build_view
from shagent.repairs import isolation
from shagent.service.db import Database
from shagent.service.settings import Settings
from shagent.uploads.build import ID, IMAGE, TEXT, _images, _text
from shagent.uploads.ingest import UploadError, read_table
from shagent.uploads.job import Options, PatchNeedsApproval, Progress, _find, load, run_job
from shagent.uploads.propose import Proposal

log = logging.getLogger("shagent.worker")
MIN_BATCH = 100


def clip_embed():
    """embed(ds, cache_dir). CLIP is loaded once, and only if something needs it."""
    from shagent.features.embed import ClipEmbedder, embed_items

    model = None

    def lazy(kind):
        def encode(batch):
            nonlocal model
            model = model or ClipEmbedder()
            return model.encode_images(batch) if kind == "image" else model.encode_texts(batch)

        return encode

    def embed(ds, cache_dir: Path):
        return embed_items(ds.items, ds.base_dir, lazy("image"), lazy("text"), cache_dir)

    return embed


def groq_llm(cache_dir: Path):
    """The configured LLM, or None (then the rules decide)."""
    from shagent.agent.llm import CachedLLM, GroqClient, PatientLLM

    try:
        return CachedLLM(PatientLLM(GroqClient(max_wait=120)), cache_dir)
    except RuntimeError:
        return None


class Worker:
    def __init__(self, settings: Settings, db: Database, embed=None, llm=groq_llm) -> None:
        self.s, self.db = settings, db
        self.embed, self.llm = embed or clip_embed(), llm
        self.name = f"{socket.gethostname()}-{os.getpid()}"

    def run_once(self) -> bool:
        """Take one job if there is one."""
        for job_id in self.db.requeue_stale(self.s.stale_seconds, self.s.max_attempts):
            self.db.log("worker_lost", job_id)
        job = self.db.claim(self.name)
        if job is None:
            return False
        started, stop = time.time(), threading.Event()
        beat = threading.Thread(target=self._heartbeat, args=(job["id"], stop), daemon=True)
        beat.start()
        try:
            kinds = {"heal": self._heal, "batch": self._batch, "reference": self._reference}
            update = kinds[job["kind"]](job)
        except UploadError as exc:  # the user can fix this
            update = {"status": "failed", "error": str(exc)}
        except Exception as exc:
            log.exception("job %s failed", job["id"])
            update = {"status": "failed", "error": f"internal error ({type(exc).__name__})"}
        finally:
            stop.set()
            beat.join()
        spent = time.time() - started
        kept = self.db.update_job(
            job["id"], self.name, seconds=job["seconds"] + spent, worker=None, **update
        )
        if kept:
            self.db.log("status", job["id"], status=update["status"], error=update.get("error"))
        else:  # cancelled while it ran
            self.db.release(job["id"], self.name)
        line = {
            "job": job["id"],
            "kind": job["kind"],
            "status": update["status"] if kept else "cancelled",
            "seconds": round(spent, 1),
        }
        log.info(json.dumps(line))
        return True

    def _heartbeat(self, job_id: str, stop: threading.Event) -> None:
        while not stop.wait(min(10.0, self.s.stale_seconds / 4)):
            try:
                self.db.update_job(job_id, self.name, heartbeat=time.time())
            except Exception:  # a short database outage must not kill the job
                log.warning("heartbeat for %s failed", job_id)

    # kinds -------------------------------------------------------------------------
    def _heal(self, job: dict) -> dict:
        folder = self.s.job_dir(job["id"])
        opts, progress = Options(**job["options"]), Progress(**(job["progress"] or {}))
        reference = None
        if job["monitor_id"]:
            reference = Reference.load(self.s.monitor_dir(job["monitor_id"]))

        def save(p: Progress) -> None:
            self.db.update_job(job["id"], self.name, progress=_json(vars(p)))

        try:
            result = run_job(
                folder,
                Proposal.model_validate(job["proposal"]),
                opts,
                progress,
                self.embed,
                llm=self.llm(folder / "data" / "cache" / "llm") if opts.use_llm else None,
                save=save,
                reference=reference,
                limits=self.s.limits,
            )
        except ApprovalNeeded as exc:
            d = exc.decision
            keys = ("diagnosis", "evidence", "action", "params", "target", "confidence", "source")
            pending = {"type": "repair", **{k: getattr(d, k) for k in keys}}
            return {"status": "waiting", "pending": _json(pending)}
        except PatchNeedsApproval:
            p = progress.code["patch"]
            pending = {
                "type": "code",
                "explanation": p["explanation"],
                "diff": p["diff"],
                "findings": p["before"]["findings"],
                "val_f1_before": p["before"]["val_f1"],
                "val_f1_after": p["after"]["val_f1"],
            }
            return {"status": "waiting", "pending": _json(pending)}
        for change in result["changelog"]:
            self.db.log("applied", job["id"], change=change, version=result["final"]["version"])
        return {"status": "done", "result": _json(result), "error": None}

    def _reference(self, job: dict) -> dict:
        """Profile an accepted dataset, so later batches can be compared with it."""
        source = self.s.job_dir(job["options"]["job_id"])
        built = load(source, Proposal.model_validate(job["proposal"]), self.s.limits)
        emb = self.embed(built.ds, source / "data" / "cache")
        ref = make_reference(built.ds, built.contract, built.classes, emb)
        ref.save(self.s.monitor_dir(job["monitor_id"]))
        return {"status": "done", "result": {"rows": len(built.ds.items)}}

    def _batch(self, job: dict) -> dict:
        """Compare a new batch with a monitor's reference profile; train nothing."""
        folder = self.s.job_dir(job["id"])
        proposal = Proposal.model_validate(job["proposal"])
        ref = Reference.load(self.s.monitor_dir(job["monitor_id"]))
        ds, contract, labelled = _batch_dataset(folder, proposal, self.s)
        view = build_view(ds, contract, set(ref.vocab))
        if not labelled:
            for cols in ref.profile.values():
                cols.pop("label", None)
            view = view.drop(columns=["label"])
        emb = self.embed(ds, folder / "data" / "cache")
        f = profile_shift(view, ref, emb, splits=("train",))
        result = {
            "changed": f.fired,
            "summary": f.summary,
            "columns": f.columns,
            "signals": f.evidence.get("signals", []),
            "rows": len(view),
            "flagged_rows": f.rows[:1000],
        }
        return {"status": "done", "result": _json(result)}

    def purge(self) -> None:
        """Delete uploads and results after the retention time."""
        for job_id in self.db.expired(time.time() - self.s.retention_days * 86400):
            shutil.rmtree(self.s.job_dir(job_id), ignore_errors=True)
            self.db.delete_job(job_id)
            self.db.log("expired", job_id)

    def loop(self, poll: float = 1.0) -> None:
        last_purge = 0.0
        while True:
            try:
                if time.time() - last_purge > 3600:
                    self.purge()
                    last_purge = time.time()
                if not self.run_once():
                    time.sleep(poll)
            except Exception:  # e.g. the database restarts
                log.exception("worker loop")
                time.sleep(5)


def _batch_dataset(folder: Path, p: Proposal, s: Settings):
    from shagent.data.contract import Contract
    from shagent.faults.base import Dataset

    table = _find(folder / "in", "table")
    df = read_table(table, table.name, s.limits)
    if len(df) < MIN_BATCH:
        raise UploadError(f"a batch needs at least {MIN_BATCH} rows, this one has {len(df)}")
    for c in (p.image_column, p.text_column):
        if c and c not in df.columns:
            raise UploadError(f"the batch has no column {c!r}")
    labelled = p.target in df.columns
    names = folder / "data" / "names.json"
    names = json.loads(names.read_text(encoding="utf-8")) if names.is_file() else None
    (folder / "data").mkdir(exist_ok=True)
    items = pd.DataFrame({ID: np.arange(len(df))})
    items[IMAGE] = _images(df, p, names, []).to_numpy()
    items[TEXT] = _text(df, p).to_numpy()
    for c in (*p.categorical, *p.numeric):  # a missing column is itself a change
        items[c] = df[c].to_numpy() if c in df.columns else np.nan
    items[p.target] = df[p.target].astype(str).to_numpy() if labelled else "?"
    splits = pd.DataFrame({ID: items[ID], "split": "train"})
    contract = Contract.model_validate(
        {
            "name": "batch",
            "id_column": ID,
            "target": {"column": p.target, "task": p.task},
            "modalities": {"image": {"column": IMAGE}, "text": {"column": TEXT}},
            "tabular": {"categorical": p.categorical, "numeric": p.numeric},
        }
    )
    return Dataset(items, splits, folder / "data", ID), contract, labelled


def _json(obj):
    from shagent.agent.trace import _plain

    text = json.dumps(_plain(obj), default=str)
    return json.loads(text, parse_constant=lambda _: None)  # NaN is not valid JSON


def configure_sandbox() -> str:
    """The service never runs untrusted code in a plain process unless told to."""
    if "SHAGENT_SANDBOX" not in os.environ:
        os.environ["SHAGENT_SANDBOX"] = "docker" if isolation.docker_ready() else "off"
    return isolation.mode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="run at most one job, then exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = Settings()
    settings.storage.mkdir(parents=True, exist_ok=True)
    log.info("sandbox: %s", configure_sandbox())
    worker = Worker(settings, Database(settings.db))
    if args.once:
        worker.run_once()
    else:
        worker.loop()


if __name__ == "__main__":
    main()
