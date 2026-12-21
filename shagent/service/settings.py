"""Service settings, all from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from shagent import config
from shagent.uploads.ingest import Limits


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    storage: Path = field(
        default_factory=lambda: Path(os.environ.get("SHAGENT_STORAGE", config.DATA_DIR / "service"))
    )
    database_url: str = field(default_factory=lambda: os.environ.get("DATABASE_URL", ""))
    max_active_jobs: int = field(default_factory=lambda: _int("SHAGENT_MAX_ACTIVE_JOBS", 3))
    requests_per_minute: int = field(default_factory=lambda: _int("SHAGENT_RATE_LIMIT", 120))
    retention_days: int = field(default_factory=lambda: _int("SHAGENT_RETENTION_DAYS", 7))
    stale_seconds: int = field(default_factory=lambda: _int("SHAGENT_STALE_SECONDS", 120))
    max_attempts: int = 3  # a job that kills its worker this often is marked failed
    limits: Limits = field(default_factory=Limits)

    @property
    def db(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.storage / 'service.db').as_posix()}"

    def job_dir(self, job_id: str) -> Path:
        return self.storage / "jobs" / job_id

    def monitor_dir(self, monitor_id: str) -> Path:
        return self.storage / "monitors" / monitor_id
