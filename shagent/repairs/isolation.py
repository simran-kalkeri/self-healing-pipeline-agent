"""Run untrusted code away from this process (BUILD_PLAN section 17).

``SHAGENT_SANDBOX`` picks how:

- ``docker``: a throwaway container per call. No network, read-only root, a size-limited
  scratch folder in memory, an unprivileged user, no capabilities, memory / CPU / process /
  time limits. Files go in and out as a tar stream, so no host folder is mounted.
- ``process`` (default for the CLI and the benchmark): a separate Python process with a
  time limit. This is *not* isolation. It is only for repair code that passed the
  allow-list in ``sandbox.py``, on your own machine.
- ``off``: refuse to run untrusted code. The service uses this when Docker is missing.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid

IMAGE = os.environ.get("SHAGENT_SANDBOX_IMAGE", "shagent-sandbox:latest")
MAX_OUTPUT = 512 * 1024 * 1024
MODES = ("process", "docker", "off")

# Reads a tar from stdin, runs argv in that folder, writes new files as a tar to stdout.
# The child's own stdout goes to stderr so prints cannot corrupt the stream.
BOOT = r"""
import io, os, subprocess, sys, tarfile
work, timeout, argv = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
os.chdir(work)
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as t:
    t.extractall(work, filter="data")
before = set(os.listdir(work))
try:
    rc = subprocess.run([sys.executable, "-I", *argv], stdin=subprocess.DEVNULL,
                        stdout=sys.stderr, timeout=timeout).returncode
except subprocess.TimeoutExpired:
    sys.stderr.write("TIMEOUT\n")
    rc = 124
if rc == 0:
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as t:
        for name in sorted(set(os.listdir(work)) - before):
            if os.path.isfile(name) and not os.path.islink(name):
                t.add(name)
sys.exit(rc)
"""


class IsolationError(Exception):
    pass


def mode() -> str:
    m = os.environ.get("SHAGENT_SANDBOX", "process").strip().lower()
    if m not in MODES:
        raise IsolationError(f"SHAGENT_SANDBOX must be one of {MODES}, got {m!r}")
    return m


def docker_ready() -> bool:
    """Is a Docker daemon reachable and the sandbox image present?"""
    if shutil.which("docker") is None:
        return False
    try:
        r = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


def docker_command(name: str, argv: list[str], timeout: float, memory: str = "2g") -> list[str]:
    return [
        "docker", "run", "--rm", "-i", "--name", name,
        "--network", "none",
        "--read-only",
        "--tmpfs", "/work:rw,noexec,nosuid,nodev,size=1g,mode=1777",
        "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=128m,mode=1777",
        "--user", "65534:65534",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--memory", memory, "--memory-swap", memory,
        "--cpus", "2",
        "--pids-limit", "128",
        "--env", "HOME=/tmp", "--env", "OMP_NUM_THREADS=2",
        IMAGE, "python", "-I", "-c", BOOT, "/work", str(timeout), *argv,
    ]  # fmt: skip


def run(files: dict[str, bytes], argv: list[str], timeout: float) -> dict[str, bytes]:
    """Run ``python argv`` next to *files*; return the files it created."""
    m = mode()
    if m == "off":
        raise IsolationError("no isolated sandbox is available, so untrusted code is not run")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o644
            t.addfile(info, io.BytesIO(data))
    tmp, name = None, f"shagent-sbx-{uuid.uuid4().hex[:12]}"
    if m == "docker":
        cmd = docker_command(name, argv, timeout)
    else:
        tmp = tempfile.TemporaryDirectory(prefix="shagent-iso-", ignore_cleanup_errors=True)
        cmd = [sys.executable, "-I", "-c", BOOT, tmp.name, str(timeout), *argv]
    try:
        # the grace period covers container start-up; the code itself has *timeout*
        p = subprocess.run(cmd, input=buf.getvalue(), capture_output=True, timeout=timeout + 60)
    except subprocess.TimeoutExpired as exc:
        if m == "docker":  # killing the client does not stop the container
            subprocess.run(["docker", "kill", name], capture_output=True)
        raise IsolationError(f"timed out after {timeout:.0f}s") from exc
    except OSError as exc:
        raise IsolationError(f"cannot start the sandbox: {exc}") from exc
    finally:
        if tmp is not None:
            tmp.cleanup()
    if p.returncode != 0:
        err = p.stderr.decode("utf-8", "replace").strip()
        if p.returncode == 124 and err.endswith("TIMEOUT"):
            raise IsolationError(f"timed out after {timeout:.0f}s")
        if p.returncode == 137:
            raise IsolationError("stopped: out of memory")
        raise IsolationError("runtime error: " + (err.splitlines()[-1][:300] if err else "?"))
    return _unpack(p.stdout)


def _unpack(data: bytes) -> dict[str, bytes]:
    """The stream comes from untrusted code: plain files only, flat names, size cap."""
    if len(data) > MAX_OUTPUT:
        raise IsolationError("the output is too large")
    out = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            for m in t:
                if m.isfile() and "/" not in m.name and "\\" not in m.name:
                    out[m.name] = t.extractfile(m).read()
    except tarfile.TarError as exc:
        raise IsolationError(f"unreadable output: {exc}") from exc
    return out
