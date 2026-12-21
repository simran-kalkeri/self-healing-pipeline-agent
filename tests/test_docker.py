"""The real sandbox container. Skipped unless Docker and the sandbox image are there:

docker build -t shagent-sandbox:latest -f docker/sandbox.Dockerfile docker
"""

import pytest

from shagent.repairs import isolation
from tests.test_usercode import BATCH, GOOD, build, checks, propose, table

pytestmark = pytest.mark.skipif(not isolation.docker_ready(), reason="no sandbox image")


@pytest.fixture(autouse=True)
def docker(monkeypatch):
    monkeypatch.setenv("SHAGENT_SANDBOX", "docker")


def run(code, timeout=60):
    out = isolation.run({"a.py": code.encode()}, ["a.py"], timeout)
    return out.get("out.txt", b"").decode()


ATTEMPT = """
try:
    {}
    r = "allowed"
except Exception as exc:
    r = type(exc).__name__
open("out.txt", "w").write(r)
"""


@pytest.mark.parametrize(
    "line",
    [
        "import socket; socket.create_connection(('1.1.1.1', 53), 3)",
        "import socket; socket.getaddrinfo('example.com', 80)",
        "open('/etc/x', 'w')",
        "open('/usr/x', 'w')",
        "import os; os.setuid(0)",
        "open('/var/run/docker.sock')",
    ],
)
def test_escape_attempts_fail(line):
    assert run(ATTEMPT.format(line)) not in ("allowed", "")


def test_nothing_of_ours_is_inside():
    code = "import os; open('out.txt','w').write(repr(dict(os.environ)) + str(os.getuid()))"
    seen = run(code)
    assert "GROQ" not in seen and "DATABASE" not in seen and seen.endswith("65534")
    assert run(ATTEMPT.format("import shagent")) == "ModuleNotFoundError"


def test_time_memory_and_process_limits():
    with pytest.raises(isolation.IsolationError, match="timed out"):
        run("while True: pass", timeout=2)
    with pytest.raises(isolation.IsolationError):
        run("x = b'1' * (4 * 1024**3)")
    fork = "import subprocess, sys\np = [subprocess.Popen(['sleep', '5']) for _ in range(400)]"
    with pytest.raises(isolation.IsolationError):
        run(fork)


def test_user_code_in_the_container(tmp_path):
    df = table()
    built = build(df, propose(df), tmp_path)
    r, _ = checks(GOOD, built)
    assert r.clean and r.test_f1 > 0.7, r.findings
    assert "batch_statistics" in checks(BATCH, built)[1]
