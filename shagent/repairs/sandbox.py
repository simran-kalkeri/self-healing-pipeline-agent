"""Run repair code written by the LLM, isolated from the agent process.

Two layers:

1. **Static check** (``check_code``): the code is parsed, never executed, and must
   only import from an allow-list (pandas, numpy, re, math, datetime, PIL), must not
   touch dunder attributes or call eval/exec/open/__import__ and friends, and must
   define exactly the expected function (``repair(df)`` or ``transform(img)``).
2. **Separate process** (``run_table`` / ``run_image``): the code runs in a fresh
   ``python -I`` subprocess with a time limit and restricted builtins; data goes in
   and out through files in a temporary folder.

The second layer is not real isolation. With ``SHAGENT_SANDBOX=docker`` the same runner
goes into a throwaway container instead (``isolation.py``); the service requires that.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from shagent.repairs import isolation

ALLOWED_MODULES = {
    "pandas",
    "numpy",
    "re",
    "math",
    "datetime",
    "PIL",
    "PIL.Image",
    "PIL.ImageOps",
    "PIL.ImageEnhance",
    "PIL.ImageFilter",
}
FORBIDDEN_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "input",
    "breakpoint",
    "exit",
    "quit",
    "help",
    "memoryview",
    "object",
    "type",
}
ENTRY = {"table": "repair", "image": "transform"}
TIMEOUT = 120

# Libraries re-export file, process and import helpers (np.load, pd.io.common.os, ...), so
# these names are refused as attributes, imported names and method-name strings.
DENIED_ATTRS = {
    # modules reachable through a library
    "os", "sys", "io", "subprocess", "shutil", "pathlib", "importlib", "builtins", "ctypes",
    "ctypeslib", "socket", "urllib", "pickle", "tempfile", "glob", "core", "common", "compat",
    "lib", "util", "testing", "f2py", "distutils",
    # file access and dynamic evaluation
    "open", "load", "loads", "loadtxt", "genfromtxt", "fromfile", "tofile", "memmap",
    "DataSource", "save", "savez", "savez_compressed", "savetxt", "dump", "dumps", "system",
    "popen", "remove", "unlink", "eval", "exec", "query", "ExcelFile", "ExcelWriter",
    "HDFStore",
    "to_csv", "to_parquet", "to_pickle", "to_json", "to_excel", "to_hdf", "to_sql", "to_feather",
    "to_orc", "to_stata", "to_xml", "to_html", "to_latex", "to_markdown", "to_clipboard",
    "to_gbq", "to_iceberg", "to_string",
}  # fmt: skip


def _denied(name: str) -> bool:
    return name in DENIED_ATTRS or name.startswith(("_", "read_"))


class SandboxError(Exception):
    pass


def check_code(code: str, kind: str) -> None:
    """Raise SandboxError if *code* is not acceptable."""
    if kind not in ENTRY:
        raise SandboxError(f"unknown repair kind {kind!r}")
    if len(code) > 6000:
        raise SandboxError("code too long")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxError(f"syntax error: {exc}") from exc
    funcs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            for n in names:
                if n not in ALLOWED_MODULES:
                    raise SandboxError(f"import of {n!r} is not allowed")
            if isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name == "*" or _denied(a.name):
                        raise SandboxError(f"import of {a.name!r} is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise SandboxError(f"use of {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute) and _denied(node.attr):
            raise SandboxError(f"access to {node.attr!r} is not allowed")
        elif (  # df.apply("to_csv", ...) calls a method by name
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith(("to_", "read_"))
            and _denied(node.value)
        ):
            raise SandboxError(f"access to {node.value!r} is not allowed")
        elif isinstance(node, ast.FunctionDef):
            funcs.append(node.name)
    for node in tree.body:
        if not isinstance(
            node, ast.Import | ast.ImportFrom | ast.FunctionDef | ast.Assign | ast.Expr
        ):
            raise SandboxError("only imports, constants and functions at the top level")
    if ENTRY[kind] not in funcs:
        raise SandboxError(f"code must define {ENTRY[kind]}()")


_RUNNER = r"""
import builtins, json, sys
import numpy as np, pandas as pd
from PIL import Image

SAFE = {k: getattr(builtins, k) for k in (
    "abs all any bool dict enumerate filter float frozenset int isinstance len list map "
    "max min print range repr reversed round set slice sorted str sum tuple zip "
    "ValueError KeyError TypeError Exception True False None".split())}
SAFE["__import__"] = __import__  # imports were checked statically before this runs

kind, workdir = sys.argv[1], sys.argv[2]
code = open(f"{workdir}/code.py", encoding="utf-8").read()
env = {"__builtins__": SAFE, "__name__": "generated"}
exec(compile(code, "generated_repair", "exec"), env)
if kind == "table":
    df = pd.read_parquet(f"{workdir}/in.parquet")
    out = env["repair"](df.copy())
    if not isinstance(out, pd.DataFrame):
        raise TypeError("repair() must return a DataFrame")
    out.to_parquet(f"{workdir}/out.parquet")
else:
    jobs = json.load(open(f"{workdir}/jobs.json"))
    for src, dst in jobs:
        with Image.open(src) as im:
            res = env["transform"](im.convert("RGB"))
        if not isinstance(res, Image.Image):
            raise TypeError("transform() must return a PIL image")
        res.convert("RGB").save(dst, quality=95)
"""


def _run(kind: str, workdir: Path, code: str, timeout: int) -> None:
    if isolation.mode() != "process":  # docker, or refused when no container is available
        _run_isolated(kind, workdir, code, timeout)
        return
    (workdir / "code.py").write_text(code, encoding="utf-8")
    (workdir / "runner.py").write_text(_RUNNER, encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(workdir / "runner.py"), kind, str(workdir)],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=workdir,
        )
    except subprocess.TimeoutExpired as exc:
        raise SandboxError(f"timed out after {timeout}s") from exc
    if proc.returncode != 0:
        raise SandboxError(
            "runtime error: " + proc.stderr.strip().splitlines()[-1][:300]
            if proc.stderr.strip()
            else "runtime error"
        )


def _run_isolated(kind: str, workdir: Path, code: str, timeout: int) -> None:
    """The same runner in a throwaway container. Images travel in and out as bytes."""
    files = {"code.py": code.encode(), "runner.py": _RUNNER.encode()}
    jobs = []
    if kind == "table":
        files["in.parquet"] = (workdir / "in.parquet").read_bytes()
    else:
        jobs = json.loads((workdir / "jobs.json").read_text(encoding="utf-8"))
        for i, (src, _) in enumerate(jobs):
            files[f"in_{i}"] = Path(src).read_bytes()
        files["jobs.json"] = json.dumps(
            [[f"in_{i}", f"out_{i}.jpg"] for i in range(len(jobs))]
        ).encode()
    try:
        out = isolation.run(files, ["runner.py", kind, "."], timeout)
    except isolation.IsolationError as exc:
        raise SandboxError(str(exc)) from exc
    names = ["out.parquet"] if kind == "table" else [f"out_{i}.jpg" for i in range(len(jobs))]
    if any(n not in out for n in names):
        raise SandboxError("the code produced no output")
    if kind == "table":
        (workdir / "out.parquet").write_bytes(out["out.parquet"])
    for i, (_, dst) in enumerate(jobs):
        Path(dst).write_bytes(out[f"out_{i}.jpg"])


def run_table(code: str, df: pd.DataFrame, timeout: int = TIMEOUT) -> pd.DataFrame:
    check_code(code, "table")
    with tempfile.TemporaryDirectory(prefix="shagent-sbx-") as tmp:
        work = Path(tmp)
        df.to_parquet(work / "in.parquet")
        _run("table", work, code, timeout)
        return pd.read_parquet(work / "out.parquet")


def run_image(code: str, jobs: list[tuple[Path, Path]], timeout: int = TIMEOUT) -> None:
    """Apply transform() to every (source, destination) image pair."""
    check_code(code, "image")
    with tempfile.TemporaryDirectory(prefix="shagent-sbx-") as tmp:
        work = Path(tmp)
        (work / "jobs.json").write_text(
            json.dumps([[str(a), str(b)] for a, b in jobs]), encoding="utf-8"
        )
        _run("image", work, code, timeout)
