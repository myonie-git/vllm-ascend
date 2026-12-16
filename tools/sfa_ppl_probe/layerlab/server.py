"""Own one local foreground service at a time. Never stop unrelated processes."""

import json
import os
import signal
import socket
import subprocess
import time
from contextlib import contextmanager

from .policy import ALL, LI8, layer_route
from .ppl import fetch
from .runtime import SFA, command, digest, server_env, stage, write_json


def check_audit(run, case, tp):
    sha = digest((run / "runtime/vllm_ascend" / SFA).read_bytes())
    for rank in range(tp):
        audit = json.loads((run / "audit" / f"bound-{rank}.json").read_text())
        rows = audit["layers"]
        if (
            audit["rank"] != rank
            or audit["profile"] != case["name"]
            or audit["step"] != "bound"
            or audit["sfa_sha"] != sha
            or [r["layer"] for r in rows] != list(ALL)
            or any(r["sfa"] != layer_route(case["name"], r["layer"]) for r in rows)
            or [r["layer"] for r in rows if r["li"] == "int8"] != list(LI8)
        ):
            raise ValueError(f"Rank {rank} audit mismatch")


def wait_ready(proc, run, args, case, model):
    deadline = time.monotonic() + args.start_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited ({proc.returncode}): see {run}/server.log")
        try:
            response = fetch(args.port, "models", timeout=5)
        except (OSError, ValueError):
            time.sleep(2)
            continue
        if model not in [m["id"] for m in response["data"]]:
            raise RuntimeError(f"Unexpected model on port {args.port}")
        check_audit(run, case, args.tp)
        print(f"READY {model} | ranks checked: {args.tp} | http://127.0.0.1:{args.port}/v1", flush=True)
        return
    raise TimeoutError(f"Server not ready; see {run}/server.log")


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=45)
    for _ in range(15):
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(1)
    raise RuntimeError(f"Service group {proc.pid} has not exited. Check the devices before continuing.")


@contextmanager
def serving(args, run, case, environment):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
    source, overrides, _ = environment
    runtime = stage(source, overrides, case, run)
    cmd = command(args.model, case, args.port, args.graph, args.max_len, args.tp, args.chunk)
    write_json(run / "command.json", cmd)
    with (run / "server.log").open("x") as log:
        print(f"Starting {case['name']}: {run}/server.log", flush=True)
        proc = subprocess.Popen(
            cmd,
            env=server_env(runtime, run),
            cwd=runtime,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            model = "glm51-" + case["name"]
            wait_ready(proc, run, args, case, model)
            yield model, proc
        finally:
            stop(proc)
