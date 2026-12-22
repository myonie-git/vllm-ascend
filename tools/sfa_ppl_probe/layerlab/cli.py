"""Offline GLM-5.1 SFA quantization diagnostic."""

import argparse
import gzip
import json
import signal
import time
from datetime import datetime
from pathlib import Path

from . import dawn, day, dynamic, factor, joint, ppl, probe, runtime, share, split, weekend
from .policy import (
    DAWN,
    DAY,
    DYNAMIC,
    FACTOR,
    JOINT,
    JOINT_SHARE,
    PROBES,
    PROFILES,
    TOKEN_POLICIES,
    WEEKEND,
    make_case,
    token_plan,
)
from .server import serving

QUEUES = (DAWN, DAY, *DYNAMIC, *FACTOR, WEEKEND, JOINT_SHARE)


def joint_finished(root):
    return all((root / stage / stage / "done.json").is_file() for stage in JOINT if stage != "joint-smoke")


def queue_ready(args):
    """Wait before touching the runtime. The preceding service writes its marker after stop()."""
    if args.wait_joint:
        print("Waiting for all four joint-night services to finish (no devices reserved).", flush=True)
        while time.time() < args.split_until and not joint_finished(args.after_joint):
            time.sleep(30)
    return time.time() < args.split_until


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor").add_argument("--model", required=True, type=Path)
    sub.add_parser("report").add_argument("--out", required=True, type=Path)
    server = argparse.ArgumentParser(add_help=False)
    server.add_argument("--out", required=True, type=Path)
    server.add_argument("--model", required=True, type=Path)
    server.add_argument("--chunk", type=int, choices=[1024, 2048], default=1024)
    server.add_argument("--max-len", type=int, default=202752)
    server.add_argument("--port", type=int, default=18081)
    server.add_argument("--start-timeout", type=int, default=2400)
    server.add_argument("--graph", action="store_true")
    server.set_defaults(tp=16)
    serve = sub.add_parser("serve", parents=[server])
    serve.add_argument("--profile", choices=[p for p in PROFILES if p not in TOKEN_POLICIES + PROBES], required=True)
    for name in ("check", "run"):
        parser = sub.add_parser(name, parents=[server] if name == "run" else [])
        if name == "check":
            parser.add_argument("--model", type=Path)
            parser.add_argument("--prior-out", type=Path, help="New directory for the CPU-only dynamic reanalysis")
        parser.add_argument("--agent-data", type=Path, help="Local visible turns for fixed-target queues")
        parser.add_argument("--dynamic-run", type=Path, help="Read-only root of the completed joint-dynamic queue")
        parser.add_argument("--factor-run", type=Path, help="Read-only root of the completed joint-factor queue")
        parser.add_argument("--weekend-run", type=Path, help="Read-only Joint-Weekend root, completed through share")
        parser.add_argument(
            "--reprobe-missing", action="store_true", help="Allow missing history rankings to be regenerated locally"
        )
        parser.add_argument("--data", type=Path, required=True)
        parser.add_argument("--suite", choices=["quick", "wiki", "paired", "windows", *PROBES], default="quick")
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, help="quick: fake only; wiki/paired: bf16 fake real")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--repeats", type=int, help="quick: 2 in one service; wiki/paired: 1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--split-until", type=float, help="Unix time to stop before the next diagnostic sample")
    parser.add_argument("--until", type=datetime.fromisoformat, help="End time with UTC offset, reserve 30 min")
    parser.add_argument("--after-joint", type=Path, help="Require all four joint-night completions")
    parser.add_argument("--wait-joint", action="store_true", help="Wait for joint-night markers until the soft stop")
    args = p.parse_args()
    if args.cmd in ("check", "run"):
        if args.suite == DAWN and not args.model:
            p.error("joint-dawn needs --model for the fixed prefix tokenizer")
        if args.suite == WEEKEND:
            if not args.factor_run or args.reprobe_missing or (args.cmd == "check" and args.prior_out):
                p.error("joint-weekend requires --factor-run; no --reprobe-missing or --prior-out")
        elif args.factor_run:
            p.error("--factor-run is only for joint-weekend")
        if args.suite == JOINT_SHARE:
            if not args.weekend_run or args.reprobe_missing or (args.cmd == "check" and args.prior_out):
                p.error("joint-share requires --weekend-run; no --reprobe-missing or --prior-out")
        elif args.weekend_run:
            p.error("--weekend-run is only for joint-share")
        if args.suite in (*FACTOR, WEEKEND, JOINT_SHARE):
            if not args.dynamic_run or (args.cmd == "run" and args.chunk != 1024):
                p.error(f"{args.suite} needs --dynamic-run and chunk 1024")
        elif args.dynamic_run or args.reprobe_missing or (args.cmd == "check" and args.prior_out):
            p.error("Use --dynamic-run and --reprobe-missing only with joint-factor suites")
        if args.suite in QUEUES and args.suite != DAWN and not args.agent_data:
            p.error(f"{args.suite} needs --agent-data from the preceding run")
        if args.suite not in QUEUES and (args.agent_data or (args.cmd == "run" and args.until)):
            p.error("Use --agent-data and --until only with a fixed-target queue")
    if args.cmd == "run":
        if args.suite != DAWN and (args.after_joint or args.wait_joint):
            p.error("Use --after-joint and --wait-joint only with joint-dawn")
        if args.suite in QUEUES:
            if args.suite in (WEEKEND, JOINT_SHARE) and args.until is None and args.split_until is None:
                args.split_until = float("inf")
            elif args.split_until is not None or not args.until or args.until.utcoffset() is None:
                p.error("Use --until with an explicit timezone for the queue")
            else:
                args.split_until = args.until.timestamp() - 30 * 60
            if args.wait_joint and (not args.after_joint or not (args.after_joint / "joint-night.json").is_file()):
                p.error("--wait-joint needs --after-joint pointing to a started joint-night root")
            if args.after_joint:
                if args.out.resolve().is_relative_to(args.after_joint.resolve()):
                    p.error("Use a new output root outside joint-night")
                if not args.wait_joint and not joint_finished(args.after_joint):
                    p.error("Previous joint-night is incomplete")
        if args.suite in PROBES or set(args.profiles or ()).intersection(PROBES):
            if (
                args.suite not in PROBES
                or args.profiles not in (None, [args.suite])
                or (args.suite not in JOINT and args.repeats not in (None, 1))
                or args.graph
            ):
                p.error("Use a separate eager probe with matching suite/profile; probe and split require one repeat")
            args.profiles = [args.suite]
        quick = args.suite == "quick"
        if args.profiles is None:
            args.profiles = ["fake"] if quick else ["bf16", "fake", "real"]
        if args.repeats is None:
            args.repeats = 2 if quick else 1
    return args


def on_term(number, frame):
    raise SystemExit(128 + number)


def main():
    """Freeze and validate inputs before admission; mark a run complete only after clean service shutdown."""
    args = arguments()
    if args.cmd == "report":
        return ppl.report(args.out)
    rows = []
    if args.cmd in ("check", "run"):
        if args.suite == JOINT_SHARE:
            rows, args.prior, args.share_audit, args.share_groups = share.prepare(args)
        elif args.suite == WEEKEND:
            rows, args.prior, args.weekend_check = weekend.prepare(args)
        elif args.suite in FACTOR:
            rows = dynamic.population(args)
            args.prior = factor.prepare(rows, args)
        elif args.suite in DYNAMIC:
            rows = dynamic.samples(args)
        elif args.suite in (DAWN, DAY):
            rows = (day if args.suite == DAY else dawn).samples(args)
        elif args.suite in JOINT:
            rows = joint.samples(args.data, args.suite)
        elif args.suite in PROBES:
            rows = (probe if args.suite == "probe" else split).samples(args.data)
        else:
            rows = ppl.select(args.data, args.suite)
        samples = ppl.manifest(rows)
        print(f"Frozen inputs: {len(rows)} samples; sha256={runtime.fingerprint(samples)}", flush=True)
        if args.cmd == "check":
            if args.prior_out:
                from .factor_stats import audit

                if args.prior_out.resolve().is_relative_to(args.dynamic_run.resolve()):
                    raise ValueError("Keep the source run read-only")
                args.prior_out.mkdir(parents=True, exist_ok=False)
                audit(args.prior_out, rows, args.prior)
            data = args.data.read_bytes()
            sha = runtime.digest(gzip.decompress(data) if args.data.suffix == ".gz" else data)
            print(
                "Whole file:",
                sha,
                "original file" if sha == ppl.EXPECTED_SHA else "custom file; confirm provenance",
            )
            return
        if args.repeats < 1 or len(set(args.profiles)) != len(args.profiles):
            raise ValueError("Use distinct profiles and a positive repeat count")
        for profile in set(TOKEN_POLICIES).intersection(args.profiles):
            if args.graph or args.suite != "windows":
                raise ValueError("Token policies require single-client eager windows")
            for row in rows:
                token_plan(profile, row)
    if args.cmd == "run" and args.suite in QUEUES and not queue_ready(args):
        print("Soft stop: less than 30 minutes remain. No service started.")
        return
    args.model = args.model.resolve()
    env = runtime.inspect_runtime(args.model)
    if args.cmd == "doctor":
        print(json.dumps(env[2], indent=2))
        print("STATIC_PASS: model execution and device validation still required.")
        return
    signal.signal(signal.SIGTERM, on_term)
    if rows and args.max_len <= max(len(row.ids) for row in rows):
        raise ValueError("Need space for the longest prompt + 1 output")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.cmd == "serve":
        run = root / args.profile
        run.mkdir()
        with serving(args, run, make_case(args.profile), env) as (_, proc):
            if proc.wait():
                raise RuntimeError(f"Server exited abnormally. See {run}/server.log")
        return

    protocol = dict(
        runtime=env[2],
        samples=samples,
        repeats=args.repeats,
        chunk=args.chunk,
        max_len=args.max_len,
        graph=args.graph,
        tp=args.tp,
        model=str(args.model),
        suite=args.suite,
        timeout=args.timeout,
    )
    path = root / "protocol.json"
    if args.suite in (*FACTOR, WEEKEND, JOINT_SHARE):
        if any(args.prior.protocol["runtime"][k] != env[2][k] for k in ("model", "source_fingerprint", "versions")):
            raise ValueError("Changed model, backend or versions since joint-dynamic")
        protocol["dynamic_signature"] = args.prior.signature()
    if args.suite == WEEKEND:
        protocol["weekend_audit"] = args.weekend_check
    if args.suite == JOINT_SHARE:
        protocol["share_audit"] = args.share_audit
    if not path.exists():
        runtime.write_json(path, protocol)
    if json.loads(path.read_text()) != protocol:
        raise ValueError("Changed model/inputs/code/chunk/flags. Choose a new --out.")
    handlers = {"probe": probe.measure, "split": split.measure, DAWN: dawn.measure, DAY: day.measure}
    handlers.update(dict.fromkeys(JOINT, joint.measure))
    handlers.update(dict.fromkeys(DYNAMIC, dynamic.measure))
    handlers.update(dict.fromkeys(FACTOR, factor.measure))
    handlers[WEEKEND] = weekend.measure
    handlers[JOINT_SHARE] = share.measure
    measure = handlers.get(args.suite, ppl.measure)
    for profile in args.profiles:
        folder = root / profile
        if folder.exists() and not args.resume:
            raise ValueError(f"Existing {folder}: use --resume or a new --out")
        if (folder / "done.json").exists():
            if json.loads((folder / "done.json").read_text())["protocol"] != runtime.fingerprint(protocol):
                raise ValueError(f"Wrong protocol in {folder}")
            print("Skipping completed", profile)
            continue
        folder.mkdir(exist_ok=True)
        run = folder / f"session-{time.time_ns()}"
        run.mkdir()
        case = make_case(profile)
        runtime.write_json(run / "plan.json", case)
        with serving(args, run, case, env) as (model, proc):
            completed = measure(profile, folder, model, rows, args, run)
            if proc.poll() is not None:
                raise RuntimeError("Server died during evaluation.")
            if completed is False:
                return
        runtime.write_json(folder / "done.json", {"protocol": runtime.fingerprint(protocol), "case": case})
        if args.suite in PROBES:
            return
        ppl.report(root)
    if args.suite not in PROBES and not (root / "summary.csv").exists():
        ppl.report(root)
