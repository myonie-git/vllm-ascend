"""Fixed-token PPL: strict inputs, one request at a time, resumable by sample."""

import csv
import gzip
import json
import math
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from .policy import (
    D_LAYERS,
    MIXED,
    PACKED_PROFILES,
    RESTORE,
    SFA_C8_BYTES,
    SPLIT_STEP,
    TOKEN_POLICIES,
    N,
    make_case,
    token_plan,
)
from .runtime import fingerprint, write_json

QUICK = (0, 1, 24, 47, 92, 99, 101, 140)
EXPECTED_SHA = "2823f2fee8e688babad999be4ad6b270a6bcbd86b7332645d90bf643020c46bd"


@dataclass
class Sample:
    key: str
    ids: list[int]
    start: int = 1
    cohort: str = ""
    spans: list | None = None

    def manifest(self):
        rec = dict(id=self.key, sha256=fingerprint(self.ids))
        if self.cohort:
            rec.update(cohort=self.cohort, n=len(self.ids), score_from=self.start, spans_sha=fingerprint(self.spans))
        return rec


def valid_label(label):
    return bool(label) and label[0].isalnum() and label.isascii() and all(ch.isalnum() or ch in "_-" for ch in label)


def select_windows(path):
    samples = {}
    shapes = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key, ids, meta = row["id"], row["prompt_token_ids"], row["meta"]
            group, start = meta["cohort"], meta["score_from"]
            if not valid_label(group) or key in samples or not valid_label(key):
                raise ValueError("Expected distinct safe sample IDs and a cohort label")
            if not 1 <= start < len(ids) or any(type(i) is not int or i < 0 for i in ids):
                raise ValueError(f"Invalid prefix or target: {key}")
            if shapes.setdefault(group, (start, len(ids))) != (start, len(ids)):
                raise ValueError("Use a different cohort for each history / target length")
            samples[key] = Sample(key, ids, start, group, meta.get("spans"))
    if not samples:
        raise ValueError("No windows")
    return list(samples.values())


def fetch(port, path, payload=None, timeout=10):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/{path}", data=body, headers={"Content-Type": "application/json"}
    )

    # Never send local benchmark prompts to a system proxy or another URL.
    class LocalOnly(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None

    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalOnly)
    with client.open(req, timeout=timeout) as response:
        return json.load(response)


def open_corpus(path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def select(path, suite):
    if suite == "windows":
        return select_windows(path)
    wanted = {f"ppl-wikitext2-{i:04d}" for i in range(141)}
    if suite == "quick":
        wanted = {f"ppl-wikitext2-{i:04d}" for i in QUICK}
    if suite == "paired":
        wanted.update(f"ppl-c4-{i:03d}" for i in range(256))
    rows = []
    seen = set()
    with open_corpus(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["id"]
            if key not in wanted:
                continue
            ids = row["prompt_token_ids"]
            if (
                not isinstance(ids, list)
                or len(ids) != 2048
                or any(type(i) is not int or i < 0 for i in ids)
                or (row.get("meta") or {}).get("score_from", 1) != 1
                or key in seen
            ):
                raise ValueError(f"invalid or duplicate 2048-token sample: {key}")
            seen.add(key)
            rows.append(Sample(key, ids))
    if seen != wanted:
        raise ValueError(f"Missing {len(wanted - seen)} samples, e.g. {sorted(wanted - seen)[:3]}")
    return rows


def parse(ids, response, start=1):
    if response["usage"]["prompt_tokens"] != len(ids):
        raise ValueError("Server changed the number of prompt tokens")
    entries = response["choices"][0]["prompt_logprobs"]
    if len(entries) != len(ids):
        raise ValueError("prompt_logprobs must cover every position")
    lp, rank, top1 = [], [], []
    for pos, token in enumerate(ids[start:], start):
        table = entries[pos]
        if not table or str(token) not in table:
            raise ValueError(f"No logprob of observed token at {pos}")
        observed = table[str(token)]
        value = float(observed["logprob"])
        if not math.isfinite(value) or value > 1e-5:
            raise ValueError(f"Invalid log probability at {pos}")
        lp.append(round(value, 6))
        rank.append(int(observed.get("rank") or 0))
        best = min(table.items(), key=lambda x: (x[1].get("rank") or 10**9, -float(x[1]["logprob"])))
        top1.append(int(best[0]))
    return {"lp": lp, "rank": rank, "top1": top1}


def load_item(path, profile, key, token_sha, rep, n=2048, start=1):
    item = json.loads(path.read_text())
    if (item["profile"], item["id"], item["input_sha256"], item["rep"]) != (profile, key, token_sha, rep):
        raise ValueError(f"Wrong item identity: {path}")
    if (
        (item["n"], item["score_from"]) != (n, start)
        or any(len(item[name]) != n - start for name in ("lp", "rank", "top1"))
        or any(not math.isfinite(v) or v > 1e-5 for v in item["lp"])
    ):
        raise ValueError(f"Incomplete record: {path}")
    return item


def measure(profile, run, model, rows, args, session):
    for rep in range(1, args.repeats + 1):
        folder = run / f"rep-{rep}" / "items"
        folder.mkdir(parents=True, exist_ok=True)
        for index, sample in enumerate(rows, 1):
            key, ids = sample.key, sample.ids
            path = folder / (key + ".json")
            sha = fingerprint(ids)
            if path.exists():
                load_item(path, profile, key, sha, rep, len(ids), sample.start)
                continue
            if profile in TOKEN_POLICIES:
                keep, preferred = token_plan(profile, sample)
                request = f"{rep}:{index}"
                write_json(session / "active.json", dict(request=request, n=len(ids), keep=keep))
            start = time.monotonic()
            payload = dict(model=model, prompt=ids, max_tokens=1, temperature=0, prompt_logprobs=1, stream=False)
            try:
                item = parse(ids, fetch(args.port, "completions", payload, args.timeout), sample.start)
            except Exception as exc:
                raise RuntimeError(f"{profile}/{rep}/{key}: {exc}. No score imputed. Resume with --resume.") from exc
            if profile in TOKEN_POLICIES:
                for rank in range(args.tp):
                    if json.loads((session / f"mask-{rank}.json").read_text())["request"] != request:
                        raise RuntimeError(f"Rank {rank} used a stale precision mask")
                item.update(kept=len(keep), preferred=preferred)
            item.update(
                id=key,
                n=len(ids),
                score_from=sample.start,
                input_sha256=sha,
                profile=profile,
                rep=rep,
                latency_s=round(time.monotonic() - start, 3),
            )
            write_json(path, item)
            print(
                f"{profile} rep {rep} [{index}/{len(rows)}] {key}: {-sum(item['lp']) / len(item['lp']):.5f}",
                flush=True,
            )


def export(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def manifest(rows):
    return [row.manifest() for row in rows]


def completed(root):
    protocol = json.loads((root / "protocol.json").read_text())
    cases = [p.parent.name for p in sorted(root.glob("*/done.json"))]
    if not cases:
        raise ValueError("No completed profiles")
    for profile in cases:
        if json.loads((root / profile / "done.json").read_text())["protocol"] != fingerprint(protocol):
            raise ValueError(f"Different protocol in {profile}")
    return protocol, cases


def read_sample(root, row, profile, rep):
    key = row["id"]
    if not valid_label(key):
        raise ValueError("Invalid sample ID")
    return load_item(
        root / profile / f"rep-{rep}" / "items" / (key + ".json"),
        profile,
        key,
        row["sha256"],
        rep,
        row.get("n", 2048),
        row.get("score_from", 1),
    )


def cohort(row):
    return row.get("cohort") or row["id"].split("-")[1]


def report(root):
    """Summarize equal-size targets per cohort, pairing profiles on the same positions and repetition."""
    protocol, cases = completed(root)
    reps = range(1, protocol["repeats"] + 1)
    outputs = []
    combined = defaultdict(list)
    pair = defaultdict(list)
    for row in protocol["samples"]:
        key = row["id"]
        corpus = cohort(row)
        data = {}
        for profile in cases:
            for rep in reps:
                item = read_sample(root, row, profile, rep)
                data[profile, rep] = item
                lp = item["lp"]
                nll = -math.fsum(lp) / len(lp)
                rec = dict(
                    profile=profile,
                    rep=rep,
                    corpus=corpus,
                    id=key,
                    nll=nll,
                    scored=len(lp),
                    seconds=item["latency_s"],
                )
                if "cohort" not in row:
                    rec.update(nll_1_1023=-math.fsum(lp[:1023]) / 1023, nll_1024_2047=-math.fsum(lp[1023:]) / 1024)
                else:
                    rec.update(kept=item.get("kept"), preferred=item.get("preferred"))
                    sampled = lp[SPLIT_STEP - 1 :: SPLIT_STEP]
                    rec["nll_sampled"] = -math.fsum(sampled) / len(sampled) if sampled else None
                outputs.append(rec)
                combined[profile, rep, corpus].append(rec)
        for (a, ra), (b, rb) in combinations(data, 2):
            if a != b and ra != rb:
                continue
            x = data[a, ra]
            y = data[b, rb]
            diff = [left - right for left, right in zip(x["lp"], y["lp"])]
            pair[a, ra, b, rb, corpus].append(
                (
                    math.fsum(diff) / len(diff),
                    sum(i == j for i, j in zip(x["top1"], y["top1"])),
                    sum(map(abs, diff)),
                    len(diff),
                )
            )
    summaries = []
    for (p, r, c), items in combined.items():
        avg = {
            k: math.fsum(row[k] for row in items) / len(items)
            for k in ("nll", "nll_1_1023", "nll_1024_2047")
            if k in items[0]
        }
        summaries.append(
            dict(
                profile=p,
                rep=r,
                corpus=c,
                docs=len(items),
                tokens=sum(x["scored"] for x in items),
                ppl=math.exp(avg["nll"]),
                **avg,
            )
        )
        print(f"{p:10} run={r} {c:10} n={len(items)}  PPL={summaries[-1]['ppl']:.4f}  NLL={avg['nll']:.4f}")
    comparisons = []
    for (a, ra, b, rb, c), items in pair.items():
        n = len(items)
        count = sum(row[3] for row in items)
        delta = math.fsum(row[0] for row in items) / n
        comparisons.append(
            dict(
                left=a,
                left_rep=ra,
                right=b,
                right_rep=rb,
                corpus=c,
                n=n,
                delta_nll=delta,
                ppl_ratio=math.exp(delta),
                docs_worse=sum(row[0] > 0 for row in items),
                top1_agreement_pct=100 * sum(row[1] for row in items) / count,
                mean_abs_delta_logprob=math.fsum(row[2] for row in items) / count,
            )
        )
    export(root / "summary.csv", summaries)
    export(root / "by_doc.csv", outputs)
    report_recovery(root, combined)
    report_mixed(root, combined)
    if comparisons:
        export(root / "pairs.csv", comparisons)


def report_recovery(root, combined):
    recovery = []
    for (profile, rep, group), items in combined.items():
        baseline = combined.get(("bf16", rep, group))
        fake = combined.get(("fake", rep, group))
        if not baseline or not fake or profile not in RESTORE + TOKEN_POLICIES:
            continue
        gap = math.fsum(x["nll"] - y["nll"] for x, y in zip(fake, baseline))
        saved = [x["nll"] - y["nll"] for x, y in zip(fake, items)]
        recovery.append(
            dict(
                profile=profile,
                rep=rep,
                corpus=group,
                docs=len(items),
                gain_nll=math.fsum(saved) / len(items),
                improved=sum(x > 0 for x in saved),
                recovery_pct=100 * math.fsum(saved) / gap if gap > 0 else None,
            )
        )
    if recovery:
        export(root / "recovery.csv", recovery)


def report_mixed(root, combined):
    """Native TQ4 -> INT8 gap closed, kept separate from fake -> BF16 recovery."""
    records = []
    for (profile, rep, group), items in combined.items():
        if profile not in PACKED_PROFILES:
            continue
        case = make_case(profile)
        size = case["sfa_bytes_per_token"]
        real = combined.get(("real", rep, group))
        c8 = combined.get(("c8", rep, group))
        mean = math.fsum(x["nll"] for x in items) / len(items)
        gains = [a["nll"] - b["nll"] for a, b in zip(real or (), items)]
        gain = math.fsum(gains) / len(items) if real else None
        excess = mean - math.fsum(x["nll"] for x in c8) / len(items) if c8 else None
        d = combined.get(("mix-d", rep, group))
        gap = gain + excess if real and c8 else None
        records.append(
            dict(
                profile=profile,
                rep=rep,
                corpus=group,
                docs=len(items),
                c8_layers=len(case["sfa_int8"]),
                c8_layer_ids=" ".join(map(str, case["sfa_int8"])),
                tq4_layer_ids=" ".join(map(str, case["sfa_tq4"])),
                sfa_bytes_per_token=size,
                sfa_saved_vs_c8_pct=100 * (1 - size / (N * SFA_C8_BYTES)),
                nll=mean,
                ppl=math.exp(mean),
                gain_vs_real_nll=gain,
                excess_vs_c8_nll=excess,
                excess_vs_d_nll=mean - math.fsum(x["nll"] for x in d) / len(d) if d else None,
                improved_vs_real=sum(x > 0 for x in gains) if real else None,
                worse_vs_c8=sum(x["nll"] > y["nll"] for x, y in zip(items, c8)) if c8 else None,
                c8_gap_closed_pct=100 * gain / gap if gap and gap > 0 else None,
                c8_gap_lost_pct=100 * excess / gap if gap and gap > 0 else None,
            )
        )
    if records:
        export(root / "mixed.csv", records)
        effects = d_effects(records)
        if effects:
            export(root / "d_effects.csv", effects)


def d_effects(records):
    """Paired D-only interventions. Use the same INT8 entry point even for the empty mask."""
    full = frozenset(D_LAYERS)
    cohorts = defaultdict(dict)
    for row in records:
        mask = frozenset(MIXED[row["profile"]])
        if mask <= full:
            cohorts[row["rep"], row["corpus"]][mask] = row["nll"]
    effects = []
    for (rep, corpus), losses in cohorts.items():
        if not any(len(mask) in (1, len(full) - 1) for mask in losses) or not (frozenset() in losses or full in losses):
            continue
        for i in D_LAYERS:
            # Marginal benefit of protecting i, conditional on each available subset S.
            gains = {s: value - losses[s | {i}] for s, value in losses.items() if i not in s and s | {i} in losses}
            shapley = None
            if len(losses) == 2 ** len(full):
                # Give each possible number of preceding layers equal weight.
                shapley = math.fsum(v / math.comb(len(full) - 1, len(s)) for s, v in gains.items()) / len(full)
            effects.append(
                dict(
                    rep=rep,
                    corpus=corpus,
                    layer=i,
                    completed_masks=len(losses),
                    single_gain_nll=gains.get(frozenset()),
                    drop_cost_nll=gains.get(full - {i}),
                    shapley_gain_nll=shapley,
                )
            )
    return effects
