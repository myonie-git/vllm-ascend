"""Fixed LI. mix-* uses native packed caches; restore-* and keep-* are BF16-storage probes."""

from itertools import combinations
from random import Random
from types import MappingProxyType

N = 78
LI8 = tuple(range(5, 74))
SFA_C8_BYTES = 512 + 64 * 2 + 4 * 4
SFA_TQ_BYTES = 512 // 2 + 64 * 2 + 2
TQ = "turboquant_4bit_nc"
ALL = tuple(range(N))
MATCHED = ("bf16", "fake", "fake-rot")
GROUP_SIZE = 13
LAYER_GROUPS = tuple(f"restore-{i}" for i in range(N // GROUP_SIZE))
RESTORE = (*LAYER_GROUPS, "restore-random")
ROLES = ("user", "tool", "code", "decision", "assistant")
TOKEN_POLICIES = tuple("keep-" + k for k in ("random", "recent", *ROLES))
HISTORY_SHARE = 5  # Preserve floor(history / 5) clean rows in every token-policy control.
# Zero-based C8 layers. All unselected layers, including the mix-tq4 control, use native TQ4.
D_LAYERS = ALL[9:13]
MIXED_V1 = MappingProxyType(
    {
        "mix-g": ALL[:13],
        "mix-e": ALL[:5],
        "mix-f": ALL[:9],
        "mix-a": ALL[:3],
        "mix-b": ALL[3:6],
        "mix-c": ALL[6:9],
        "mix-d": D_LAYERS,
        "mix-h": ALL[:26],
        "mix-tq4": (),
    }
)
# As in v1, a mask always names the INT8 layers, even for the reverse experiment.
D_SINGLE = MappingProxyType({f"mix-only-{i}": (i,) for i in D_LAYERS})
D_LEAVE = MappingProxyType({f"mix-drop-{i}": tuple(j for j in D_LAYERS if j != i) for i in D_LAYERS})
D_PAIRS = MappingProxyType({f"mix-pair-{i}-{j}": (i, j) for i, j in combinations(D_LAYERS, 2)})
D_REVERSE = MappingProxyType(
    {
        f"mix-rev-{lo}-{hi}": ALL[:lo] + ALL[hi + 1 :]
        for lo, hi in ((9, 12), (13, 16), (5, 8), (0, 3), (40, 43), (74, 77))
    }
)
D_EXTEND = MappingProxyType(
    {f"mix-high-{lo}-{hi}": ALL[lo : hi + 1] for lo, hi in ((9, 25), (13, 25), (9, 15), (9, 18), (9, 21))}
)
# Drop one layer or a short interval to TQ4 against an otherwise INT8 background.
REVERSE_MORE = MappingProxyType(
    {
        **{f"mix-rev-{i}": ALL[:i] + ALL[i + 1 :] for i in (10, 11, 12, 9, 8, 13)},
        **{f"mix-rev-{i}-{j}": ALL[:i] + ALL[j + 1 :] for i, j in ((10, 12), (9, 10), (10, 11))},
    }
)
MIXED = MappingProxyType({**MIXED_V1, **D_SINGLE, **D_REVERSE, **D_LEAVE, **D_EXTEND, **D_PAIRS, **REVERSE_MORE})
PACKED_PROFILES = tuple(MIXED)
JOINT = ("joint-wiki", "joint-scan", "joint-cross", "joint-kv", "joint-smoke")
DAWN = "joint-dawn"
DAY = "joint-day"
DYNAMIC = ("joint-dynamic", "joint-dynamic-smoke")
FACTOR = ("joint-factor", "joint-factor-smoke", "joint-factor-core")
WEEKEND = "joint-weekend"
JOINT_SHARE = "joint-share"
SCORE_CONTROLS = ("cap8", "sum64", "no-self")
PROBES = ("probe", "split", *JOINT, DAWN, DAY, *DYNAMIC, *FACTOR, WEEKEND, JOINT_SHARE)
SPLIT_STEP = 16
PROFILES = (*MATCHED, "real", "stock", "c8", *RESTORE, *TOKEN_POLICIES, *PACKED_PROFILES, *PROBES)


def restored(name):
    if name == "restore-random":
        return tuple(sorted(Random(17).sample(ALL, GROUP_SIZE)))
    if name in LAYER_GROUPS:
        first = LAYER_GROUPS.index(name) * GROUP_SIZE
        return ALL[first : first + GROUP_SIZE]
    return ()


def layer_route(name, i):
    if name in PACKED_PROFILES:
        return "c8" if i in MIXED[name] else "real"
    if name in RESTORE:
        return "bf16" if i in restored(name) else "fake"
    return name


def token_plan(name, row):
    """Prioritize a role, fill the rest by a common deterministic random order."""
    kind = name.removeprefix("keep-")
    k = row.start // HISTORY_SHARE
    if k < 1:
        raise ValueError("Need at least five history tokens")
    if kind == "recent":
        return list(range(row.start - k, row.start)), k
    preferred = set()
    if kind != "random":
        for role, start, end in row.spans or ():
            if role not in ROLES or not 0 <= start < end <= row.start:
                raise ValueError("Role spans must be confined to the history")
            if role == kind:
                preferred.update(range(start, end))
        if not preferred:
            raise ValueError(f"No {kind} span in {row.key}; select matching histories first")
    order = list(range(row.start))
    Random("sfa-v1:" + row.key).shuffle(order)
    if preferred:
        order.sort(key=lambda pos: pos not in preferred)
    return sorted(order[:k]), min(k, len(preferred))


def layer_id(name):
    parts = (name or "").split(".")
    found = [parts[i + 1] for i, key in enumerate(parts[:-1]) if key == "layers" and parts[i + 1].isdecimal()]
    if len(found) != 1 or int(found[0]) >= N:
        raise ValueError(f"Cannot map GLM layer unambiguously: {name!r}")
    return int(found[0])


def make_case(name):
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}")
    packed_mix = name in PACKED_PROFILES
    high = ALL if name == "c8" else MIXED.get(name, ())
    case = {
        "name": name,
        "global_dtype": "int8" if packed_mix else {"real": TQ, "c8": "int8"}.get(name, "auto"),
        "li_int8": list(LI8),
        "sfa_int8": list(high),
        "instrument": name in MATCHED + RESTORE + TOKEN_POLICIES + PROBES,
        "fake": name in ("fake", "fake-rot") + PROBES + TOKEN_POLICIES,
        "restored_bf16": list(restored(name)),
    }
    if packed_mix or name in ("c8", "real"):
        low = [i for i in ALL if i not in high]
        case.update(sfa_tq4=low, sfa_bytes_per_token=len(high) * SFA_C8_BYTES + len(low) * SFA_TQ_BYTES)
    return case
