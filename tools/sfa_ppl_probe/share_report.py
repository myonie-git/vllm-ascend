"""Read-only paired Joint-Share analysis. Only the aggregate Markdown snapshot is written."""

import json

import weekend_analysis as wa
import weekend_report as report
from layerlab import factor_stats as fs
from layerlab import share, weekend_stats
from layerlab.policy import JOINT_SHARE
from layerlab.runtime import fingerprint

TITLE = "# Joint-Share | 层间共享与语料冲突"
WIKI, WEB = "wikitext2_h1792", "c4_h1792"


def load(root):
    snap = wa.snapshot(root, suite=JOINT_SHARE, planner=share.stages, audit="share_audit")
    audit = json.loads((root / "protocol.json").read_text())["share_audit"]
    if snap.done:
        if fingerprint(json.loads((root / JOINT_SHARE / "groups.json").read_text())) != audit["groups"]:
            raise ValueError("Frozen calibration mismatch")
    return snap


def differences(data, *, draws=fs.BOOTSTRAPS):
    """D = Wiki - C4. Form the within-window contrast before resampling either domain."""
    effects = {c: dict(weekend_stats.vectors(data.stage, data.domains[c], data.values)) for c in (WIKI, WEB)}
    for label in ("swap-6 minus both-6", "swap-share minus global-share", "share x swap", "wiki-6 minus c4-6"):
        # estimate() averages two domains: signed factors of two turn the mean into a difference.
        groups = [{k: w * x for k, x in effects[c][label].items()} for c, w in ((WIKI, 2), (WEB, -2))]
        yield fs.estimate(data.stage.name, "Wiki - C4", label, groups, draws=draws)


def overview(snap):
    count = sum(d.stage.count for d in snap.done.values())
    status = "已正常退出" if snap.stopped else "无整轮退出标记"
    lines = [
        f"已核验 {count}/{sum(s.count for s in snap.plans)} 次请求，未计入: {snap.pending or '无'} | {status}",
        "预填充 NLL 差（nats/token），负值利于前者。H 为 78 层各自排名，lead-2 仅用 39 层。",
        "主比较：lead-2 减 H。筛查上界 < +0.003 且没有相对 H 新增的 clean + 0.05 超线窗口。",
        "语料      来源/窗口    均值    [95% 区间]         胜率  坏窗   H 新增  筛查",
    ]
    for name, arm in (("fresh", "lead-2"), ("long8", "lead-2"), ("fresh", "both-6"), ("confirm", "both-6")):
        if name not in snap.done:
            continue
        data = snap.done[name]
        lines.append(f"{name} | {arm} - H")
        lines.extend(report.screen(data, c, arm)[1] for c in data.domains)
    lines += [
        "fresh 需 Wiki 和 C4 分别符合门槛，8K 单列。区间过宽为未决，不能宣称等效。",
        "仅显示完整阶段。没有正常退出标记可能是仍在运行、软停或停服告警。",
    ]
    return lines


def locality(data):
    lines = [
        "差值均为 lead-2 减对照。负值有利于相邻共享；胜率为来源级严格胜出。",
        "对照       语料       均值    [95% 区间]         胜率    来源数",
    ]
    for arm in ("far-2", "half-S", "lead-6"):
        for c in (None, *data.domains):
            r = wa.contrast(data, "lead-2", arm, c)
            lines.append(f"{arm:10} {wa.LABELS.get(c, 'macro'):9} {report.ci(r)} {r['units']:6}")
    return lines + [
        "相邻 vs 远距保持相同 39 个提供层、相同使用次数；half-S 的奇数层用固定首八位。",
        "只优于 half-S 不能说明相邻层特有优势。lead-6 使用 13 个排名来源。",
    ]


def conflict(data):
    lines = [
        "G=both-6，G'=swap-6（第 2 组换第 11 组）；W/C 为 Wiki/C4 训练确定的组。",
        "域内差值               语料         均值    [95% 区间]          胜率",
    ]
    for name, a, b in (
        ("G' - G", "swap-6", "both-6"),
        ("共享 G' - 共享 G", "swap-share", "global-share"),
        ("W - C", "wiki-6", "c4-6"),
        ("共享 G - G", "global-share", "both-6"),
        ("共享 G' - G'", "swap-share", "swap-6"),
    ):
        for c in (WIKI, WEB):
            lines.append(
                f"{name}{' ' * (23 - report.width(name))}{wa.LABELS[c]:10} {report.ci(wa.contrast(data, a, b, c))}"
            )
    lines.append("域间差 D = Wiki 的差值 − C4 的差值；按来源配对后两域各自重采样。")
    for r in differences(data):
        lines.append(f"{r['contrast']:32} {r['mean']:+.5f} [{r['lo95']:+.5f},{r['hi95']:+.5f}]")
    return lines + [
        "share x swap = 共享 D − 固定 D。两域同方向但幅度不同，不能算反向偏好。",
        "只有差距缩小且各域精度与尾部不恶化，才支持共享缓解冲突。",
    ]


def pages(snap):
    yield "主检验 | 相邻两层共享与全动态", overview(snap)
    if "fresh" in snap.done:
        fresh = snap.done["fresh"]
        yield "fresh | 语料冲突与共享的交互", conflict(fresh)
        yield "fresh | 相邻性对照", locality(fresh)
    if "long8" in snap.done:
        yield "long8 | 相邻性对照", locality(snap.done["long8"])
    for name, data in snap.done.items():
        yield f"{name} | 对 H 的配对差及尾部", report.group_summary(data, data.stage.arms)
        yield f"{name} | 各语料对 H 的差值", report.matrix(data, data.stage.arms)
    yield "完整性与轮次波动", report.audit(snap)
    yield (
        "冻结设计 | 组号从 0 开始，每组 6 层",
        [
            f"G = {share.GLOBAL}     G' = {share.SWAPPED}",
            f"W = {share.WIKI}     C = {share.C4}",
            "G/G'/W/C 各 36 层使用自身排名，其余 42 层用 S 固定首八位。只对 fresh 比较换组。",
            "global-share 和 swap-share 将未选层改用最近的公共层排名；同距选较浅者。",
            "lead-2 每个奇数层使用前一层的表，far-2 把提供层循环平移 19 对。只共享位置，不复制 KV。",
            "H 是全动态，Q 是全层投票。lead 和 vote 的数字为组宽；single、both 的数字为组数。",
            "每个方案每层保护 0 加 7 个历史位置；clean 是主 KV 全 BF16。负差有利于前者。",
            "两轮先取均值，按来源聚类，每个语料等权。区间为 10,000 次配对 bootstrap，条件于冻结规则。",
            "以 fresh 的 Wiki/C4 为主要验证，long8 另报；confirm 是原 C4 复核目标，不是新数据。",
            "仅评最后 256 个目标的预填充 NLL。排名数是逻辑依赖，不能据此声称吞吐或显存收益。",
        ],
    )


if __name__ == "__main__":
    report.main(title=TITLE, load=load, build=pages)
