"""Build one offline, paginated Markdown report from completed Joint-Weekend stages."""

import argparse
import math
import os
import shutil
import sys
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, median

import weekend_analysis as wa
from layerlab import factor_stats as fs
from layerlab import weekend_plan as wp
from layerlab import weekend_stats
from layerlab.weekend_plan import GROUPS, H, S
from weekend_photo import table

TITLE = "# Joint-Weekend | KV 量化敏感性报告"
LIMIT_ROWS = 20
LABELS = {H: "H", S: "S", wp.Q: "Q", fs.L: "L"}


def ci(result):
    return f"{result['mean']:+.5f} [{result['lo95']:+.5f},{result['hi95']:+.5f}] {result['win']:6.1%}"


def tail_text(d):
    return f"{d['p95']:+.5f} {d['worst']:+.5f} {d['bad']:4} {d['new']:4} {d['fixed']:4}"


def label(arm):
    return LABELS.get(arm, arm)


def screen(data, corpus, arm="both-6"):
    result = wa.contrast(data, arm, H, corpus)
    tail = wa.tails(data, arm, corpus)
    if result["hi95"] < fs.MARGIN and not tail["new"]:
        verdict = "通过"
    elif tail["new"] or result["lo95"] >= fs.MARGIN:
        verdict = "未通过"
    else:
        verdict = "未决"
    return (
        verdict,
        f"{wa.LABELS[corpus]:9} {result['units']:3}/{tail['n']:<3} {ci(result)} "
        f"{tail['bad']:3} {tail['h']:3} {tail['new']:3}  {verdict}",
    )


def overview(snap):
    total = sum(s.count for s in snap.plans)
    count = sum(d.stage.count for d in snap.done.values())
    status = "正常退出标记已校验" if snap.stopped else "尚无整轮退出标记"
    lines = [
        f"已核验 {count}/{total} 次请求 | 未计入: {snap.pending or '无'} | {status}",
        "主问题：按加入收益与撤销代价选择 36 层，能否保住 78 层动态方案 H 的精度？",
        "新 Wiki 和 C4 计划各 80 窗。两域分别要求上界 < +0.003 且无新增坏窗；8K 单列。",
        "语料     来源/窗口   both-6 减 H [95% 区间]         胜率  坏窗   H 新增   筛查",
    ]
    for name in ("fresh", "validate", "allocate"):
        if name not in snap.done:
            lines.append(f"{name}: 尚无完整结果")
            continue
        data = snap.done[name]
        rows = [screen(data, c) for c in data.domains]
        if name == "fresh":
            full = all(len(data.domains.get(c, [])) == wp.FRESH_PER_DOMAIN for c in ("wikitext2_h1792", "c4_h1792"))
            passed = full and all(v == "通过" for v, _ in rows)
            state = "两域通过" if passed else ("尚不能确认两域通过" if full else "样本不足，不能判定")
            lines.append("fresh | 预设主检验: " + state)
        else:
            lines.append(name + " | 复核，非主检验")
        lines.extend(line for _, line in rows)
    lines.append("负值利于前者。坏窗：相对 clean 的 NLL 增幅 > 0.05；新增：H 未超线但该方案超线。")
    return lines


def audit(snap):
    lines = ["阶段          窗口 臂数 轮次    评分  排序    请求秒 P50/P90    两轮 |NLL差| 中位数/P95"]
    for block in [[d] for n, d in snap.done.items() if not n.startswith("pairs-")] + [pair_batches(snap)]:
        if not block:
            continue
        s = block[-1].stage
        times = [x for d in block for x in d.seconds]
        drift = [x for d in block for x in d.drift]
        delta = f"{median(drift):.5f}/{fs.percentile(drift, 95):.5f}" if drift else "   -"
        lines.append(
            f"{s.name:12} {sum(len(d.stage.rows) for d in block):4} {len(s.arms):4} {s.repeats:4}"
            f"{len(times):8} {s.probes:4}   {median(times):6.2f}/{fs.percentile(times, 90):6.2f}      {delta}"
        )
    return lines + [
        "pairs-N 为前 N 批累计。时间只算评分请求，不含排序和停机。轮差按窗口和方案统计。",
        "完成标记、计划、样本、轮次、掩码行数及整表摘要均核对。断点不能证明期间环境无变化。",
    ]


def pair_batches(snap):
    return [d for n, d in snap.done.items() if n.startswith("pairs-")]


def value(x):
    return "   NA" if x is None else f"{x:+.3f}"


def rank_summary(name, a, b):
    rho, tau = wa.correlations(a, b)
    hits = " ".join(f"{wa.overlap(a, b, k)}/{k}" for k in wp.BUDGETS)
    return f"{name:8} {value(rho):>6} {value(tau):>6}   {hits}"


def ranking_pages(snap):
    folds, domains = wa.discovery(snap)
    a, b, t = folds["-1"]
    ra, rb, rt = map(wa.order, (a, b, t))
    lines = [
        "编号 层号     A 加入    B 撤销    T=A+B     B-A    排名 A/B/T  提升   B-A 的 95% 区间",
        "A=S−加组；B=撤组−H。排名 1 最优；提升=排名(A)−排名(T)。层和组从 0 编号。",
    ]
    for i in GROUPS:
        lo = i * wp.BLOCK
        # (drop-H) - (S-add), within a source, then across corpora.
        delta = wa.contrast(snap.done["scan"], (f"drop-{i}", f"add-{i}"), (H, S))
        ranks = "/".join(f"{r.index(i) + 1:2}" for r in (ra, rb, rt))
        lines.append(
            f"{i:3}  {lo:02}-{lo + wp.BLOCK - 1:02}  {a[i]:+.5f}  {b[i]:+.5f}  {t[i]:+.5f}  {b[i] - a[i]:+.5f}"
            f"    {ranks}  {ra.index(i) - rt.index(i):+3}    [{delta['lo95']:+.5f},{delta['hi95']:+.5f}]"
        )
    lines += [
        "背景差 B-A 表明该组边际价值随其他组的设置变化，不能据此指认哪两个组交互。",
        "五域等权。区间为逐组探索性估计，不作 13 次独立确认。",
    ]
    yield "层组敏感性 | 单独加入与联合撤销", lines

    for j, title in enumerate(("A 加入收益", "B 撤销代价", "T 双向选层分数")):
        lines = [
            "组号  " + "".join(f"{wa.LABELS[c]:>10} 名次 " for c in domains),
            "数值越大越优；名次按未舍入值降序，同分时组号小的优先。",
        ]
        orders = {c: wa.order(v[j]) for c, v in domains.items()}
        for i in GROUPS:
            lines.append(
                f"{i:3}   " + "".join(f"{v[j][i]:+10.5f}  {orders[c].index(i) + 1:2}  " for c, v in domains.items())
            )
        lines.append("来源数 " + "".join(f"{len(snap.done['scan'].domains[c]):10}      " for c in domains))
        yield "分语料 | " + title, lines

    summaries = {"macro": folds["-1"], **{wa.LABELS[c]: v for c, v in domains.items()}}
    lines = [
        "                A vs B                              A vs T",
        "语料       rho  tau-b   Top 3/6/9 重合数      语料       rho  tau-b   Top 3/6/9 重合数",
    ]
    lines.extend(rank_summary(c, x, y) + "       " + rank_summary(c, x, z) for c, (x, y, z) in summaries.items())
    lines += [
        "rho 为 Spearman，tau-b 为 Kendall。并列取平均秩；常数序列相关性记 NA。",
        "留出折    单向 Top6（组）        双向 Top6（组）          交集  单向/双向与全量各重合",
    ]
    for f, (x, _, z) in folds.items():
        sets = [" ".join(f"{i:02}" for i in sorted(wa.order(v)[:6])) for v in (x, z)]
        lines.append(
            f"{f:>5}     {sets[0]}       {sets[1]}          {wa.overlap(x, z, 6)}/6      "
            f"{wa.overlap(x, a, 6)}/6  {wa.overlap(z, t, 6)}/6"
        )
    lines.append("-1 是全发现集，0–3 对应排除该折。各折共享训练来源，不能视作四次独立试验。")
    yield "排名一致性 | 背景依赖与四折稳定性", lines
    lines = ["每格为 Spearman / Top6 交集数。只反映排名可迁移性，不能替代真实跨域策略评分。"]
    for j, title in ((0, "A 单向"), (2, "T 双向")):
        lines.append(title)
        lines.append(" " * 9 + "".join(f"{wa.LABELS[c]:>12}" for c in domains))
        for c, x in domains.items():
            cells = [f"{value(wa.correlations(x[j], y[j])[0])}/{wa.overlap(x[j], y[j], 6)}" for y in domains.values()]
            lines.append(f"{wa.LABELS[c]:9}" + "".join(f"{s:>12}" for s in cells))
    lines.append("相同来源划在同一折。这里比较不同语料各自的全发现集，未按目标域重新评分。")
    yield "跨语料 | 组排名相似度", lines


def group_summary(data, arms):
    lines = ["策略           对 H 的均值 [95% 区间]      胜率     P95     最差   坏窗 新增 修复"]
    for arm in arms:
        if arm == "clean":
            continue
        effect = ci(wa.contrast(data, arm, H)) if arm != H else "基准".ljust(34)
        lines.append(f"{label(arm):14} {effect:36}  {tail_text(wa.tails(data, arm))}")
    return lines + ["均值、胜率为语料等权。尾部为所有窗口相对 clean；新增、修复以 H 为参照。"]


def matrix(data, arms, ref=H):
    lines = [
        f"相对 {label(ref)} 的配对 NLL 均值，负值更好。各列仅比较同一语料和长度。",
        " " * 16 + "".join(f"{wa.LABELS[c]:>11}" for c in data.domains),
    ]
    for arm in arms:
        if arm == ref:
            continue
        columns = []
        for keys in data.domains.values():
            v = data.values
            delta = wa.sources({k: v[k][arm] - v[k][ref] for k in keys})
            columns.append(f"{fmean(delta):+11.5f}")
        lines.append(f"{label(arm):16}" + "".join(columns))
    return lines


def baselines(snap):
    lines = ["阶段       语料      PPL clean        S         H    single6   both6     H-clean   both6-clean"]
    for name in ("allocate", "validate", "fresh"):
        if name not in snap.done:
            continue
        data = snap.done[name]
        for c, keys in data.domains.items():
            means = [
                fmean(wa.sources({k: data.values[k][a] for k in keys})) for a in ("clean", S, H, "single-6", "both-6")
            ]
            ppl = "".join(f"{math.exp(x):10.4f}" for x in means)
            lines.append(f"{name:10} {wa.LABELS[c]:9}{ppl}   {means[2] - means[0]:+.5f}    {means[4] - means[0]:+.5f}")
    return lines + [
        "前五列为 exp(来源等权平均 NLL)；末两列为 NLL 差。不同阶段不要直接相减。",
        "S 为位置 0–7；H 各层用自身排名；single6 和 both6 均只在 36 层用自身排名。",
    ]


def method_pages(snap):
    if "allocate" in snap.done:
        data = snap.done["allocate"]
        yield "选层 | 五域等权与尾部", group_summary(data, data.stage.arms)
        yield "选层 | 各域对照", matrix(data, data.stage.arms)
        for n in wp.BUDGETS:
            lines = [
                "双向减对照，负值利于双向。以下为同窗口直接配对，非两个独立区间相减。",
                "对照       语料       均值    [95% 区间]         胜率    来源数",
            ]
            for op in ("single", "even", "random"):
                for c in (None, *data.domains):
                    result = wa.contrast(data, f"both-{n}", f"{op}-{n}", c)
                    lines.append(f"{op:10} {wa.LABELS.get(c, 'macro'):9} {ci(result)} {result['units']:6}")
            yield f"同预算比较 | {n * wp.BLOCK} 层动态排名，both-{n}", lines
    if "share" in snap.done:
        data = snap.done["share"]
        lines = group_summary(data, data.stage.arms)
        lines.append("同组代表层减组内投票，负值利于代表层：")
        for width in wp.WIDTHS:
            result = wa.contrast(data, f"lead-{width}", f"vote-{width}")
            lines.append(f"宽 {width:2} | 代表层 {wp.N // width:2} vs 投票 78 层 | {ci(result)}")
        lines.append("Q 也用 78 层排名。这里统计排名依赖，不是端到端加速。")
        yield "层间共享 | 排名层数与精度", lines
        yield "层间共享 | 各域对照", matrix(data, data.stage.arms)
    for name in ("validate", "fresh"):
        if name not in snap.done:
            continue
        data = snap.done[name]
        lines = matrix(data, data.stage.arms)
        lines.append("双向减单向（均为 36 层） | 差值 [95% 区间] 与胜率")
        for c in data.domains:
            lines.append(f"{wa.LABELS[c]:10} {ci(wa.contrast(data, 'both-6', 'single-6', c))}")
        lines.append("validate 的长短窗按来源锁折，不等于全新文档；fresh 是同公开池中的新目标。")
        yield f"{name} | 冻结选层后的迁移", lines


def attribution_pages(snap):
    for name, a, b, definition in (
        ("core", (H, fs.L), ("core-only", "except-core"), "H + L - 仅核心用 H - 仅其余用 H；核心为第 10–12 层。"),
        ("swap", (H, "match-count"), ("keep-end", "keep-far"), "H + 两侧随机 - 保近 - 保远；每层保持近远两侧数量。"),
    ):
        if name not in snap.done:
            continue
        data = snap.done[name]
        lines = matrix(data, data.stage.arms)
        lines.extend([definition, "语料       交互 [95% 区间]             负值比例   来源数"])
        for c in (None, *data.domains):
            r = wa.contrast(data, a, b, c)
            lines.append(f"{wa.LABELS.get(c, 'macro'):10} {ci(r)} {r['units']:6}")
        yield f"{name} | 交互为负表示联合改善超过相加预测", lines
    for name, arms in (("swap", ("keep-end", "keep-far", "match-count")), ("control", ("rerank", *wp.SCORE_CONTROLS))):
        if name not in snap.done:
            continue
        data = snap.done[name]
        rows = table(snap.root / name / "edits.csv")
        lines = group_summary(data, data.stage.arms)
        lines.append(
            "方案           每层换位数  未变层占比   末七占比   "
            + ("相对重采 H [95% 区间] 胜率" if name == "control" else "")
        )
        for arm in (H, *arms):
            subset = [r for r in rows if r["arm"] == arm]
            count = sum(int(r["layers"]) for r in subset)
            if count != len(data.values) * wp.N:
                raise ValueError(f"Inconsistent edit counts in {name}")
            changed, same, last = (
                sum(float(r[k]) * int(r["layers"]) for r in subset) / count for k in ("changed", "unchanged", "last7")
            )
            extra = ci(wa.contrast(data, arm, "rerank")) if name == "control" and arm != "rerank" else ""
            lines.append(f"{label(arm):14} {changed:8.2f} {same:12.1%} {last:11.1%}  {extra}")
        if name == "swap":
            degenerate = sum(int(r["layers"]) for r in subset if r["H_end_bucket"] in ("none", "all"))
            lines.append(f"末七位全选/全未选占比 {degenerate / count:.1%}，这些层无法区分近端位置身份。")
        else:
            lines.append("rerank 用原公式重采，cap8 为分母下限 8，sum64 为固定分母，no-self 扣除自身权重。")
        yield f"{name} | 实际换位相对原 H，位置占比按层和窗口汇总", lines


def pair_pages(snap):
    batches = pair_batches(snap)
    if not batches:
        return
    pairs = wa.pairs(snap.root, batches)
    n = len(batches)
    lines = [
        "I = 双组 − 单组 i − 单组 j + S；以下数值 × 0.001 nats/token。负值表示联合改善。",
        "组 " + "".join(f"{j:7}" for j in GROUPS),
    ]
    for i in GROUPS:
        cells = [f"{float(pairs[i, j]['interaction']) * 1000:+7.2f}" if i < j else "      ." for j in GROUPS]
        lines.append(f"{i:2} " + "".join(cells))
    if n == 8:
        significant = sum(float(row["q"]) < 0.05 for row in pairs.values())
        lines.append(f"78 对双侧符号翻转检验，BH q < 0.05 的组对数：{significant}。探索性，不是独立复现。")
    else:
        lines.append("批次未齐，仅描述累计均值；不提前检验显著性。")
    yield f"层组交互 | {n}/8 批，{5 * n} 个来源，矩阵只读上三角", lines
    lines = [
        "按绝对值列前 8 对，含负效应与正效应。这里的单位恢复到 nats/token。",
        "组对       均值       奇数批     偶数批       BH q",
    ]
    for i, j in sorted(pairs, key=lambda k: -abs(float(pairs[k]["interaction"])))[:8]:
        r = pairs[i, j]
        even = f"{float(r['even']):+.5f}" if n >= 2 else "      -"
        q = f"{float(r['q']):.5g}" if n == 8 else "-"
        lines.append(f"{i:02}/{j:02}   {float(r['interaction']):+.5f}   {float(r['odd']):+.5f}   {even}      {q}")
    if n >= 2:
        lines.append("留出批次  策略    每来源校准臂   选中组对    NLL    事后最优   额外损失")
        for r in weekend_stats.regret([(d.stage.rows, d.values) for d in batches]):
            test = "奇" if r["test_fold"] == 0 else "偶"
            lines.append(
                f"{test}        {r['method']:7} {r['calibration']:7}       {r['i']:02}/{r['j']:02}"
                f"    {r['nll']:.5f}   {r['oracle']:.5f}   {r['regret']:+.5f}"
            )
        lines.append("ring 和 random 各补 13 对；full 用全部 78 对。用另一半批次选组，留出损失越小越好。")
    yield "层组交互 | 方向稳定性与留出选组", lines


def pages(snap):
    yield "主检验 | 36 层与全 78 层", overview(snap)
    if "allocate" in snap.done:
        yield "基线 | 误差相对 clean 有多大？", baselines(snap)
    yield "进度与重复稳定性", audit(snap)
    yield (
        "读表说明",
        [
            "这是预填充最后 256 个目标 token 的数值诊断，单位为 nats/token；差值为前者减后者。",
            "主 KV 仍存 BF16，量化为编解码往返。不能据此推断实际显存、吞吐或下游任务表现。",
            "clean：主 KV 不量化。其他方案每层保护位置 0 和 7 个非零历史位置，共 624 行。",
            "S 固定最前 8 个位置；H 每请求每层选点；L 离线逐层模板；Q 每请求所有层共用投票表。",
            "每 6 层为一组。single 按 A，both 按 A+B，even 等距，random 固定随机。数字为组数。",
            "选中组用 H，其余组用 S。lead 共享组首层，vote 共享组内投票，数字为组宽。",
            "每个来源的多窗先取均值。macro 为域等权；胜率按来源严格胜出计算，平局不计胜。",
            "95% 区间使用原实验的分域配对来源 bootstrap，重复 10,000 次；条件于已选定规则。",
            "P95、最差、坏窗以窗口计，先平均重复。新增和修复均对照 H。主表的 H 列为 H 坏窗数。",
            "未完成的阶段只有进度，无推断。除 fresh 主检验外均属探索；仅完整层对表提供 BH 校正。",
        ],
    )
    if "scan" in snap.done:
        yield from ranking_pages(snap)
    yield from method_pages(snap)
    yield from attribution_pages(snap)
    yield from pair_pages(snap)


def width(line):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in line)


def render(snap, build=pages):
    sections = list(build(snap))
    stamp = f"{len(snap.done)}/{len(snap.plans)} 阶段"
    if snap.simulated:
        stamp = "模拟数据 | " + stamp
    result = []
    for i, (name, body) in enumerate(sections, 1):
        if len(body) > LIMIT_ROWS:
            raise ValueError(f"Page {i} exceeds screen height")
        heading = f"{i:02}/{len(sections):02} | {stamp} | {name}"
        result.append((heading, [line.rstrip() for line in body]))
    return result


def document(sections, title=TITLE):
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    text = [title, f"生成：{stamp} | 仅含已完成阶段的汇总，负的 NLL 差值有利于前者。"]
    for heading, lines in sections:
        text.append("## " + heading + "\n\n```text\n" + "\n".join(lines) + "\n```")
    return "\n\n".join(text) + "\n"


def save(path, sections, title=TITLE):
    """Never replace a non-report file; leave the last good snapshot intact on failure."""
    if path.is_symlink():
        raise ValueError("Report must not be a symlink")
    if path.exists():
        with path.open(encoding="utf-8") as f:
            if f.readline().rstrip() != title:
                raise ValueError("Refusing to replace an unrelated file")
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(document(sections, title))
            out.flush()
            os.fsync(out.fileno())
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def view(sections, index=0):
    """One page per photo. Keep a single frozen snapshot even while the queue advances."""
    while index < len(sections):
        heading, body = sections[index]
        cols, rows = shutil.get_terminal_size()
        needed = max(width(s) for s in [heading, *body]) + 1
        print("\033[2J\033[H", end="")
        print(heading, "", *body, sep="\n")
        if cols < needed or rows < len(body) + 4:
            print(f"建议调整为至少 {needed} 列 × {len(body) + 4} 行，输入当前页码重显。")
        try:
            key = input("[回车] 下一页 | b 上一页 | 输入页码跳转 | q 退出 > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if key == "q":
            break
        if key in ("", "n"):
            index += 1
        elif key == "b":
            index = max(0, index - 1)
        elif key.isdecimal() and 1 <= int(key) <= len(sections):
            index = int(key) - 1


def reopen(path, title=TITLE):
    """Reopen the saved pages without rerunning bootstrap or reading the experiment."""
    if path.is_symlink():
        raise ValueError("Expected a saved report")
    text = path.read_text(encoding="utf-8")
    if not text.startswith(title + "\n") or any(not c.isprintable() and c != "\n" for c in text):
        raise ValueError("Not a Joint-Weekend report")
    sections = []
    for section in text.rstrip().split("\n\n## ")[1:]:
        heading, body = section.split("\n\n```text\n", 1)
        if not body.endswith("\n```"):
            raise ValueError("Truncated report page")
        sections.append((heading, body.removesuffix("\n```").splitlines()))
    if not sections or any(not h.startswith(f"{i:02}/{len(sections):02} | ") for i, (h, _) in enumerate(sections, 1)):
        raise ValueError("Inconsistent report pagination")
    return sections


def main(*, title=TITLE, load=wa.snapshot, build=pages):
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--out", type=Path, required=True, help="Existing run root (read-only)")
    parser.add_argument("--view", action="store_true", help="Step through the generated pages in a terminal")
    parser.add_argument("--page", type=int, help="Show a page of the saved report without refreshing")
    args = parser.parse_args()
    root = args.out.resolve()
    path = root.with_name(root.name + "-report.md")
    if args.page is not None:
        sections = reopen(path, title)
        if not 1 <= args.page <= len(sections):
            parser.error(f"Expected a page from 1 to {len(sections)}")
        if args.view and sys.stdin.isatty() and sys.stdout.isatty():
            view(sections, args.page - 1)
        else:
            heading, body = sections[args.page - 1]
            print(heading, "", *body, sep="\n")
        return
    print("核验已完成阶段并计算配对区间，期间无需操作。", flush=True)
    snap = load(root)
    sections = render(snap, build)
    save(path, sections, title)
    print(f"已生成 {len(sections)} 页，保存在运行目录同级的 -report.md 文件中。")
    if args.view:
        if sys.stdin.isatty() and sys.stdout.isatty():
            view(sections)
        else:
            print("非交互终端。请用 --page 1 查看已保存的页面。")


if __name__ == "__main__":
    main()
