# Joint-Factor：首位以外的 7 个位置，需要逐请求、逐层选择吗？

接续 [joint-dynamic](DYNAMIC.md) 的正式实验。固定 78 层，每层位置 0 加 7 个非零历史位置做 INT8 往返，其他主 KV 做 Fake-C4，缓存均按 BF16 存储。LI 5–73 层 INT8，其余 BF16。只计末 256 个目标的 prefill NLL；不是原生混合打包、实测显存、吞吐或生成质量。

## 1. 绿区准备和旧数据核验

只取本提交的 tools/sfa_ppl_probe 到独立副本。不替换后端、不改旧目录。沿用原容器、权重、TP16/EP16、单客户端 eager、chunk 1024、禁用前缀缓存。先确认 16 卡及 18081 端口空闲。沿用绿区已有的受控 agent.jsonl，不再采集会话。以下按实际路径填写。

```bash
cd /opt/sfa-factor
umask 077
export MODEL=/models/GLM-5.1-w4a8
export DATA=/bench/data/ppl-main.jsonl
export AGENT=/work/sfa-input-v1/agent.jsonl
export OLD=/work/sfa-dynamic-v1
export SMOKE=/work/sfa-factor-smoke-v1
export RUN=/work/sfa-factor-v1
export UNTIL=2026-12-18T22:30:00+08:00
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B lab.py check --suite joint-factor --data "$DATA" --agent-data "$AGENT" \
  --dynamic-run "$OLD" --prior-out /work/sfa-factor-prior-v1
python -B verify.py
```

OLD 指向 2ae4d1b0a 的正式输出根，含 protocol.json、joint-dynamic/rankings/、各阶段 by_doc.csv、done.json 和 scores/hybrid8/，不是冒烟目录或 23 表导出包。检查 original file、358 个窗口、8,203 条评分、358/358 份排名、缺失 0、CPU_JOINT_PASS / CPU_IMPORTANCE_PASS 和其余 CPU 检查。工具校验原输入、排名、旧 H 请求掩码与评分，以及五阶段所有配置和轮次；不依赖旧服务正常退出才写入的顶层完成标记。正式加载前还会检查原模型清单、后端版本与源码指纹。

--prior-out 仅做 CPU 复核，目录必须全新；重复检查时可省略。原始数据或掩码冲突就停。只有排名文件缺失时，优先恢复原件；经确认后才给 check/run 同时加 --reprobe-missing，在新目录对需要的历史补采，保存来源，不改旧数据。主测与复核最多用到 313 个评分窗口和 29 个只供校准的长历史。补采产生新排序版本，不能当作原排名复现；冒烟与正式目录独立。

## 2. 按顺序运行

在同一 tmux 环境先冒烟。按实际机时调整带时区的 UNTIL，预留 30 分钟；示例为北京时间 12 月 18 日 22:00 起不发新请求，已发请求自然结束。

```bash
python -uB lab.py run --suite joint-factor-smoke --model "$MODEL" --data "$DATA" \
  --agent-data "$AGENT" --dynamic-run "$OLD" --out "$SMOKE" --timeout 1200 --until "$UNTIL" --resume
```

检查 C4、Agent 各 2 个窗口，smoke/done.json、smoke/by_doc.csv 的 24 行、16 个 rank 绑定和每块掩码回执。出现进程组未退出告警时，先查存活进程、卡占用和端口；不要盲杀、补写标记或并发启动。确认冒烟数据完整、服务释放后再运行：

```bash
python -uB lab.py run --suite joint-factor --model "$MODEL" --data "$DATA" \
  --agent-data "$AGENT" --dynamic-run "$OLD" --out "$RUN" --timeout 1200 --until "$UNTIL" --resume
```

factor2：236 个短窗口 × 6 臂 × 2 轮 = 2,832；confirm：48 个新 C4 窗口和 29 个书/代码 8K 新目标 × 6 × 2 = 924。合计 3,756 次，另计冒烟 24。按语料交错，窗口内轮换首臂、第二轮逆序。检查日志中的进度和评分耗时估计（不含加载或报告）。按请求断点保存，只汇总完整阶段；停服后用同目录、同代码、同输入、同命令续跑，仅按获批时间修改 UNTIL。阶段 done.json 与服务关闭后写入的 joint-factor/done.json 分开核对。

| 代号 | arm | 选点 |
|---|---|---|
| 参照 | clean | 主 KV 全 BF16，不计等预算 |
| S | static8 | 固定位置 0–7 |
| G | template-global | 同语料同长度校准，所有层一张表 |
| L | template-layer | 同语料同长度校准，逐层一张表 |
| Q | request-shared | 当前请求，全部层投票共享一张表 |
| H | hybrid8 | 当前请求，逐层用该层的排名 |

每层从 Top-32 删除 0 后取前七个位置，每个位置一票。G/L/Q 汇总各自范围，按票数降序、同分位置升序取 7 个，再加位置 0。同一来源内窗口先平均，来源等权。仅使用历史，不读取目标分数来选位置。Q 仍需 78 层的排名，不能据此声称已经省掉在线排序。

按语料对规范化来源 ID 的 SHA256("factor-v1:" + ID) 排序后轮流分四折。书、仓库、会话的同源目标及不同长度锁在同折；Wiki/C4 按窗口 ID。G/L 在其他三折校准。额外 C4 窗口仅用原 main2 校准；8K 新目标只用 main8 的其他三折。旧 holdout 已看过，且长窗口不是新书或新仓库，只作复核。

## 3. 一次审核回传

```bash
python -B review_mech.py --factor --run "$RUN" --out /work/sfa-factor-review-v1
```

完整正式队列预计 10 张 CSV，检查各阶段 done.json 与 by_doc.csv 评分行数，关闭告警另记。审核后仅集中一次回传汇总与执行版本、完整性说明。严禁携带输入、逐请求结果、排名、掩码、日志或运行副本。

- prior/paired.csv：旧 shuffle8 − H、H − S，以及第一轮的 32 位与 8 位跨阶段对照。短主测合并 1/2/3，长主测合并 1/3，旧 holdout 合并 1/2。错配借用了其他样本，区间只作描述。nonzero.csv 去掉首位后看跨请求、相邻层重合和首尾分布。
- prior/transfer.csv：旧 static8/H/dynamic8 三选一；2K 五域、8K 三域及 2K → 8K。按同一域各长度共有来源抽 8 个校准单位，其余测试，2,000 次随机拆分。混合和留一域同样共 8 个单位。vs_target_calibration 为目标留出上迁入规则相对目标自己校准规则的 NLL 差，正值更差。迁移选择规则，不复制别人的位置。
- 各阶段 summary.csv、contrasts.csv、tails.csv：先看 confirm 的 H − L、H − Q 和交互 H − L − Q + G，负值表示损失降低或二者联合收益更大。两轮先平均，配对差按来源 Bootstrap 10,000 次，factor2 另报五域等权 macro。模板已冻结，区间不包含重训不确定性。候选 − H 的区间上界低于 0.003 nats/token，且未新增相对 clean 劣化超过 0.05 的窗口才标为 screen；只是筛选，不是正式等效结论。factor2/recheck.csv 只作旧异常窗口复现诊断。

可选后续：仅当 H 优于 L、Q 且确认继续时，在新目录将正式命令的 suite 改成 joint-factor-core。跨服务重测 L、H 和仅第 10–12 层用 H、仅其余层用 H 两个组合，未用 H 的层使用 L。五域各 12 个来源各一个窗口 × 4 臂 × 2 轮 = 480 次，单独审核该目录的 3 张表。不自动执行。
