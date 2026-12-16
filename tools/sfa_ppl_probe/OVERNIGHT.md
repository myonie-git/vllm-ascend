# SFA-TQ4：单机夜跑顺序与结果回传

适用 GLM-5.1 W4A8、原生 vLLM-Ascend、单机 A3 TP16/EP16。只在已分配的节点内运行。无需下载数据，不会重置卡、启动定时器或终止别人的任务。按 [README](README.md) 使用容器已有的镜像、权重和 LI 适配。不要把这里的整个仓库装进容器，只复制本目录。

## 先看已有结果（无需 NPU）

原来的 wiki 结果目录要有 `protocol.json`，以及 bf16、fake、real 的 `done.json` 和 `rep-*/items/*.json`。只有截图、summary.csv 或 by_doc.csv 不足以分析逐 token 损失。原目录只读，**不要在旧结果目录用新版 run --resume**。

```bash
cd /opt/sfa_ppl_probe
export MODEL=/models/GLM-5.1-w4a8
export DATA=/bench/data/ppl-main.jsonl
export OLD=/work/sfa-ppl/wiki
export NIGHT=/work/sfa-ppl/night-v2
python -B analyze.py --out "$OLD" --dest "$NIGHT/previous-analysis"
```

替换为容器实际路径。若单独做完此步，下面的夜跑可省略 `--previous "$OLD"`。缺少旧逐 token 文件时也省略它，新 reference 会重建一套。

## 一晚怎么跑

在同一个前台会话、同一套环境中运行。先检查任务列表，再开始。默认一条请求并发，禁用前缀缓存，eager。输入沿用含 WikiText-2 和 C4 英文网页的完整 ppl-main.jsonl。

```bash
python -B overnight.py --model "$MODEL" --data "$DATA" --out "$NIGHT" --dry-run
python -B overnight.py --model "$MODEL" --data "$DATA" --previous "$OLD" --out "$NIGHT" --hours 8
```

| 顺序 | 阶段 | 测什么 | 启动次数 | 优先看 |
|---|---|---|---:|---|
| P0 | previous-analysis | 离线分析已完成 141 段 | 0 | 高置信 token 翻转和损失集中度 |
| P1 | reference | Wiki 141 段，bf16、fake、real 各 2 轮 | 3 | 新基线、同服务重复波动 |
| P1 | controls | 同一协议补 fake-rot、c8、stock 各 2 轮 | 3 | 旋转域、C8 和原生 BF16 对照 |
| P1 | context | Wiki 和网页各等间隔取 24 段；另做 Wiki 标点配对。bf16、real、c8、fake 各 1 轮 | 4 | 相同目标、不同历史的量化代价 |
| P2 | layers | Wiki 上恢复随机 13 层，再依次恢复六组连续 13 层，各 2 轮 | 7 | 相同保护预算下的恢复率 |
| P3 | chunk | Wiki 全量，chunk 上限 2048，bf16、fake、real 各 2 轮 | 3 | 与 reference 的 1024 上限对比 |

全套最多启动 20 次服务、5,472 条请求，不保证一晚跑完。两轮复用同次加载，不等于两次独立重启。时间有限时先保住 P0、P1；只有约两小时可加 `--stages reference controls`，已完成后用原输出目录跑全套。只做分层时用 `--stages reference layers`。按表的顺序执行，不按参数排列顺序执行。

- 每个 profile 落盘后更新汇总。失败即停，修正外部环境问题后重跑同一个命令，跳过已完成项、续跑未完成样本。换模型、代码、样本或协议时换新目录。断点续跑会跨模型重启，要标注。
- 每次执行从零计时。默认剩余不足 30 分钟时不启动下一组，可用 `--reserve-minutes 45` 加大余量。**软预算，不中断正在跑的组**；严格的机时窗口请提前留足余量。脚本打印每组实耗时。
- 分析脚本只读取本地结果。夜跑不读取聊天记录。缺少本地 tokenizer.json 时可在首次跑 context 前加 `--no-punct`。同一轮不要变更选项或手改 controls.jsonl。
- 若 reference 重复波动已接近跨配置差距，先排查复现性。出现 rank 审计或输入不一致时停止，不跳过异常条目。

## 读数与回传

先看 `previous-analysis/` 和 `wiki/analysis/`。ΔNLL = log p(真实 token | 基线) − log p(真实 token | 对照)，单位 nats/token，正数表示对照更差。分别计算两轮，不能把重复轮当独立样本。

| 文件 | 读法 |
|---|---|
| confidence.csv | 按基线对真实 token 的概率分桶，边界为 0.1、0.5、0.9、0.99，左闭右开，最后含 1。correct_to_wrong 指真实 token 从第 1 名掉出；缺失 rank 不算对错。Top-1 一致率不是准确率。 |
| concentration.csv | 按目标位置总数取前 1%、5%、10%，只累计正 ΔNLL，分母是所有正增量之和；另看样本内连续变差的最长长度。 |
| position.csv | 按目标 token 的绝对位置每 128 个一桶。首 token 不打分；位置 t 的概率来自 t−1。不能用两半不同目标直接推断长上下文因果效应。 |
| agreement.csv | Fake 和 Real 相对同一基线的 ΔNLL，报告逐 token、逐样本 Pearson、Spearman 和最大损失位置交集比例。共享基线可能抬高相关性，不能据此断言分层策略排名也相同。边界并列或相关性无定义时相应列留空。 |
| recovery.csv | 在 wiki 或可选混精目录，恢复率 = (NLL_fake − NLL_策略) / (NLL_fake − NLL_bf16)。分母非正留空，负恢复率表示更差。 |

- `wiki/pairs.csv` 先比较同组两轮，再看 bf16/stock、fake/fake-rot、fake-rot/real；看列名，方向是右减左。需要以另一配置为基线时用 `python -B analyze.py --out "$NIGHT/wiki" --dest "$NIGHT/rot" --profiles bf16 fake-rot real`。
- `context/summary.csv` 里对每个历史长度分别计算 real − bf16 和 real − c8 的 NLL 差；再比较长短历史的差值。original 与 punct 用同一目标，只改历史中间的一个独立标点 token，找不到标点则成对跳过。差异不能单独证明训练污染。
- `wiki/recovery.csv`：restore-0 至 restore-5 分别保护 0–12、13–25、26–38、39–51、52–64、65–77 层；restore-random 固定种子 17，层号保存在 plan.json。Fake 恢复实验走 BF16 缓存，只验证精度，不测显存和速度。
- 优先回传上述聚合表和各组 summary.csv、pairs.csv、阶段耗时。仅按内部规定回传已批准的汇总，不要外发生成的 JSONL、items、日志、模型路径、凭据、运行副本或原始 token。

## 另备数据后再做

这些实验不在默认队列。只接受已经人工审查、脱敏且允许在目标环境使用的本地 JSONL。不要把私人记录或可还原的 token 加到 Git。下面只有格式示意，示意文字长度不够实际运行。

### 同义改写和实体替换

每行是一段目标及其多个前缀。使用相同的键，每行至少一个对照，实体替换不要破坏目标中的事实一致性。每个版本取前缀最后 1792 个 token，并在**同一目标**的前 256 个 token 上计分。只改历史，不要把目标一并改写。

```json
{"prefixes":{"original":"原始上文","rewrite":"同义改写","entity":"实体替换"},"target":"共同目标"}
```

```bash
python -B prepare.py edits --data "$EDITS" --tokenizer "$MODEL/tokenizer.json" --out "$NIGHT/edits.jsonl"
python -B lab.py run --model "$MODEL" --suite windows --data "$NIGHT/edits.jsonl" \
    --out "$NIGHT/edits" --profiles bf16 c8 fake real
```

### 真实多轮对话

每行为一个独立预测点。先按会话来源和共享历史去重；同一会话的多个预测点不是独立样本。history 中的 text 由提供者保留好分隔符，分段编码后拼接，无隐式聊天模板。role 只作标签，不作为额外模型输入。不要提供隐含推理、原始会话数据库或未审查的工具结果。

```json
{"history":[{"role":"user","text":"需求"},{"role":"assistant","text":"回应"},{"role":"code","text":"代码"}],"target":"下一条可见回答"}
```

```bash
python -B prepare.py agent --data "$CLEARED" --tokenizer "$MODEL/tokenizer.json" --out "$NIGHT/agent.jsonl"
python -B lab.py run --model "$MODEL" --suite windows --data "$NIGHT/agent.jsonl" \
    --out "$NIGHT/agent" --profiles bf16 c8 fake real
```

默认上文 2048、8192、16384，末尾固定评估回答的前 256 个 token。可用 `--history 2048 8192` 调整；长度不足、重复目标会报错，避免不同长度用不同样本。score_from 是**第一个计分位置**，新窗口 items 只保存计分段的数组。

### 按语义恢复（实验性）

先在同一批都含所需角色的历史上跑随机、最近和角色保护。也可选 keep-assistant、keep-tool、keep-code、keep-decision。每个窗口必须含所选角色；角色范围可以标注工具或决策文本，但要基于历史信息，不得使用目标答案选择。

```bash
python -B lab.py run --model "$MODEL" --suite windows --data "$NIGHT/agent.jsonl" \
    --out "$NIGHT/agent" --profiles keep-random keep-recent keep-user --resume
```

预算为每层 floor(历史长度 / 5) 行。每组先保护指定角色，超过预算按同一个随机顺序抽取，不足则随机补齐。by_doc.csv 中 kept 是预算，preferred 是优先选中的行数；占比太低时不宜解释为纯角色效应。历史之外仍走 Fake-C4。仅供专用节点、单服务单客户端、串行、eager、无前缀缓存的诊断，禁止外部流量。每次请求先更换本地位置掩码并核对 16 个 rank 的读取回执。BF16 容器和额外文件交互不能用于推断原生混精的显存或速度。
