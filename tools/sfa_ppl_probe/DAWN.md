# 联合混精续跑：长文、代码、对话和前缀移位

只同步本工具目录，在仓库外使用独立新副本。不要替换正在跑的 joint-night 文件、服务和结果。沿用同一台独占 A3、旧镜像、权重、LI 5–73 INT8、TP16/EP16、eager、chunk 1024、单客户端和关闭前缀缓存。在 BF16 存储的 Fake-C4 诊断路径上量化主 KV，测固定输入 prefill PPL，不测实际缓存压缩率、速度或生成质量。

## 启动

先把加密样本放到允许使用的节点，交互式输入另行交付的口令。只在受控、仓库外的私有目录解压。token ID 可以还原文本，解压数据、原始输出和日志不要外传。若环境没有 7z，可在获准的中转环境先解压并按规定转入。以下示例的时间为北京时间，换日期时显式更新。

```bash
cd /opt/sfa-dawn
umask 077
export MODEL=/models/GLM-5.1-w4a8
export DATA=/bench/data/ppl-main.jsonl
export OLD=/work/sfa-joint-v1
export RUN=/work/sfa-dawn-v1
export PRIVATE=/work/sfa-input-v1
mkdir -m 700 "$PRIVATE"
7z x agent-v1.7z -o"$PRIVATE"
export AGENT="$PRIVATE/agent.jsonl"
python -B lab.py check --suite joint-dawn --model "$MODEL" --data "$DATA" --agent-data "$AGENT"
```

可用完整的 ppl-main.jsonl 或其 .gz 版本。预期 670 个窗口、5036 个串行请求，冻结输入 SHA256 为 `a2ba0dfd90d08ac3d318b04e1a17eeee963506681a56bf196a5cd224312e1ec0`。提前核对模型 tokenizer.json 的 SHA256 为 `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d`。不一致先排查。若没有可用会话包，两条命令都去掉 --agent-data 和它的值，仅跑公开语料，使用另一新目录；不自动读本机会话或替换为合成数据。

旧 joint-night 已启动后，可在独立 tmux 里提前挂下面的命令：

```bash
python -uB lab.py run --suite joint-dawn --model "$MODEL" --data "$DATA" --agent-data "$AGENT" \
  --after-joint "$OLD" --wait-joint --until 2026-12-17T09:00:00+08:00 --out "$RUN" --resume
```

等待时只做输入检查并每 30 秒看旧目录。旧队列四个正式阶段各自的服务退出后才有完成标记。未齐则等待到软停，绝不接管旧服务。新服务同样核对 16 个 rank 的绑定、分块位置和掩码回执；认证失败、端口忙或服务异常时停下排查。固定预留 30 分钟，08:30 后不启动新请求，不强停当前请求。每个完成的配置写汇总，未完成子阶段保留逐请求断点。续跑先确认旧进程已退出，用同一输入、工具和目录，必要时更新截止时间。不要并发启动两份。

## 队列与统计

| 阶段 | 内容 | 请求数 |
|---|---|---:|
| long2 | 13 本 PG-19、16 个代码仓库，每份 4 个 2048 窗口 | 696 |
| agent2 | 24 段，历史 2048 | 240 |
| long8 | 同目标，窗口 8192 | 696 |
| agent8 | 16 段，历史 8192 | 160 |
| prefix | Wiki、C4-Web 各 24 段 × 7 种等长历史 | 2016 |
| agent16 | 4 段，历史 16384，仅探索 | 40 |
| repeat | long2 和 agent2 同服务复测 6 个共有配置 | 840 |
| long16、long32 | 每份长文首个目标，窗口 16384、32768 | 各 174 |

固定评分末 256 个 token，long 的窗口长度含目标，agent 的历史长度不含目标。文档按 ID 排序，每个四分段末尾取目标，窗口互不重叠。只在同一目标上比较不同历史长度。所有层号和位置从 0 开始。

- long 及 repeat：clean、fake、core-first8、core-random8、all-first8、core-c8-first8。core 为第 10–12 层。c8 只做 INT8 块量化再还原，不是原生混合缓存；其他保护行使用 BF16。见 [JOINT](JOINT.md)。
- agent：额外保护最近 8 个位置、最近 8 个用户或助手位置、消息开头共 8 个位置（从最近消息开始轮流取）。历史里带文本角色分隔符，不套模型聊天模板。只取可见用户和最终回答，过滤并跳过不合格轮次，做引用、路径等替换；每个会话只取一个目标，不拼接会话。它测的是清洗后历史预测下一条最终回复的 PPL，不是完整工具轨迹。每行是一个最长窗口，含匿名 id、prompt_token_ids、meta 下的 cohort、score_from 及连续的 [role, start, end) 区间。
- prefix：原样、替换开头 8 个、前插 8 或 32 个、在位置 8 插入相同的 8 或 32 个作对照、固定 8 个聊天前缀。插入时从位置 512 删去等长内容，保留紧邻目标的历史和目标绝对位置。每个版本分别测 clean、fake、core-first8、core-next8、core-at32、core-random8。前插后，原首 8 个位置移至 8 或 32；比较保护新位置 0 与保护移位后的原文，不能直接跨版本比较 PPL。

## 汇总

```bash
python -B review_mech.py --dawn --run "$RUN" --out /work/sfa-dawn-review-v1
```

停服后整理到新目录，满跑 19 张 CSV。summary 的 docs 计窗口；contrasts 按文档或会话聚类做配对 Bootstrap，优先看绝对 NLL 差和区间。matched.csv 用共同目标比较各自相对 clean 的额外 NLL，包含移位减对照、长减短、复测减初测。缺失阶段不推断。只在审核后合并上轮的汇总导出一次。
