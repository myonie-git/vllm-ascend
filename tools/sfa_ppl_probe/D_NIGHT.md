# GLM-5.1 主 KV：第 9–12 层九小时实验

目标是分别验证单层是否足够、去掉哪层损失最大、只量化这些层会不会恶化、增加保护范围是否划算。前 35 次加载是原生打包 PPL，最后一次是独立的小样本机理采集。不要把三种口径（真实混精、早期恢复、机理探针）合并。

## 绿区启动

只同步本仓库的 `tools/sfa_ppl_probe` 到容器独立目录，沿用上轮镜像和已分配的单台 A3（16 卡），无需切换安装的后端。保持单服务、单客户端，确认本机 18081 端口空闲。建议在已有 tmux 中前台执行。替换路径，使用**新结果目录**，不要复用 sfa-mixed-v1。

```bash
cd /opt/sfa_ppl_probe
export MODEL=/models/GLM-5.1-w4a8
export DATA=/bench/data/ppl-main.jsonl
export RUN=/work/sfa-d-v2
python -B lab.py check --data "$DATA" --suite paired
python -B overnight.py --model "$MODEL" --data "$DATA" --out "$RUN" --stages d-night --dry-run
```

输入应含 141 段 WikiText-2 和 256 段 C4-Web，每段 2048 token。预览应有 36 项，不加载模型、不消耗预算。正式运行：

```bash
python -uB overnight.py --model "$MODEL" --data "$DATA" --out "$RUN" --stages d-night --hours 9
```

- 九小时是**软预算**，从本目录首次正式启动 d-night 起算，含停机时间。默认剩余 30 分钟时不再启动下一组，不强停在跑的服务，可能超时。若必须提前交机，增大 `--reserve-minutes` 并留人确认退出。要跑完 36 项，平均每项约需控制在 14 分钟内，实际以日志为准。
- 同协议中断先确认自己的服务已退出，原命令续跑；已完成的组跳过，未完组按样本续跑。重新分到机时后，如需延长 d-night，`--hours` 传自首次启动起的总小时数。更换代码、模型、后端、输入或计分设置必须新开目录。
- 只补某阶段可把 `d-night` 换成下表阶段名，按表中顺序运行；单独选阶段的预算从这次调用起算。只跑主实验可指定 `--stages d-context d-base d-single d-reverse d-leave d-extend d-pairs`。不要省略 `--stages`，默认队列是旧实验。
- 默认有标点对照，需本地 tokenizer.json；无此文件时，从第一次开始显式加 `--no-punct`。启动或绑定检查失败会停止，记录首个错误、阶段和配置，不绕过检查。

## 实验顺序

W4A8、TP16/EP16、eager、无前缀缓存、chunk 上限 1024。LI 固定为第 5–73 层 INT8，其余 BF16。下表只改变主 SFA KV，层号从 0 开始、包含端点。

| 序号 | 阶段 | 配置 |
|---|---|---|
| 1–5 | d-context | D（9–12 C8）、全 C8、全 TQ4、H（0–25 C8）、G（0–12 C8） |
| 6–9 | d-base | D、全 C8、全 TQ4（real）、全 TQ4 入口对照（mix-tq4） |
| 10–13 | d-single | mix-only-i：仅 i 为 C8，i 依次为 9、10、11、12 |
| 14–19 | d-reverse | mix-rev-a-b：**仅 a–b 为 TQ4**，其余 74 层 C8。依次 9–12、13–16、5–8、0–3、40–43、74–77 |
| 20–23 | d-leave | mix-drop-i：仅 D 中除 i 以外的三层为 C8 |
| 24–29 | d-extend | H、mix-high-a-b：仅 9–25、13–25、9–15、9–18、9–21 为 C8 |
| 30–35 | d-pairs | mix-pair-i-j：仅 D 中两层为 C8，六种组合 |
| 36 | d-probe | 单独加载 BF16 存储探针，详见下文 |

d-context 复用固定末尾 256 个计分 token，在 Wiki 和 C4-Web 各选 24 段，历史为 128、512、1024、1792，另有标点对照，每配置一轮。第 6–35 项统一用 141 段 Wiki，首 token 不计分，每配置一次加载内两轮。不是两次独立重启。

## 读表与回传

每个原生配置跑完会更新本目录 CSV。只回传经批准的脱敏 CSV，不要带回原始 ID 序列、激活、权重、运行副本和整份日志。

- `d-wiki/mixed.csv` 与 `d-context/mixed.csv`：沿用[混精口径](MIXED.md)。c8_gap_closed_pct 是 (real − 本组) / (real − c8) × 100%，反向实验看 c8_gap_lost_pct，即 (本组 − c8) / (real − c8) × 100%。均按同轮同语料 NLL 计算，缺失或非正分母留空，不截断。excess_vs_d_nll 为本组减 D。理论字节不含 LI、对齐与页填充，不是实测显存。
- `d-wiki/d_effects.csv`：单层收益 = mix-tq4 − only-i；去一层代价 = drop-i − D。正数表示保护该层有益。16 个同入口掩码全部跑齐才计算 Shapley：对 4 层的所有加入顺序取平均边际收益，四项之和为 mix-tq4 − D，不是 real − D。空白不是零。
- 两目录的 `summary.csv`、`pairs.csv`、`by_doc.csv`：检查入口差、同配置波动与逐段配对。PPL 不代表生成质量或吞吐量。
- `d-probe/layer_stats.csv`：8 段 quick 各取前 1024 token。每段一次干净写入、一次干净重测、一次 Fake-C4，使用同一服务、BF16 缓存，检查每次 16 个 rank 的层覆盖。只统计 rank 0；每条样本完成三遍才落盘，失败只需续跑本阶段。

探针的 kv 指 512 维 latent（PE 另计）；outlier 为绝对值超过本层本段 6 倍 RMS 的元素比例。只在末位置，固定干净的 Q 和实际可见稀疏索引，用 CPU FP32 重算量化前后权重峰值、总变差距离 attn_tv 和局部输出误差 local_attn_rel_l2。repeat/fake 两组分别对照第一遍，比较末位置的 SFA 输入隐藏状态和 V 上投影前输出的相对 L2，包含上游和索引变化。探针需要单块完整预填充，只用于定位线索，不代表真实打包内核逐位误差。
