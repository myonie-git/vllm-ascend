# GLM-5.1：第 10、11 层为何敏感

只同步 `tools/sfa_ppl_probe`。沿用已验证的 W4A8 镜像、模型、Atlas A3 TP16/EP16，LI 第 5–73 层 INT8，其余 BF16。只用已分配的独占节点，在容器内单服务、单客户端运行，保持 eager、无前缀缓存、chunk 上限 1024。所有层号从 0 起，含两端。

## 启动

在独立工具目录里改好三个路径。使用新的结果目录，保留上轮 sfa-d-night-v1 不变。无需提前导出。

```bash
cd /opt/sfa_ppl_probe
export MODEL=/models/GLM-5.1-w4a8
export DATA=/bench/data/ppl-main.jsonl
export RUN=/work/sfa-mech-v1
python -B lab.py check --data "$DATA" --suite paired
python -B verify.py
python -B overnight.py --model "$MODEL" --data "$DATA" --out "$RUN" --stages mech-night --dry-run
```

应有 397 段输入、CPU_SPLIT_PASS、预演 21 项。确认空闲后在 tmux 中执行：

```bash
python -uB overnight.py --model "$MODEL" --data "$DATA" --out "$RUN" --stages mech-night --hours 9
```

九小时是可调软预算，从该目录首次启动 mech-night 起算，含停机。默认余 30 分钟不再开下一个服务，最后的 split 也不再开始新样本，已开始的工作不强杀，可能超时。同环境、同数据、同代码且确认上个服务已退出后，原命令可续跑。若获得额外时间，增加自首次启动起的总小时数。单独指定下表的阶段名则按本次启动计时。不要省略 `--stages`。

| 顺序 | 阶段 / 输出 | 设计 |
|---|---|---|
| 1–12 | m-reverse / m-wiki | Wiki 全部 141 段 × 2048，首 token 不计。全 C8、全 TQ4、仅 9–12 为 TQ4、单独量化 10/11/12/9/8/13、仅量化 10–12、9–10、10–11。 |
| 13–20 | m-matched / m-matched | Wiki 和 C4-Web 各 24 段，交替排列。全 C8、全 TQ4、仅量化 10、11、13、9–12；另测只保护 10–12 和只保护 9–25。 |
| 21 | m-split / m-split | 同一批 48 段、同一个 BF16 缓存服务，逐段跑 18 个阶段；每段完成后保存，不和原生 PPL 混算。 |

前两阶段都用真实打包，每配置一次加载内两轮。mix-rev-* 指仅指定层为 TQ4，其他层 C8；mix-drop-9 仅保护 10–12，mix-high-9-25 仅保护 9–25。先核对 16 个 rank 的 78 层绑定；看 mixed.csv 的 excess_vs_c8_nll 和 c8_gap_lost_pct。反向组合损失减两个单层损失，正数说明联合退化大于简单相加。不要跨语料相加恢复率。

后两阶段都用末尾 1024 token，历史 768，目标 256，样本由 prepare.frozen 固定，不按损失挑选。by_doc.csv 里的 nll_sampled 只计 16 个目标（目标区内从 0 起第 15、31、…、255 个），与探针相同。先看同语料同位置的 ΔNLL，再看全窗口。两次重复不是两次独立重启。

## 如何区分打分、取值和后续放大

这里只做诊断，不把共享 latent 当成可独立存储的 K、V。每段必须完整一次预填充；按 16 个 rank 的逐阶段回执核对层覆盖。若分块、绑定或数值异常，停止排查，保留前两阶段的原生结果。

1. clean 和 repeat：同一输入两次干净写入，测重复噪声。取第 8–13 层的所有 rank，其余层只取 rank 0。固定干净 Q 和 LI 因果可见集合，CPU FP32 复算。在 local.csv 查看 replay_vs_bf16_rel_l2、权重总变差 attn_tv、有效键数、Top-1 切换率以及是否集中在首 8 个、当前、前一或同一历史位置。top1_reuse 为每个头最常命中的位置占比再取平均。
2. 分别干预第 10、11、13 层，13 为对照。令 Z 为干净 latent，Z' 为 TQ4 往返结果，P/P' 为用干净/往返 latent 及对应 RoPE 算出的权重。只在 16 个计分目标的前一位置，所有 rank 将下表增量加到该层实际 BF16 Attention 输出（V 上投影前），后续层照常执行。

| phase | 增量或操作 |
|---|---|
| k-i | (P' − P)Z，只改打分 |
| v-i | P(Z' − Z)，只改取值 |
| kv-i | P'Z' − PZ，联合改变 |
| full-i | 仅该层全部位置写 Fake-C4，非稀疏位置注入，也非原生打包 |

比较 scores.csv 的 delta_sampled（各组减 clean），结合 local.csv 的 local_k_rel_l2、local_v_rel_l2、local_kv_rel_l2 与 drift.csv 中各观察层的前向漂移。hidden 是进入 SFA 的隐藏状态，不是本层处理后的输出。先核对重复噪声与回放偏差，再看 K/V 差异和 13 层对照。不要把局部 L2 相加当作最终 NLL，也不要把 full 与 kv 的差异都归到算子。

最后只在 full-10 的基础上保护历史中的 8 个位置，同时恢复 latent 和 PE。first / recent / random / prefix 分别选开头、历史末尾、可复现随机、按历史注意力质量排序的前八。prefix 仅用干净历史 query 127、255、383、511、639、767 对可见历史的权重，汇总所有 rank 后选同一组位置，不用目标数据。比较完整窗口 nll_window；这是离线选择上限的探索，不是在线存储或加速收益。

## 一次整理两轮数据

在实验停止后执行；以下只是绿区内整理，路径按实际替换。指定全新的审核目录，旧目录只读。

```bash
python -B review_mech.py --run "$RUN" --previous /work/sfa-d-night-v1 --out /work/sfa-review-v1
```

只复制两轮清单中的 CSV，另外生成 contrasts.csv。按语料配对，同一段两轮先平均，按段有放回重采样 1000 次估计 95% 区间。gain 为正表示收益，minus 为前减后。缺文件会提示，未跑完时注意样本数。人工审核并按规定脱敏后再一次性导出；不要携带 JSON、原文、token、激活、权重、服务日志或整个结果目录。
