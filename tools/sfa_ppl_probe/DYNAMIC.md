# 今晚：按注意力逐层选 KV 行，能否超过固定首位？

只检验 DiffKV 式重要性排序对 GLM-5.1 主 KV 混精的价值。相同层数、相同高精度行数、相同目标，比较固定位置、按请求排序、锚定 0 再排序和错配排序。这不是 DiffKV 完整复现，不拆分共享 latent 的 K 和 V，不做剪枝、在线降档或原生混合打包。与 [joint-day](DAY.md) 相同：BF16 存储、INT8 或 TQ4 编解码往返、prefill-only NLL/PPL。不能据此报告显存、吞吐或生成质量。

## 绿区执行

从 GitHub 的 `codex/sfa-tq4-ppl` 指定提交取 `tools/sfa_ppl_probe` 到独立新副本。沿用已验证的容器、权重、完整公开语料和绿区已有的受控 agent.jsonl（2K 24 份、8K 16 份），不重新采集或解密。确认分配的 16 卡和端口 18081 空闲，不替换系统包，不并发运行其他服务。下列路径按实际调整，用同一个 tmux 环境：

```bash
cd /opt/sfa-dynamic
umask 077
export MODEL=/models/GLM-5.1-w4a8
export DATA=/bench/data/ppl-main.jsonl
export AGENT=/work/sfa-input-v1/agent.jsonl
export SMOKE=/work/sfa-dynamic-smoke-v1
export RUN=/work/sfa-dynamic-v1
export UNTIL=2026-12-18T09:00:00+08:00
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B lab.py check --suite joint-dynamic-smoke --data "$DATA" --agent-data "$AGENT"
python -B lab.py check --suite joint-dynamic --data "$DATA" --agent-data "$AGENT"
python -B verify.py
```

检查 original file、8 和 358 个输入、88 和 8,561 次请求，CPU_JOINT_PASS、CPU_IMPORTANCE_PASS 及其余 CPU 检查全通过后，先跑：

```bash
python -uB lab.py run --suite joint-dynamic-smoke --model "$MODEL" --data "$DATA" --agent-data "$AGENT" \
  --out "$SMOKE" --timeout 1200 --until "$UNTIL" --resume
```

冒烟用 Wiki、Agent 短窗口和代码、PG-19 长窗口各 2 个，8 次排序 + 80 次评分。检查 `smoke/done.json`、`smoke/by_doc.csv` 的 80 行及 `smoke/timing.csv`、`smoke/selection.csv`。要求 16 个 rank 绑定及每块位置回执通过，排序哈希一致，最大回放相对 L2 ≤ 0.05；异常就停，不放宽阈值。检查主机内存余量，8K 历史重放按每卡约 0.7 GiB 的 BF16 KV 暂存另计。记录 Smoke projection（不含服务加载、汇总的粗估，不保证跑满）。确认服务退出后再跑正式队列：

```bash
python -uB lab.py run --suite joint-dynamic --model "$MODEL" --data "$DATA" --agent-data "$AGENT" \
  --out "$RUN" --timeout 1200 --until "$UNTIL" --resume
```

冒烟、正式各加载一次模型，TP16/EP16、单客户端、eager、禁用前缀缓存、chunk 1024、LI 第 5–73 层 INT8 其他 BF16。不加 `--graph` 或 `--repeats`。北京时间 12 月 18 日 08:30 起不再发新请求，已发请求正常收尾。只在确认服务、端口和设备都已释放后续跑；同一命令、目录与输入，只按获批时段修改 UNTIL。若出现进程组未退出告警，检查存活进程、端口和卡占用，不盲杀、不并发重启。阶段标记在服务退出前写入；整轮标记 `$RUN/joint-dynamic/done.json` 在正常退出后才写入。单独说明关闭异常，不手填标记或补造数据。

## 阶段与打分

| 优先级 | 阶段 | 窗口 | 排序 | 评分（配置 × 轮） | 合计 |
|---|---|---:|---:|---:|---:|
| P0 | main2 | 236 | 236 | 4720 (10 × 2) | 4956 |
| P0 | main8 | 45 | 45 | 900 (10 × 2) | 945 |
| P1 | third | 281 | 0 | 1124 (4 × 1) | 1124 |
| P1 | holdout | 77 | 77 | 616 (4 × 2) | 693 |
| P2 | wide | 281 | 0 | 843 (3 × 1) | 843 |

main2：Wiki 和 C4-Web 各 48、PG-19 52、代码 64、Agent 24。main8：匹配末 256 个目标的 13 本书、16 个仓库、16 个会话。公开语料 2K/8K 含目标，Agent 指历史长度。holdout 是额外 48 个 C4 窗口及同一批书和仓库在全文 3/8 处结束的 29 个新 8K 窗口，不代表未见过的书和仓库。

每个窗口只用未量化主 KV 的历史单独发一次排序请求，不送目标。各层用历史最后 64 个 query、实际 LI 稀疏索引和因果掩码做 CPU FP32 回放。对位置 i，在每个头上累加注意力并除以 min(64, 历史长度 − i)，因果可见但 LI 未选中记 0。对所有头及 TP rank 取最大分，同分优先小位置；另按所有头的平均概率统计 top8 质量。冻结每层前 32 名，各轮共用。打分时重放完整历史和目标，所有保护位必须在历史内。这使用完整历史回看更早位置，衡量离线潜力，不等于在线可实现的收益。

- main2/main8：clean 全 BF16，fake 全 Fake-C4。其余各组在全部 78 层选定的行做 INT8 往返（latent 按 128 维分块，PE 保持 BF16），未选行走 Fake-C4。
- static1/static8 固定保护首 1/8 行；dynamic1/dynamic8 按本层排序取 1/8 行，不强制保 0。
- hybrid8 固定 0 加其余最高 7 行；shuffle8 使用同语料同长度另一文档的同层 hybrid8；random8、recent8 分别为 0 加固定随机 7 行或最近 7 行。
- third 在主样本上用原排名重测 static8、hybrid8、dynamic8、shuffle8，写入第 3 轮；holdout 在新目标上复核这四组。wide 在主样本上比较 static32、hybrid32、random32。没有 clean/fake 的阶段只比较直接配对差。

## 审核和一次回传

```bash
python -B review_mech.py --dynamic --run "$RUN" --out /work/sfa-dynamic-review-v1
```

停服后使用新的审核目录。满跑检查 358 份本地排名、各阶段 done.json 和 by_doc.csv 行数（只对照评分列，不含表头），共 8,203 次评分。审核目录应为 23 张汇总 CSV。未跑满时保留断点并注明阶段和缺项，不能只凭表数判定完成。只将审核通过的汇总一次回传，不带原文、token、会话、排名、逐样本明细、日志或运行副本。

优先看 paired3 和 holdout 的 hybrid8 − static8、hybrid8 − shuffle8 以及 dynamic8 − static8。负值表示前者更好。contrasts.csv 给出配对 NLL 差和 95% Bootstrap 区间，同一书、仓库或会话先合并窗口和重复。tails.csv 先合并每个窗口的重复，再按窗口看 P95/P99、最差值和劣化超过 0.05 nats 的个数；小样本尾部只做诊断。若只胜过静态而不胜过错配，对按请求排序的价值仍不能下结论。
