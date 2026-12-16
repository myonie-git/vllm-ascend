# 主 KV 层 × token 联合混精实验

问题：上一轮只对第 10 层做 Fake-C4，保护首 8 个位置后 Wiki 损失很小。现在把所有 78 层都置于 Fake-C4 背景，分别只保护指定层与指定位置的交集。反向对照只量化这个交集。观察的是固定输入下的 prefill NLL，不是吞吐、实测显存或自由生成质量。

## 绿区操作

只同步 `tools/sfa_ppl_probe` 到独立工具目录，保留旧镜像、已验证权重和基准数据；使用新的结果根目录。沿用独占 A3 16 卡、TP16/EP16、eager、chunk 1024、关闭前缀缓存、单客户端串行。LI 的第 5–73 层为 INT8，其余 BF16。不接其他请求。所有层号和位置从 0 开始。

```bash
cd /opt/sfa_ppl_probe
export MODEL=/models/GLM-5.1-w4a8
export DATA=/bench/data/ppl-main.jsonl
export RUN=/work/sfa-joint-v1
python -B lab.py check --data "$DATA" --suite paired
python -B verify.py
python -B overnight.py --model "$MODEL" --data "$DATA" --out "$RUN" --stages joint-night --dry-run
```

确认 397 段输入、CPU_JOINT_PASS 和 CPU_HISTORY_PASS、正式预演 4 项。CPU 的 INT8 用模拟块检查还原逻辑，不代替设备。建议在 tmux 中先做独立小测，确认所有 16 个 rank 的绑定与请求回执通过、7 组各 8 段、分数有限，特别检查 core-c8-first8。再启动正式队列：

```bash
python -uB overnight.py --model "$MODEL" --data "$DATA" --out "$RUN" --stages joint-smoke
python -uB overnight.py --model "$MODEL" --data "$DATA" --out "$RUN" --stages joint-night --hours 9
```

小测不在正式队列内。正式预算从首次启动 joint-night 开始计时，包含中断时间，9 小时只是可调软上限。默认余 30 分钟不再开始下一条请求，不中断正在执行的请求。先确认旧服务退出，再以相同命令续跑。追加获批时长时增加自首次启动算起的总小时数。也可用下表一个或多个阶段名替换 joint-night，按本次启动重新计时。不要省略阶段名，默认队列是早期实验。换工具、环境、输入、分块或模型后改用全新目录。

## 优先级与配置

| 阶段 | 数据 | 配置 × 轮次 | 请求数 |
|---|---|---:|---:|
| joint-wiki | 141 段 Wiki × 2048 token | 16 × 2 | 4512 |
| joint-scan | 同一批 Wiki，预算与单位置筛选 | 30 × 1 | 4230 |
| joint-cross | Wiki 和 C4-Web 各 48 段，历史 768、128、1792，末 256 个目标固定 | 8 × 1 | 2304 |
| joint-kv | 两语料各 24 段，历史 768，目标 256 | 10 × 1 | 480 |

每阶段仅加载一次。每个配置一轮完整后立即更新 CSV。优先看 joint-wiki 的 clean、fake、all-first8、core-first8、band-first8。两轮为同服务重复，并非独立重启。

- clean：全 BF16 主 KV。fake：全模型同一 TQ4 编解码，解包后 BF16 存储。其他正向组在 fake 上保护：all = 全 78 层；core = 10–12；band = 9–25；d = 9–12；l10 = 第 10 层。full 为整层，first8 为请求位置 0–7，next8 为 8–15。random8 为每段每轮固定随机的 8 个位置（Wiki 在全段，跨语料在历史内），多个选层使用同一随机集合。
- 默认保护 BF16。带 c8 的组对保护行的 512 维 latent 使用设备 INT8 动态块量化，每行四个 128 维块，以 FP32 尺度还原；RoPE 保留 BF16。所有组实际都写 BF16 并走 BF16 Attention，不是同一页混合打包，也不模拟原生融合预处理的全部舍入。
- only-core-first8、only-all-first8 是反向对照：仅交集走 TQ4 往返，其他记录全为 BF16。每个 rank 按绝对位置核对块顺序、命中数、层集合，第二块不重新保护开头。core-first8 每个请求仅 24 条高精度记录。首次或二次分块不一致、回执缺失或 INT8 算子异常时暂停排查，不关闭审计或替换为其他精度。
- joint-scan 在 all 和 core 分别测试前 1、2、4、8、16、32 个位置，以及单独保护位置 0 至 7。按预算优先，单位置仅测单独保护是否足够，不等于从首 8 中移除该位置的必要性测试。

## 历史来源与后续误差

joint-kv 使用 clean、repeat 两次干净前向。第 10、11 层分别测 reverse（只量化该层的首 8 条）、k（只改打分及对应 RoPE）、v（只改取值）、kv（联合改变）。后三者在所有 rank 对每个因果查询使用当次干净 Q 和 LI 集合，只替换前 8 条历史来源，在 V 上投影前加上 CPU FP32 反事实差值。区别于上一轮仅 16 个查询的干预。先看 replay_max_rel_l2 和 repeat 噪声，确认 kv 与 reverse 接近再解释 k/v 分解。不支持分块或并发。

## 读表和本地整理

各阶段 summary.csv 中 excess_vs_clean = 本组 − clean，正向 gap_closed_pct = 100 × (fake − 本组) / (fake − clean)，反向 gap_lost_pct = 100 × (本组 − clean) / (fake − clean)，均使用同语料同轮 NLL；无有效分母则留空。优先看绝对差和 tail256（末尾 256 个目标），selected_pct 是交集占全部层位置比例，不是实测显存。by_doc.csv 保留分段结果。阶段结束或软停时 contrasts.csv 计算按段配对的均值与 95% Bootstrap 区间，先合并同一段的重复，差值按左减右。只比较已完成且配对齐全的轮次。

```bash
python -B review_mech.py --joint --run "$RUN" --out /work/sfa-joint-review-v1
```

停止后使用全新审核目录。完整为 4 个目录 × 3 张 CSV。核对各阶段 by_doc.csv 数据行数与上表一致。仅按规定脱敏审核后集中导出 CSV，不传输入、token、权重、日志和服务副本。
