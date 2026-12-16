# GLM-5.1：按层使用原生 INT8 和 TurboQuant 4-bit

本次只改主 SFA 缓存。沿用 GLM-5.1 W4A8、A3 单机 TP16/EP16、eager、禁用前缀缓存、chunk 上限 1024。LI 第 5–73 层 INT8，其他层 BF16。层号从 0 开始，包含两端。所有 `mix-*` 配置都使用真实打包缓存，不是将反量化结果存为 BF16 的 `restore-*` 实验。

## 绿区操作

只更新容器里的 tools/sfa_ppl_probe 目录，使用原有镜像和权重，不要切换整个后端。请在实验工具目录内执行。替换下面三个路径，使用**新的**输出根目录，不要复用 night-v3。

```bash
cd /opt/sfa_ppl_probe
export MODEL=/models/GLM-5.1-w4a8
export DATA=/bench/data/ppl-main.jsonl
export RUN=/work/sfa-mixed-v1
python -B verify.py
python -B overnight.py --model "$MODEL" --data "$DATA" --out "$RUN" --stages mix-first --dry-run
```

### 第一轮：先测 G，确认两种原生布局能共存

```bash
python -B overnight.py --model "$MODEL" --data "$DATA" --out "$RUN" --stages mix-first
```

按顺序跑 mix-g、real、c8、mix-tq4。WikiText-2 全部 141 段，每段 2048 token，固定相同输入，每个配置加载一次、重复两轮。每组结束即可查看 mixed-wiki/summary.csv。只够一次加载时，直接执行：

```bash
python -B lab.py run --model "$MODEL" --data "$DATA" --suite wiki \
    --profiles mix-g --repeats 2 --out "$RUN/mixed-wiki" --resume
```

再执行 mix-first 会跳过已完成的 G。结果必须看到所有 16 个 rank 的绑定审计通过。若设备端分配失败、两种宽度被合并、量化类型不符或读写报错，保留首个错误及对应 profile；不要跳过检查、关闭量化或回退到 fake 冒充结果。

### 第二轮：细分前 13 层和联合恢复

```bash
python -B overnight.py --model "$MODEL" --data "$DATA" --out "$RUN" --stages mix-scan
```

| 组 | profile | 主 KV 使用 INT8 的层 | TQ4 层数 |
|---|---|---|---:|
| G | mix-g | 0–12 | 65 |
| E | mix-e | 0–4 | 73 |
| F | mix-f | 0–8 | 69 |
| A | mix-a | 0–2 | 75 |
| B | mix-b | 3–5 | 75 |
| C | mix-c | 6–8 | 75 |
| D | mix-d | 9–12 | 74 |
| H | mix-h | 0–25 | 52 |

先比较 E、F、G 的实际增益，再用 A–D 定位，H 测前 26 层的联合效果。A/B/C 同为三层；D 有四层，不能当作同预算。不要相加各组恢复率。

### 第三轮：固定目标验证 G 组

```bash
python -B overnight.py --model "$MODEL" --data "$DATA" --out "$RUN" --stages mix-context
```

mix-g、real、c8 各一轮。需要含 Wiki 和 C4 网页的完整输入文件。沿用 prepare.py 的 128、512、1024、1792 历史和相同的最后 256 个目标。输出在 mixed-context。保留标点对照；无 tokenizer.json 可在第一次运行前加 --no-punct。

三阶段可以合跑，命令使用 `--stages mix-first mix-scan mix-context --hours 8`。只选这三个新阶段，不要直接跑旧默认队列。按阶段顺序执行，剩余不足 30 分钟就不再启动下一组，不强停运行中的服务。协议不变时原命令续跑，换了工具、数据、环境或模型后另选输出目录。

## 怎么核对

- real：原生全 TQ4。c8：原生全 INT8。mix-tq4：与混精组一样用 int8 入口，但每层都改为 TQ4。先对比 mix-tq4 和 real 的差距与两轮内波动。如果差距明显，先核查入口，不把差异全部归功于选层。
- 混精只在本次服务的源码副本中改 SFA 构造时的格式选择，保留原生读写和 Attention。每个 rank 都核对 78 层的开关、LI、实际缓存张量；C8 是 656 字节，TQ4 是 386 字节。日志里的全局 int8 不代表全层 C8。
- mixed.csv：gain_vs_real_nll 是全 TQ4 减本组；excess_vs_c8_nll 是本组减全 INT8。c8_gap_closed_pct = 100 × (NLL_real − NLL_mix) / (NLL_real − NLL_c8)。同轮同语料计算，缺基线或分母非正时留空。它与旧 restore-0 的 Fake→BF16 恢复率分母不同，不直接比较两个百分比。
- G 组主 KV 理论有效载荷为每 token 33,618 B，全 INT8 为 51,168 B。仅按各层记录宽度相加，不含 LI、对齐、页填充、临时空间。不能当作实测显存、生成质量或速度收益。
- 优先回传各结果目录的 mixed.csv、summary.csv、pairs.csv 和已脱敏的 by_doc.csv；附实际命令、阶段耗时及失败配置。不要回传原始 token、私有文本、模型副本或整份服务日志。
- 本版已做 CPU 构造、布局和模拟分发演练，未在绿区 A3 上验证。真实缓存分组、执行正确性和模型分数以绿区实测为准。
