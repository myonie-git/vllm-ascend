# GLM-5.1 SFA TurboQuant PPL 诊断

[Joint-Share：相邻层共享与语料选层冲突](SHARE.md) 接续停在 share 的 Joint-Weekend，单独启动 8,804 次请求，生成可按页查看的中文 Markdown。

[Joint-Weekend：36 层能否替代 78 层动态选点？](WEEKEND.md) 固定工作量、四折选层与新目标验证、层对交互扫描，提供只读拍照页。

[逐请求 × 逐层选点实验](FACTOR.md)：复用 joint-dynamic 主跑的本地排名，先做 24 次冒烟，再跑 3,756 次正式评分；支持四折模板、迁移复核和匿名汇总。

[今晚：按注意力逐层选 KV 行，还是固定保首位？](DYNAMIC.md) 先跑 88 次冒烟，再跑 `joint-dynamic`（最多 8,561 次）。只用历史排序，配对比较同预算 INT8 保护策略。

[白天续测：首 token INT8、反向破坏、跨层交互和前缀对照](DAY.md)：`joint-day` 共 4,750 次请求，使用昨天已准备的输入，新目录运行，一次整理汇总。

[凌晨续跑：跨语料、前缀移位和 Agent 回复](DAWN.md)：独立目录、单次加载，支持等上一轮结束，按带时区的截止时间软停。

[层 × token 联合混精](JOINT.md)：先测全层与第 10–12 层的首 8 个位置，再细分预算、C8、历史位置和 K/V 路径。用 `--stages joint-night`，这是独立的 BF16 存储诊断。

下一轮：用 [mech-night 机理实验](MECHANISM.md) 复核单层破坏、K/V 分离、误差传播和等预算 token 保护。原生和诊断指标分开，支持在绿区一次整理两轮 CSV。

第 9–12 层的单层、反向、组合、跨语料和机理测试，请看 [D 组九小时队列](D_NIGHT.md)。使用新目录和 `--stages d-night`，不要覆盖上轮结果。

前 13 层使用 C8、其余 65 层使用原生 TQ4，请看 [G 组优先的混精实验](MIXED.md)。这条路径与原来的 BF16 模拟恢复实验分开。

已有 wiki 结果请从[夜跑顺序与回传](OVERNIGHT.md)开始。先做离线归因，再按机时选择阶段。

用相同的 GLM-5.1 W4A8 权重和固定 token，区分 WikiText-2 上的量化损失与 packed Attention 路径差异。实验目录可以单独拷贝。无需在线安装、替换系统包或更新权重。

## 1. 在容器里准备环境

使用已有的、可单独跑通 SFA-C4、SFA-BF16 与 LI-C8 的 A3 环境。单机 TP16/EP、PP1，Python 3.12 aarch64，vLLM 0.30.0，vLLM-Ascend 0.30.0rc2 或 0.30.0（还需匹配源码结构），torch-npu、CANN、cann_ops_nn 已就绪。沿用现有驱动、卡、HCCL、通信环境和挂载；程序不会选机器、抢占别人的卡或下载数据。只使用可信本地模型和镜像。模型沿用 trust-remote-code。

把工具、模型和原 kvq-bench 的 data/ppl-main.jsonl 带进容器，不需要使用此 Git 仓库整套源码作为运行环境。请在仓库外运行，避免误导入未编译的 vllm_ascend。示例挂载点按实际替换。

```bash
cd /opt/sfa_ppl_probe
export MODEL=/models/GLM-5.1-w4a8
export DATA=/bench/data/ppl-main.jsonl
export OUT=/work/sfa-ppl
```

已有可用环境时直接运行第 2 节，不必更换镜像。只有原始旧版配置文件会在独立副本中打补丁；已有 LI 适配的 ascend_config.py 和 modelslim_config.py 原样保留，不要求匹配白名单。请沿用支持 sparse_li_c8_layer_ids 的环境。版本和源码指纹仅记录、用于防止跨环境续跑。

如需排错，可单独运行 `python -B lab.py doctor --model "$MODEL"`、`python -B lab.py check --data "$DATA"` 或 CPU 演练 `python -B verify.py`。

可选单卡诊断：只在已经分配好一张空闲 NPU 的独立容器中运行，使用容器内逻辑 0 号卡。不要和后面的服务同时运行。

```bash
python -B device_check.py --npu
```

这个命令调用真实 TurboQuant 压缩和 CANN TQ4 Attention。用固定合成输入和反序块表，按相同的 386 字节记录、Q 和因果可见索引独立解包，输出 128、2048 两组相对 L2。native_vs_same_packed_ref 是设备相对 FP32 参考的误差；fake_rot_bf16_vs_fp32_ref 单独估计 BF16 缓存的舍入影响。只测读取和 Attention 的一小部分，不经过真实投影、LI 选取或模型，也没有把任何经验阈值当作验收标准。不传 --npu 仅做 CPU 演练。

## 2. 先只跑 Fake-C4（默认 quick，8 段 × 2 轮）

在已分配 16 卡的容器运行。保持和预检同一目录和环境变量。以下为诊断模式，默认 eager，禁用前缀缓存，避免重放以前的前缀。固定每次一条请求、温度 0、prompt_logprobs=1、max_tokens=1、max_num_batched_tokens=1024。不会把生成的一个 token 计入 PPL。

```bash
python -B lab.py run --model "$MODEL" --data "$DATA" --out "$OUT/quick"
```

先查看 quick/summary.csv。要补同环境对照，执行以下命令，不会重跑已完成的 fake：

```bash
python -B lab.py run --model "$MODEL" --data "$DATA" --out "$OUT/quick" --profiles bf16 real --resume
```

快速集选 0000、0001、0024、0047、0092、0099、0101、0140，含历史异常片段，不能用来报告整体收益。每组加载一次模型，在同个服务内测两遍。不同配置分别启动，READY 前检查 16 个 rank 的绑定。要复核重启噪声，另选新目录跑同一命令。

## 3. 如何判断

所有组固定 LI 的 5–73 层（含两端）为真正 INT8，其他 9 层为 BF16。LI 的层选择固定不等于模型各层实际 Top-K 索引相同。不要直接拿旧 c16（LI 也为 BF16）作本实验基线。

| profile | 缓存与计算 | 用途 |
|---|---|---|
| bf16 | 与 TQ4 相同的非融合前处理，RMSNorm 和 RoPE 后直接分开写 BF16，BF16 SFA | 匹配基线 |
| fake | 使用原生压缩和 scale、码本解包、逆旋转，复原 PE，再写 BF16，BF16 SFA | 与 bf16 对照，观察量化往返损失 |
| real | 原生 TurboQuant 386 B/slot，原生 TQ4 Attention | 复现实际 TQ4 服务 |
| fake-rot | 同一原生压缩，解包后存旋转域 BF16，旋转 Q，BF16 SFA 后逆旋转 | 与 real 更接近，检查旋转位置和读缓存路径 |
| stock | 原生 BF16 路径，允许原预处理融合 | 检查 bf16 对照的实现开销和数值影响 |
| c8 | 原生 SFA INT8 | 对照历史 c8 |

- 若 bf16 和 stock 正常，fake 与 real 均大幅变差，支持量化往返损失为主要来源。
- 若只有 real 差，先补 fake-rot。若 fake-rot 接近 fake，优先核对 TQ4 写入、寻址、scale 应用及设备读算子；若接近 real，要检查旋转域算术和舍入。均不能仅靠 PPL 判定内核有错。
- 若 bf16 和 stock 差距大，先检查路径和环境，暂缓量化归因。若同一组重复波动大，先看逐 token 记录和重启复测。

```bash
python -B lab.py run --model "$MODEL" --data "$DATA" --out "$OUT/quick" \
    --suite quick --profiles fake-rot stock c8 --repeats 2 --resume
```

fake 两组复用已安装的 TurboQuantLatent.compress、码本与原生写入 helper。读低半字节在前，中心先舍入到 BF16，取出 FP16 scale，K 与预除过的 PE 乘回 scale。与 real 的读算子不保证逐位相同。fake 使用 BF16 空间，不用作吞吐或显存收益测量。

## 4. 扩大样本和分块对照

```bash
python -B lab.py run --model "$MODEL" --data "$DATA" --out "$OUT/wiki" \
    --suite wiki --profiles bf16 fake fake-rot real
python -B lab.py run --model "$MODEL" --data "$DATA" --out "$OUT/chunk2048" \
    --chunk 2048 --suite quick --profiles bf16 fake real --repeats 2
```

wiki 是全 141 段；paired 增加 256 段同长度 C4 英文语料，分开出分。切换到 2048 可以比较单次预填充与两块预填充。需要另测图模式才用 --graph。每个新协议用新 --out。1024 与 2048 均只改变上限，不根据一个上限推断实际调度。服务只绑定容器本机，默认端口 18081，可改 --port。也可用 lab.py serve --model 模型目录 --profile fake --out 新目录 接已有客户端，模型名 glm51-fake，Ctrl-C 退出。

## 5. 回传及排错

- summary.csv：按语料和重复轮次统计 PPL 和两个区间的 NLL。第 0 个位置无预测；前段位置 1–1023，后段位置 1024–2047。总 PPL = exp(所有有效位置负对数概率的均值)。
- pairs.csv：按列名看方向，delta_nll 为右减左、ppl_ratio 为右除左。包含同组重复的波动，以及跨组同一轮的首选 token 一致率、平均绝对 logprob 差。by_doc.csv 用于定位异常。
- 每个 profile 下的 session-*/ 记录独立代码副本、启动命令、server.log、audit/ 每个 rank 绑定。rep-*/items/ 保留逐 token 概率和 top1 等。中途中断先确认自己的服务退出，再原命令加 --resume，可跳过完成的条目；跨服务续跑需标注。协议不符、启动审计失败、缺少真实 token 概率或样本时停止，不把缺失项当成零损失。
- 回传优先只给上述三份 CSV（按内网要求脱敏）和单卡检查打印值。不要外传题目、权重、运行副本、原始 token、凭据或整份日志。失败先查 server.log 的首个异常及 audit/。若旧脚本已经生成 protocol.json，请改用新结果目录。实验结束直接停用该目录，不必恢复系统包。

旧版三组 Wiki 实验已有 A3 结果。本次新增窗口、按层和按角色恢复路径已做 CPU 演练或模拟服务测试，仍需目标 A3 验证。
