# 首位置跨语料验证：joint-day

回答三个问题：跨语料是否只需全层位置 0 做 INT8 往返；位置 0 是否足以解释第 10、11 层的量化交互；前插 32 个 token 的效果是否依赖同时删除的内容。沿用 [联合实验](JOINT.md) 的 BF16 存储路径，INT8 和 TQ4 都是编解码后的数值诊断，不是原生混合打包、实测显存、吞吐或生成质量。

## 绿区操作

只同步工具目录到新的独立副本，使用原镜像和已验证权重，不替换已安装的后端。确认昨晚的服务已退出、分配给你的 16 卡和本机端口 18081 均空闲。沿用 TP16/EP16、eager、关闭前缀缓存、chunk 1024、LI 5–73 INT8 其余 BF16。只运行一份，不并发接入其他客户端。

沿用昨晚的完整 ppl-main.jsonl（也支持 .gz）和受控目录中的同一份 agent.jsonl，见 [输入说明](DAWN.md)。不要从历史库重新采集。示例路径按实际修改：

```bash
cd /opt/sfa-day
umask 077
export MODEL=/models/GLM-5.1-w4a8
export DATA=/bench/data/ppl-main.jsonl
export AGENT=/work/sfa-input-v1/agent.jsonl
export RUN=/work/sfa-day-v1
python -B lab.py check --suite joint-day --data "$DATA" --agent-data "$AGENT"
python -B verify.py
```

检查 original file、449 个窗口 ID、4,750 次请求及 CPU_JOINT_PASS。缺少会话或分组不符时先核对输入。新队列的窗口指纹与昨晚不同。核对通过后在 tmux 中启动，示例为北京时间 12 月 17 日 18:30 软截止，按实际分配修改：

```bash
python -uB lab.py run --suite joint-day --model "$MODEL" --data "$DATA" --agent-data "$AGENT" \
  --out "$RUN" --until 2026-12-17T18:30:00+08:00 --resume
```

只加载一次模型，脚本固定阶段顺序和轮数，不加 --repeats。预留 30 分钟，18:00 起不再发新请求，不强停已发出的请求。先确认本次服务已退出再以相同目录和命令续跑；只需按获批时间延长 --until。输入、代码、模型或机器环境有变化就用新目录。16 个 rank 的绑定或位置回执异常必须停下排查。

## 队列与对照

每次仅评分末 256 个 token，所有位置和层号从 0 开始。2K、8K 在公开语料指含目标的窗口长度，在 Agent 指历史长度。轮次是同一服务重复，不是不同的独立样本。

| 阶段 | 输入 | 配置 × 轮次 | 请求 |
|---|---|---:|---:|
| day2 | Wiki、C4-Web 各 48，PG-19 52，代码 64，Agent 24 | 6 × 2 | 2832 |
| day8 | 同一目标：每本书和每个仓库第一个窗口共 29，Agent 16 | 6 × 1 | 270 |
| reverse | day2 全部 236 个窗口 | 2 × 1 | 472 |
| interaction | Wiki、C4-Web 各 24 | 7 × 2 | 672 |
| shift32 | Wiki 24 个目标 × 7 种历史 | 3 × 1 | 504 |

- day2、day8：clean、fake、全 78 层首 1 或 8 个位置保留 BF16 或做 INT8 往返，其余走 Fake-C4。优先看 all-c8-first1 相对 all-first1、all-c8-first8 和 all-first8 的绝对 NLL 差与区间。
- reverse：只量化全层位置 0 或全层位置 1，背景 BF16。gap_lost 用本次 day2 第一轮同样本 clean、fake 为端点，不再发送基线请求。
- interaction：全 BF16、仅 10、仅 11、仅 10+11 层量化，后三组各分为全位置和跳过绝对位置 0。每组 I = NLL(10+11) − NLL(10) − NLL(11) + NLL(clean)。直接看 I_full、I_skip0 和配对差，不加恢复百分比。
- shift32：沿用凌晨 24 对 Wiki、C4-Web，固定使用配对网页位置 256–287。保留原样；或从原始位置 512、768 分别删除 32 个并把同一段插在位置 0、8 或原位（直接替换）。每种历史各跑 clean、fake、all-c8-first1。比较相对各自 clean 的 ΔNLL，不把 PPL 差写成 nats。

## 一次回传

```bash
python -B review_mech.py --day --run "$RUN" --out /work/sfa-day-review-v1
```

停止后使用新审核目录。满跑为 5 个阶段各 3 张表：summary.csv 按轮汇总，contrasts.csv 与 effects.csv 是配对差和 95% Bootstrap 区间，后者包含上述专项对照。另有 matched.csv，只比较 day8 与 day2 第一轮的共同目标，按各自 clean 扣除基线。先在书、仓库或会话内合并窗口及重复，再重采样。小分母时优先看 NLL 差。

核对五个阶段各自的 done.json 和 by_doc.csv 行数（不含表头）与上表一致，审核目录应为 16 张表。服务退出时若再次出现进程组告警，要单独检查进程、端口和设备；阶段完成标记在服务关闭前写入，不代表服务已退出。若只完成部分配置，保留断点并标明缺项。将审核后的汇总与昨晚已整理的结果合并一次导出；勿携带输入、逐会话明细、token ID、压缩样本、模型、日志或运行副本。
