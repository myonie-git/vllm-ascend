# Joint-Weekend：多少层需要按请求独立选择 KV 位置？

接续 [Joint-Factor](FACTOR.md)。主检验是先自动选出 6 个层组，只在这 36 层使用本请求本层的排名，能否保住 78 层全动态方案的均值和尾部。其次检验交互是否改变选层决策。**按工作量跑完，不指定周日几点，不等周六人工确认，不导出数据。**

## 绿区执行

只取本提交的 tools/sfa_ppl_probe 到单独副本，在原容器、原后端和已批准的空闲 16 卡上执行。先检查卡、端口 18081、剩余机时和磁盘（每阶段至少需 2 GiB 可用，预留服务日志空间）。不要停其他服务。TP16/EP16，单客户端 eager，chunk 1024，禁用前缀缓存；不要修改 LI、权重、输入或旧目录。

在持久 tmux 窗口内进入工具副本。先把下列示例换成**本机实际绝对路径**。MODEL、DATA、AGENT 沿用上轮，OLD 和 FACTOR 是两次正式运行的根目录（各有 protocol.json），不是汇总包、冒烟目录或 session。RUN 选独立新目录。

```bash
export MODEL=/models/GLM-5.1-w4a8
export DATA=/bench/data/ppl-main.jsonl
export AGENT=/work/sfa-input-v1/agent.jsonl
export OLD=/work/sfa-dynamic-v1
export FACTOR=/work/sfa-factor-v1
export RUN=/work/sfa-weekend-v1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(
  set -eu
  umask 077
  inputs=(--suite joint-weekend --data "$DATA" --agent-data "$AGENT"
          --dynamic-run "$OLD" --factor-run "$FACTOR")
  python -B lab.py check "${inputs[@]}"
  python -B verify.py
  python -uB lab.py run "${inputs[@]}" --model "$MODEL" --out "$RUN" --timeout 1200 --resume
  python -B weekend_photo.py --out "$RUN"
)
```

- 检查先读旧结果：358 份历史排名、8,203 条 dynamic 评分、2,832 + 924 条 factor 评分。按原始 ID、轮次、评分长度和协议核对；重算 prior_static_bad（旧 static8 超线数）与 reproduced（旧集合中此次仍超线数），用 factor2/recheck.csv 交叉核对。旧轮缺服务结束标记可以接受，阶段标记和原数据必须齐全。旧短窗口汇报的 C4/PG-19/代码/Agent 数为 3/2/3/4，文字与原表不同时以核对后的原记录为准。
- 固定队列，单次服务启动，16 rank 检查和 36 次冒烟通过后才顺序执行。以上代码块前置命令非零即停止。若机器另有硬性机时，只在 run 命令后加带时区的 `--until`，提前 30 分钟停发请求，末尾每个层对批次开始前另按已测 P90 和 12% 余量判断。不是强制停服保证。
- 每个请求原子落盘、按阶段生成表；检查排名、层内位置、实际分块掩码回执、有限 NLL 及 256 个评分 token。异常时保留现场。不要盲目重试不确定是否已送达的请求、跳过配置或伪造标记。确认端口和卡释放且条件不变后，原命令可续跑；不要启动第二份并发队列。中断阶段不做统计。
- 若最后报 Service group has not exited，先核对进程组、端口、卡占用与阶段标记。全部阶段完成但 clean exit 为 False 时单列停服异常，不为补标记重跑。原始数据、逐样本结果、分数、排名和日志均留在绿区，不打包。

## 一份报告，逐页拍照

在运行工具之外的独立副本中也能生成。只新增两个顶层文件 weekend_report.py 和 weekend_analysis.py；可以只把这两个文件放进原版工具副本中，与 weekend_photo.py 同级。不要切换正在运行的进程使用的代码或修改 layerlab。请在另一个终端中进入工具目录，将 RUN 设为**这次 joint-weekend 的运行根目录**（含 protocol.json），不是上轮 FACTOR、单阶段目录或导出包。

```bash
python -B weekend_report.py --out "$RUN" --view
```

一次生成一份 UTF-8 Markdown 文档，位置为运行目录同级的「运行目录名-report.md」。例如 RUN=/work/sfa-weekend-v1 时生成 /work/sfa-weekend-v1-report.md。父目录需可写。文件只供绿区内查看，遵守现场拍照审批，不传出原始数据。省略 --view 则只生成文档。

- 交互终端建议至少 100 列 × 24 行。回车下一页，b 上一页，输入页码跳转，q 退出。终端太小时，调整字号后输入当前页码重新显示。每页标明页码和已完成阶段数。
- 非交互 Agent 可只生成文件，随后按下面命令一次显示一页。**--page 读取已保存的文档**，不连接服务、不重算、不跟随进度更新；与 --view 同用可从指定页开始翻页。补拍时不要刷新报告。

```bash
python -B weekend_report.py --out "$RUN" --page 1
python -B weekend_report.py --out "$RUN" --page 4 --view
```

下一阶段结束后，重新执行第一条生成命令即可原子更新同一份文档。运行目录只读，不等停服，不重跑请求。不覆盖无关文件。报告不含原始文本、样本 ID、逐条分数、排名明细、掩码或路径。若阶段不全，只统计完成的连续阶段，未完成阶段只展示已保存数。若已完成阶段的计数、评分内容摘要、实验配置或分折不符，停止生成，勿将上次报告误作当前结果。

## 原有三页速览

任意时间进入工具副本、设好 RUN，执行下列只读命令。第一张优先，后两张按需。可以在运行中看，不会启动模型。只拍经允许的汇总表，避开终端历史。saved 是已落盘数，不等于已审核阶段数；clean exit 专指整轮服务正常结束标记。

```bash
python -B weekend_photo.py --out "$RUN"
python -B weekend_photo.py --out "$RUN" --page layers
python -B weekend_photo.py --out "$RUN" --page mechanism
```

1. 主表：both-6 减 H、both-6 减 single-6，负数表示前者更好。看 fresh 两域及 validate 的 8K。bad 是该方案超过 clean +0.05 的窗口数，H 为 H 的超线数，new 是相对 H 新增的数量。
2. 选层：-1 表示全部发现来源校准，0–3 表示排除该折；另列三个预算及分组共享的五域等权差。
3. 机制：核心层及远近端交互、评分对照、最近一个完整批次为止的累计层对分析。8 批齐后才显示多重比较校正值。

## 工作量与口径

| 顺序 | 请求数 | 累计估时（小时，含余量） |
| --- | ---: | ---: |
| smoke | 36 | 0.65 |
| core | 480 | 0.99 |
| swap | 3,304 | 3.20 |
| scan | 8,344 | 8.91 |
| allocate | 7,080 | 13.64 |
| share | 4,720 | 16.79 |
| validate | 2,440 | 22.01 |
| fresh | 3,360 | 24.33 |
| control | 3,068 | 26.62 |
| pairs-1 至 pairs-8 | 8 × 930 | 31.81 |

满额 518 个窗口，39,876 次评分（含冒烟）和 396 次只看历史的排序，共 40,272 次。按公开短窗 2.05 秒、Agent 短窗 3 秒、8K 10 秒、额外排序 5.5 秒估计，净 27.86 小时，加 12% 和启动整理 0.6 小时。只作规划，尤其长窗以实际耗时为准，提前跑完即释放机器。

沿用 GLM-5.1 W4A8、LI 第 5–73 层 INT8 其余 BF16。主 KV 为 BF16 存储的数值模拟。clean 为主 KV 全 BF16；其他方案每层 0 加 7 个非零历史位置做 INT8 往返，其余 Fake-C4，都是 624 行。S = static8，固定 0–7；H = hybrid8，每个请求每层选注意力排名最高的七个非零位置。只评末 256 个 token 的 prefill NLL。减少依赖的排名层数不等于实测加速、显存下降或生成无损。

### 配对与冻结验证

- smoke 覆盖短窗、Agent、长窗，不计入推断。core 复用上轮 L 逐层模板，在 60 个来源重测 L、H、只有 10–12 层用 H、仅其余层用 H。交互为 H − 仅核心 − 仅其余 + L。swap 保持 H 每层末七位和其余位置的入选个数，分别替换为同侧随机点，共用冻结随机表；另比 0 加末七位。edits.csv 列实际改动、未变比例及不可识别的全选/空选情形。
- scan 每来源取第一个短窗，149 个来源。按连续六层分 13 组，0 起算。分别在 S 上加一组 H、H 上退一组 S。single 按加入收益，both 按加入收益与撤销代价之和选组；同分组号小者优先。discovery.csv 同时报半数来源双向校准的选组（只看排名，不将未测掩码当成 NLL）。allocate 在 236 个短窗比较 3/6/9 组的 single、both、等距、固定随机；未选层用 S。share 组宽 2/6/13，lead 只依赖组首层，vote 用全组投票；全层投票 Q 和 vote 都仍依赖 78 层。
- 来源四折，书、代码库和会话跨长度同折。每个测试来源只用其余折学组，域内来源等权、域间等权。validate 用 45 个 main8 窗及 77 个 confirm 窗，按长度分开，部分与训练集同来源，不能说全是新文档。fresh 在原公开池内按稳定哈希取 Wiki/C4 各 80，排除旧 ID、重复目标，先冻结名单和选组规则，再测新目标。新来源用全部短窗发现集校准。若目标不够，记录实际样本量，不补旧样本，不宣称完成满额验证。
- 重复先取均值，按来源聚类做 10,000 次配对 bootstrap，区间条件于已选策略。**预设主检验**：fresh 两域分别要求 both-6 − H 的 95% 上界低于 +0.003 nats/token，且没有比 H 新增的超线窗口。区间太宽不能宣称等效；8K 分开报告。其他 screen 是探索性筛查。tails.csv 是窗口级尾部，contrasts.csv 是来源级对照。

### 评分和层对交互

- control 每个短窗重采一次历史。对最后 64 个 query 的相同注意力分别计算原排名、分母下限 8、分母固定 64、扣除 self 权重但不重归一。比较重采 H 与原 H 的漂移，再将三个新分数与重采 H 比。位置分布变化不代表精度改善。
- pairs 每批每域一个来源，最多八批。每窗测 S、H、13 个单组和 78 个双组各两遍。交互为双组 NLL − 两个单组 NLL 之和 + S；负值表示联合改善超过相加预测。奇偶批互为训练和测试，regret.csv 比较单组相加、只补环形邻对、只补固定随机 13 对、全对选择，相对留出样本事后最优的损失。最终 40 个来源做双侧配对符号翻转（假设零效应差分对称），78 对报告 BH 调整值；样本少且共享基线，作探索而非独立复现。不能由排名策略交互直接推出 K/V 物理误差机制。
