# Joint-Share｜相邻层能共享排名吗？换语料会改变选层决策吗？

接续 [Joint-Weekend](WEEKEND.md) 已完成的六阶段，不恢复旧队列。新服务内重测参考，四折按来源锁定。保留原验证配置，加入距离对照、等预算换组和共享回退。**不跑旧 control 和 pairs，不需要 joint-factor 路径，不导出数据。**

## 绿区启动

在原容器的独立工具副本里执行，不能覆盖旧版：使用本次提交完整的 tools/sfa_ppl_probe 源码及说明（无需归档包或重新采集对话）。不要从仓库根启动，不要改后端、驱动或模型。确保已获准使用 16 卡、卡空闲、18081 可用、磁盘有足够空间，旧任务已停；如有占用不要抢卡或停他人任务。

进入持久 tmux 窗口，把以下六项改为实际绝对路径。OLD、WEEKEND 都是含 protocol.json 的**正式运行根目录**，不是审核报告、压缩包、smoke 或 session 目录。NEW 首次用独立新目录，不能等于、包含或位于两个旧目录之下，父目录可写。

```bash
cd /opt/sfa-share
export MODEL=/models/GLM-5.1-w4a8
export DATA=/bench/data/ppl-main.jsonl
export AGENT=/work/sfa-input-v1/agent.jsonl
export OLD=/work/sfa-dynamic-v1
export WEEKEND=/work/sfa-weekend-v1
export NEW=/work/sfa-share-v1
bash run_share.sh "$MODEL" "$DATA" "$AGENT" "$OLD" "$WEEKEND" "$NEW"
```

脚本依次执行 lab.py check、verify.py、lab.py run --suite joint-share --resume 和 share_report.py，前置命令报错即停。默认按工作量自动顺序跑完。不需要人工中途确认。若机时另有上限，只在最后加第七个参数（带时区的 ISO 8601 截止时间），提前 30 分钟停发新请求，非强制终止。全程单客户端，TP16/EP16、eager、chunk 1024、禁前缀缓存，沿用 GLM-5.1 W4A8 和 LI 第 5–73 层 INT8。

## 在 SSH 终端查看

```bash
python -B share_report.py --out "$NEW" --view
python -B share_report.py --out "$NEW" --page 2
```

第一条可在另一终端刷新同级的「新运行目录名-report.md」并翻页；不加 --view 只生成文档。第二条只显示保存版本的第 2 页。回车下一页，b 返回，输入页码跳转，q 退出。只显示已完整配对的阶段，最新阶段未齐时只记进度。正式结束时共 12 页。优先核对第 1 页质量门槛、第 2 页换组与共享、第 3 页相邻性、长窗完成后的第 4 页。仅限现场允许的汇总查看，不外发逐条结果、输入、掩码、排名、运行目录或日志。

## 启动与完整性检查

- OLD 对应 joint-dynamic 正式目录，必须含完整 358 份排名、8,203 条评分以及 H 的检查点。WEEKEND：smoke、core、swap、scan、allocate、share 六个阶段按顺序完成，包含各阶段 done.json、by_doc.csv 和 joint-weekend 下的 folds.json、groups.json。接受没有整轮结束标记、存在尚未完成的 validate 目录；不读其部分分数，不能已有 fresh。两个目录均保持只读。
- 核对完整输入清单、排名与旧 H 的身份、原 6 个阶段的计数和摘要。用 scan 原始未舍入均值重建四折与全量分数。冻结组号和下表不符就停止排查，不强改组号或伪造标记。启动服务前还比较模型、版本与后端源码指纹。
- CPU 检查应看到 518 个输入、Finite queue: 8804 requests、全部 CPU 检查通过。READY 显示已核验 16 个 rank。首批 Wiki/C4 各一窗，2 个历史排序 + 2 × 18 × 2 评分 = 74 次。校验实际分块回执和评分后输出 Preflight passed，计入正式配对，不重复送请求。
- 如遇异常先留现场。确认服务确实结束、卡和端口已释放后才用同一份工具、参数和 NEW 重跑启动命令；不要并发启动、跳过失败臂、删除断点或补写标记。若最后出现 Service group has not exited，先核对进程、端口、卡占用，按阶段标记检查结果，单独执行上面的报告命令，区分完成评分与服务正常退出。若要恢复旧 Joint-Weekend 请使用旧工具版本，不能用本轮代码原地续旧目录。

## 工作量和假设

| 阶段 | 数据 | 计划 | 请求数 |
| --- | --- | --- | ---: |
| fresh | 新 Wiki、C4 各 80 窗 | 160 排序 + 160 × 18 臂 × 2 | 5,920 |
| long8 | PG-19 26 窗、代码 32 窗、Agent 16 窗 | 74 × 13 臂 × 2 | 1,924 |
| confirm | 原 C4 复核 48 窗 | 48 × 10 臂 × 2 | 960 |

总计 8,644 个评分和 160 个只发历史的排序。按短请求 2.05 秒、8K 10 秒、排序 5.5 秒估算，含 12% 和一次 0.6 小时准备约 11.1 小时，不是截止时间。沿用每窗轮换、第二轮反序，差值均在新服务内直接配对；历史排序不读取目标。fresh 的 160 个目标由已冻结旧清单决定，不按损失筛样。

- 三阶段都保留 clean、S、H、Q、single-6、both-6、even-6、random-6、lead-6、vote-6。按原四折排除同源训练样本；新来源用全发现集。8K 长度分别聚合，按书、库、会话聚类。
- fresh 与 long8 额外加入 lead-2、far-2、half-S：偶数层始终自己排名；奇数层 2j+1 使用层 2j、层 2×((j+19) mod 39)、或固定位置 0–7。前两者每个提供层使用两次，只共享选中的位置，不复制 KV。对比是否有相邻优势而非仅有请求内共性。
- fresh 独有：下表中 G 即已有的 both-6，不重复测。加入其余三种静态回退和两种共享回退。各组含连续 6 层，组号从 0 起，只有 36 层自己排名。未选层默认用 S；共享回退用 G 与 G' 交集 30 层中最近一层的排名，同距离优先较浅层。共享两臂使用相同的候选来源。

| 策略 | 动态组 | 静态回退名 | 共享回退名 |
| --- | --- | --- | --- |
| G 五域 | 1,2,3,4,5,8 | both-6 | global-share |
| G' 交换 | 1,3,4,5,8,11 | swap-6 | swap-share |
| W Wiki | 1,4,5,8,10,11 | wiki-6 | 无 |
| C C4 | 0,1,2,3,4,7 | c4-6 | 无 |

## 判读

主验证：fresh 两域分别检查 lead-2 − H 的 95% 上界 < +0.003 nats/token，且相对 H 无新增 ΔNLL 超过 clean +0.05 的窗口；8K 分开报告。保留旧 both-6 检验。其他比较为探索性。先平均两轮，再以来源为单位，域内配对 bootstrap 10,000 次，区间条件于冻结策略。

D = (G' − G) 上 Wiki 减 C4。检查两域方向、区间及 W − C；同号幅度差不是反向冲突。share x swap 是共享 D 减静态 D，在每窗内先形成差分，再按域独立抽来源；差距缩小不能以两域质量都恶化为代价。看各域均值、坏窗、最差值，不事后换表。主 KV 是 BF16 存储下的 INT8/Fake-C4 数值往返，最后 256 个目标只评预填充 NLL。结果不证明在线少算了排名，也不能据此推断显存、吞吐或生成质量。
