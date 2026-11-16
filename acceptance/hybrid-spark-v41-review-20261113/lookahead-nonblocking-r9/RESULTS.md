# 无阻塞 lookahead 实测

解码吞吐变化 -2.111%；来源聚类 bootstrap 95% 区间 -3.636%～-0.673%。

| 指标 | 精确 cap 同步降档 | 无阻塞 lookahead |
| --- | ---: | ---: |
| 解码 token/s | 357.480 | 349.935 |
| HTTP token/s（含 prefill） | 100.434 | 98.587 |
| AL | 4.2569 | 4.1665 |
| cap 接受率 % | 62.025 | 61.090 |
| 宽图比例 % | 2.667 | 8.034 |
| 宽图中 cap≤6 比例 % | 0.000 | 75.433 |

原生 no-history 提交轮次：旧版 0，新版 242；这些轮次的 token 与时间保留在测量中，成本预测按原生缺失处理。

| 稳态间隔 | 精确 cap 同步降档 | 无阻塞 lookahead |
| --- | ---: | ---: |
| ms/轮 | 11.77121 | 11.78051 |
| token/轮 | 4.20797 | 4.12241 |

相同 8×H200、TP8/EP8、并发一、新校准和 SPS 表；精确同步 cap 降档与无阻塞 lookahead 按 new/old/old/new 各跑两遍。
每遍全部 121 个冻结 DeNovoSWE validation 前缀，最多 512 输出 token、真实 EOS，第二遍输入反序。
全部请求经过 nsp。解码为提交 token delta / CPU monotonic 间隔，丢首八/末二轮；HTTP 含 prefill 单列。
主 rank 只查询 event，提示搭载已有 request header；各 TP rank 使用同一决策，未就绪保留原生档位。
正式性能观测无额外 CUDA events、候选/REQS D2H；新增提示状态与 AV 快照均为 CPU 元数据，原生 budget/price 使用 source confidence。
source confidence 的读取时机早于旧路径；未就绪时统一走 no-history。AV 公式保留，但新旧每轮动态 budget 不保证相同。
8 卡模块验收每 rank 18 项通过；覆盖 8K/64K committed prefix/cache、不同 rank 的 D2H 完成时间、ring 满、原生 AV confidence 分歧和共享内存扩展头。
每遍测量前另跑一个最多 512-token probe；新组八个 rank 的缓存路径和图宽一致，逐轮诊断已在正式测量前移除。
没有执行模型输出数值差分；完整验证集含校准拟合来源，四个未拟合来源单列于 analysis.json。
单 allocation、来源聚类区间不能覆盖跨硬件漂移。

| 重复 | 新/旧解码变化 |
| --- | ---: |
| 1 | -1.952% |
| 2 | -2.266% |

四个未拟合来源、29 个前缀，各变体 58 个请求：解码 352.449→348.771 token/s，变化 -1.044%，来源聚类 95% 区间 -4.819%～+2.412%。

| 8K ctx bin 下界 | 前缀数 | 旧解码 token/s | 新解码 token/s | 新/旧变化 |
| --- | ---: | ---: | ---: | ---: |
| 0K | 2 | 449.394 | 513.340 | +14.229% |
| 8K | 9 | 362.650 | 350.158 | -3.445% |
| 16K | 15 | 365.641 | 362.826 | -0.770% |
| 24K | 16 | 339.919 | 330.548 | -2.757% |
| 32K | 16 | 359.164 | 352.796 | -1.773% |
| 40K | 16 | 355.100 | 359.677 | +1.289% |
| 48K | 16 | 361.381 | 347.517 | -3.836% |
| 56K | 16 | 354.893 | 346.867 | -2.261% |
| 64K | 15 | 368.535 | 353.673 | -4.033% |

new-1 提示状态与图宽：
- cold / 16 行：121
- long / 16 行：6
- short / 6 行：20
- unready / 6 行：11186
- unready / 16 行：877

old-1 提示状态与图宽：
- disabled / 6 行：11691
- disabled / 16 行：326

old-2 提示状态与图宽：
- disabled / 6 行：11850
- disabled / 16 行：326

new-2 提示状态与图宽：
- cold / 16 行：121
- long / 16 行：7
- short / 6 行：19
- unready / 6 行：11398
- unready / 16 行：872

排除 overlap 尾轮后，新版共 24422 个提交轮次：cold 242，ready 52，unready 24128。非冷轮次的提示就绪率 0.215%，实际凭短提示从 16 行降为 6 行仅 39 轮。见 lookahead-effectiveness.json。

提示状态计数包含每请求至多一个未提交的 overlap 尾轮；见 lookahead-status.json。
- new-1: {'cold': 121, 'unready': 12063, 'short': 20, 'long': 6}
- old-1: {'disabled': 12017}
- old-2: {'disabled': 12176}
- new-2: {'cold': 121, 'long': 7, 'unready': 12270, 'short': 19}
