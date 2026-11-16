# 原生 V4.1 接受率实测

同一 8×H200 allocation，TP8/EP8、并发 1；DSPARK → Hybrid 顺序运行。
121 个冻结 DeNovoSWE 前缀来自 16 个 instance（校准时合并同 commit fork 后为 15 个来源），实际长度 3,659–65,825 token。
T=0、top_p=1、seed 起点 42（逐请求 42+index），真实 EOS，最多 512 输出 token。
Hybrid runtime 与 r2 相同，使用旧校准器；新拟合参数单独交付，未混入本次对照。
开启 core,reqs 决策遥测，耗时只作诊断，不用于性能加速结论；未执行数值差分。

| 指标 | DSPARK | Hybrid |
| --- | ---: | ---: |
| 请求数 | 121 | 121 |
| verify 轮数 | 12668 | 11903 |
| accepted drafts | 39118 | 39743 |
| 实际验证草稿槽位 Σ(cap−1) | 63340 | 66010 |
| 实际 cap 接受率 | 61.76% | 60.21% |
| 原生 nominal 接受率 | 61.76% | 22.26% |
| 每轮 accepted drafts | 3.088 | 3.339 |
| nsp AL | 4.082 | 4.328 |
| verify 提交输出 / 轮 | 4.072 | 4.318 |
| 宽图轮次比例 | 0.00% | 20.63% |
| 宽图但 cap≤6 的轮数 | 0 | 1803 |
| 接受超过五个草稿的增量 | 0 | 3777 |

Hybrid AL 相对提高 6.03%。真实 EOS 导致两边输出总量不同；不同运行轨迹不能直接当成同一步反事实对照。
Hybrid 宽图中 73.41% 的轮实际 cap≤6，表明保守的提前 flag 仍会为短链支付宽图成本。
静态 DSPARK 的 native dump 没有提供 survival，其可靠性统计标为缺失；没有以零或推测概率代填。
实际 cap 接受率使用 native accepted drafts / Σ(cap−1)。原生 proposed 分母按 DSPARK 每轮 5、Hybrid 每轮 15 计，Hybrid 窄轮的空槽也计入，因此保留 nominal 值但不直接横比。
accepted drafts 是 native 验证接受计数；最后一轮可能在 EOS/输出预算处被截断，未全部发给客户端。另列实际提交输出，不能用 1+accepted/cycles 替代 nsp AL。
nsp AL 包含有 verify 请求的首个 prefill 输出 token；严格 decode AL 只计 verify 提交输出。prefill-only 请求单独排除。

| 真实逐轮 ctx bin | DSPARK 轮数 | DSPARK cap 接受率 | DSPARK decode AL | Hybrid 轮数 | Hybrid cap 接受率 | Hybrid decode AL | Hybrid 宽图比例 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-8K | 42 | 85.24% | 5.238 | 53 | 77.29% | 5.283 | 20.75% |
| 8-16K | 646 | 58.76% | 3.921 | 512 | 58.85% | 4.168 | 16.02% |
| 16-24K | 1644 | 63.22% | 4.147 | 1516 | 64.66% | 4.541 | 22.03% |
| 24-32K | 2105 | 56.30% | 3.806 | 1993 | 57.14% | 4.040 | 15.76% |
| 32-40K | 1801 | 60.31% | 3.999 | 1660 | 59.77% | 4.292 | 21.33% |
| 40-48K | 1680 | 64.26% | 4.196 | 1638 | 60.16% | 4.326 | 21.18% |
| 48-56K | 1771 | 62.17% | 4.095 | 1590 | 61.43% | 4.487 | 22.20% |
| 56-64K | 1565 | 64.83% | 4.219 | 1552 | 59.65% | 4.340 | 23.13% |
| 64-72K | 1414 | 63.80% | 4.174 | 1389 | 59.23% | 4.295 | 21.74% |

8K=8192 token。按 native commit cycle 的真实 ctx_len 分组；末档仅覆盖最长冻结前缀及其输出，不代表完整测到 72K。

| Hybrid 候选来源 | 轮数 | 实际草稿槽位 | cap 接受率 | accepted drafts / 轮 | decode AL |
| --- | ---: | ---: | ---: | ---: | ---: |
| extension | 653 | 9760 | 71.53% | 10.691 | 11.553 |
| mtp | 11250 | 56250 | 58.24% | 2.912 | 3.898 |

候选来源是该轮选择结果；不同来源的请求位置与 cap 分布不同，上表不能解释为来源之间的因果效果。

逐请求 rid、native 前缀、accepted 计数、cap/accepted 直方图全部对账；额外 overlap forward 不计入接受率。
DSPARK 排除 101 条未提交观测，Hybrid 排除 96 条。完整逐轮数据在 `cycles.csv`，输入逐文件指纹及各源任务计数在 `analysis.json`。

真实采样 smoke：T=0.7 输出 32 token，随后 greedy recovery 输出 32 token；采样轮全部回退 MTP 并记录 non_greedy_batch。

本实验测量接受率与集成状态，没有比较输出 token 内容，也不证明 SWE 解题成功率或数值无损。

managed UUID：`e55816f5-d63a-432a-92d6-936c0f262609`；GPU：`j-1794568802-960669`；terminal phase：Succeeded；reconciliation：`2026-11-13T11:50:42.903119+00:00`。
