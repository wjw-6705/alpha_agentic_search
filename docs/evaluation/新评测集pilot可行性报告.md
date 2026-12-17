# 新评测集 Pilot 可行性报告（HotpotQA / 2WikiMultiHopQA / MuSiQue）

> 日期：2026-12-17　样本：每集 validation 随机 20 题（seed=42，共 60 题）
> 配置：主链路 `AgenticSearchAgent.chat`，`MULTIHOP_ENABLED=0`（baseline），
> 仅 summary 注入 P0/P1 评测协议（FINAL_ANSWER 首行 + 严格判分），单次采样；
> 模型因本地无 DEEPSEEK Key 统一走智谱 `glm-4.6`；L1 内存缓存、L3 临时目录、独立 session。

## 1. 数据来源与适配
- 三个数据集均取自 ModelScope `cmriat` 的 validation parquet（已下载到 `evals/data/`，gitignored）：
  - HotpotQA `hotpotqa_val.parquet`：7,405 题（字段 id/question/golden_answers/metadata，level=type）
  - 2WikiMultiHopQA `2wiki_val.parquet`：12,576 题
  - MuSiQue `musique_val.parquet`：2,417 题（level=跳数 Nhop）
- 适配器：`evals/eval_datasets.py` 新增 `load_hotpotqa / load_2wiki / load_musique`，统一返回现有 `Case` 结构。
- Pilot 脚本：`evals/pilot_new_datasets.py`；原始结果：`evals/out/pilot_new_datasets.json`。

## 2. 总体结果

| 指标 | HotpotQA | 2WikiMultiHopQA | MuSiQue |
|---|---|---|---|
| 样本数 | 20 | 20 | 20 |
| Agent 成功 / 异常 | 20 / 0 | 20 / 0 | 20 / 0 |
| 严格答对（strict） | 4/20（20%） | 7/20（35%） | 2/20（10%） |
| legacy 宽松答对 | 4/20 | 9/20 | 2/20 |
| 格式有效（FINAL_ANSWER） | 20/20 | 20/20 | 20/20 |
| 拒答（UNKNOWN/拒答词） | 7/20 | 5/20 | 5/20 |
| NO_SEARCH / 无 retrieve | 0 / 0 | 0 / 0 | 0 / 0 |
| invalid_citation_total | 0 | 0 | 0 |
| 平均 sources | 6.0 | 6.0 | 6.0 |

- 三个集均**完全可运行**：无异常、无超时、无 NO_SEARCH、格式 100%，且严格正确率落在 10%~35%，不是地板（0%）也不是天花板（100%），具备区分度；
- 难度排序：2Wiki（35%）> HotpotQA（20%）> MuSiQue（10%）；MuSiQue 最难但并非全错。

## 3. 检索层命中

| 层 | HotpotQA（题均/命中题数） | 2Wiki | MuSiQue |
|---|---|---|---|
| L2_wiki | 8.0 / 20 | 8.0 / 20 | 8.0 / 20 |
| L5_kg | 3.0 / 20 | 3.0 / 20 | 3.0 / 20 |
| L4_web | 1.5 / 6 | 1.25 / 5 | 3.75 / 15 |
| L3_history | 0 | 0 | 0 |
| 题均总命中 | 12.5 | 12.2 | 14.8 |

观察：英文题仍全部触发 L2 中文维基与 L5 中文 KG（固定各 8/3 条），L4 联网在 MuSiQue 触发最频繁（15/20），与它最难/需要更多外部事实一致；L2/L5 对英文题可能主要是背景噪声，后续可检查英文检索支持。

## 4. 答案泄漏风险（初步）

| 信号 | HotpotQA | 2Wiki | MuSiQue |
|---|---|---|---|
| 可疑域名（huggingface/github/kaggle/csdn 等） | **1** | 0 | 0 |
| 来源中出现数据集名 | 1 | 0 | 0 |
| 来源中出现完整题干 | 0 | 0 | 0 |
| 来源中出现 gold 答案 | 4 | 4 | 3 |

- 发现 1 例明确可疑：**HOTPOT-3575** 的 L4_web 来源命中 `github.com/nickcdryan/textevolve/.../HOTPOTQA_script.py`（含数据集名与 gold），属于必须过滤的数据集镜像/脚本页；
- `gold_in_source` 9/60 多数来自正常维基/新闻页面（合理命中），但需与可疑域名结合判断；
- Pilot 阶段污染率低（1/60 ≈ 1.7%），但正式扩样必须加域名黑名单（huggingface/github/modelscope/kaggle/opendatalab/paperswithcode/csdn 等）并对可疑题剔除或人工复核。

## 5. 分解器（decompose_structured）表现

| 指标 | HotpotQA | 2Wiki | MuSiQue |
|---|---|---|---|
| 分解成功 | 20/20 | 20/20 | 20/20 |
| reasoning_only | 0 | 0 | 0 |
| 子问题数均值 | 1.55 | 2.15 | 2.30 |
| n_sub 分布 | 2×15, 0×4, 1×1 | 2×15, 4×3, 1×1, 0×1 | 2×11, 3×5, 4×2, 1×1, 0×1 |
| core 总数 / auxiliary 总数 | 31 / 0 | 43 / 0 | 46 / 0 |
| I-2 校验丢弃 | 0 | 1 | 1 |
| 分解耗时中位 | 1.42s | 1.34s | 1.18s |

- 三个集的短 2 跳事实题基本都被拆成 2~4 个 core 子问题，角色全部标为 core（无 auxiliary）——符合“答案链全为必需”的题型特征；P2 的 auxiliary 机制主要针对复杂约束题，在这三类短题上不触发是合理的；
- I-2 只丢弃 2/60（~3.3%）的子问题，需抽查是否是合理具体化被误杀；整体看分解器对英文多跳题可用；
- 有 6 题分解为空（split 回退单跳），但这些题仍可被 baseline 作答，无需强求多跳。

## 6. 耗时与成本估算

| 指标 | HotpotQA | 2Wiki | MuSiQue |
|---|---|---|---|
| 主链路单题耗时 median | 18.9s | 18.9s | 14.1s |
| mean | 18.0s | 17.6s | 14.5s |
| P90 | 20.8s | 20.1s | 19.0s |
| 分解检查额外 median | 1.4s | 1.3s | 1.2s |
| 观测 summary 调用/题 | 2.0 | 2.0 | 2.0 |

- 单题主链路约 **14~19s**（中位）；60 题 pilot 总墙钟约 20 分钟（含初始化）；
- summary 调用观测为每题 2 次，原因是首次输出常缺 `FINAL_ANSWER` 触发 P0 重试一次；后续可优化格式提示降低重试；
- 成本随模型 token 单价变化，但按调用数估算：每题至少 1 次 rewriter + 1 次 summary（+可能重试）+ 检索/分解调用；做 2 臂×K 次采样时成本按 `2×K×N` 线性放大（K=1 时每数据集 100 题约 40~55 分钟）。

## 7. 建议

### 结论：三个集均**值得纳入扩展评测集**
- 可运行性 100%、准确率非地板、无 NO_SEARCH、格式稳定；难度层次（10%~35%）适合作为扩展泛化集；
- 需先加泄漏过滤与答案归一化，再扩量。

### 保留/过滤建议
- 保留全部题型（HotpotQA bridge/comparison、2Wiki compositional/comparison/inference、MuSiQue 2~4hop）；
- 过滤：可疑域名来源题（如 HOTPOT-3575 类）先剔除或人工复核；`question_in_source` 命中直接剔除；
- 答案归一化：处理大小写/冠词/别名/单复数/标点（如 "Armenia" vs "Armenian" 这类当前 strict 判错的案例；pilot 中 HotpotQA-0478、2Wiki-5835、2Wiki-8545 属于答案表述差异）；同时保留官方 EM/F1 作为辅助指标。

### 建议样本量（分阶段）
1. **阶段二先扩到每集 100 题**（共 300 题，固定 seed、分层按 type/hop），跑 baseline vs multihop、K=3 多数票；预计墙钟：2 臂×300×~17s ≈ 3 小时（不含重试/并行优化）；
2. **统计功效**：按现有 15% 分歧率粗略估算，检出 5pp 需约 470 配对题、3pp 需约 1100 配对题；300 题可看方向但难以显著，若目标显著建议保留现有 232 为主表，扩展集逐步扩到 **每集 200~300 题（共 600~900）**，再视分歧率补到 1000+；
3. 三个集 validation 规模充足（HotpotQA 7.4k / 2Wiki 12.6k / MuSiQue 2.4k），可按需分层扩样；
4. 正式扩样前先修：泄漏域名黑名单、答案归一化、summary 首次缺 marker 的重试优化（降低 2 次/题成本）。

### 下一步（建议）
- 把 leak 过滤 + 答案归一化加入 `evals/eval_datasets.py` / 评测脚本；
- 用扩展集 100/集 跑一次 baseline vs multihop（K=3）确认相对差异与泄漏率；
- 之后决定是否把 300~600 题并入正式主表（保持 GAIA/BCZ 主分析 + 扩展集分层报告）。
