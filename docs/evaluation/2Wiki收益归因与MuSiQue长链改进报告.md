# 2Wiki 收益归因与 MuSiQue 长链改进报告

日期：2026-12-17　数据：`evals/out/expanded_300_eval.json`（300 题）、`evals/out/musique_improved_eval.json`（MuSiQue 100 改进版）

## 一、2Wiki 为什么有效

### 1.1 分题型结果

| 题型 | n | baseline strict | multihop strict | 修好/弄坏 | 多跳平均跳数 | 主要停因 |
|---|---|---|---|---|---|---|
| bridge_comparison | 22 | 5 | **13（+8）** | 8 / 0 | 多数 2 跳 | subs_covered 19 |
| comparison | 24 | 16 | **18（+2）** | 2 / 0 | 1~2 跳 | subs_covered 22 |
| compositional | 42 | 11 | 10（−1） | 1 / 2 | 1~2 跳 | subs_covered 39 |
| inference | 12 | 5 | 5（0） | 0 / 0 | 1~2 跳 | subs_covered 9 |

### 1.2 机制
- 收益集中在 **并列实体比较类**（bridge_comparison + comparison，共修 10、破 0）；
- 分解出的核心子问题是**对称属性查找**：`Who directed film A/B?` → `When was director of A/B born/died?`；
- 首跳通常已召回候选实体/部分属性，第 2 跳精准补齐缺失属性，基线容易选错候选或答 UNKNOWN，多跳修正；
- 修好的 11 题大多 2 跳即停（`subs_covered`），说明 2 跳足够、不靠堆跳数；
- 2 个弄坏例：`2WIKI-3518`（答案对但日期语言格式不同 `22 November 2002` vs `2002年11月22日`，归一化问题）、`2WIKI-6936`（多跳过度保守拒答，基线正确）。

### 1.3 推广到类似问题
1. 问题类型路由：比较/并列实体问句（which … earlier/later/same/both、two entities）优先走多跳；可复用 `entities.extract_parallel_entities` + 比较词规则；
2. 分解模板：对 comparison 显式产出「实体 A 属性 / 实体 B 属性 / 比较」的 core 子问题；
3. 答案归一化：补齐英文/中文日期、数字、别名等价；
4. compositional（film→director→birthplace）仍无收益，需单独分析链式实体消解。

## 二、MuSiQue 长链多跳诊断与改进

### 2.1 诊断（改进前 100 题）
- 分跳数：2hop 13→13、3hop 8→7、4hop 2→1，无收益；
- **25 题因 `max_hops=3` 截断**（3hop 14、4hop 10、2hop 1），固定预算 1 首跳 + 2 子问题跳，跑不完 3~4 跳链；
- 95 题存在 `len(sub_questions) > 已执行额外跳数`；其中 38 题首跳即 `subs_covered` 早停（词面覆盖率误判覆盖）；
- 证据段数随跳数增加：3hop 6→10.1，4hop 6→10.4；多跳拒答 12→5 但错误答案增多。

### 2.2 已实现改进（`src/pipeline/multihop.py`）
- `MULTIHOP_DYNAMIC_HOPS=1` + `MULTIHOP_MAX_HOPS_HARD=5`：
  `effective_max_hops = max(max_hops, min(5, len(core_subquestions)+1))`；
- `MULTIHOP_ENSURE_CHAIN_HOPS=1`：
  当 `subs_covered` 将停止但原问题覆盖仍不足、且存在从未检索过的 core 子问题时，强制补执行下一条链式核心子问题；
- 新增 `tests/test_longchain_hops.py`（4 用例，相关测试全部通过）。

### 2.3 MuSiQue 100 题复核结果

| 指标 | baseline | 原 multihop | 改进 multihop |
|---|---|---|---|
| strict 答对 | 23/100 | 21/100 | **23/100** |
| normalized EM | 17 | 15 | 16 |
| 平均 F1 | 0.268 | 0.262 | 0.230 |
| 拒答 | 12 | 5 | 7 |
| 平均跳数 | 1.00 | 1.85 | **2.20** |
| max_hops 停止 | — | 25 | 31（跳数上限已放宽到 4~5，但仍有 4hop 用尽） |

- 改进版 vs 原 multihop：**修好 7 / 弄坏 5**（净 +2，p=0.774）；vs baseline：修 6 / 破 6（净 0，p=1.0）；
- 典型修复：MUSIQUE-1366（Toronto Coach Terminal）、MUSIQUE-1434（South Central Coast）、MUSIQUE-0732、MUSIQUE-0210 等；
- 新退化：MUSIQUE-2346（多执行 2 跳后选错车手）、MUSIQUE-1956（拒答）、MUSIQUE-1263/1279（日期答错）等；
- 分跳数：2hop strict 13→15（改善），3hop 8→7（未过 baseline），4hop 2→1（仍最难）。

### 2.4 结论
- 动态跳数 + 链式补跳修复了一部分截断/早停案例（对 old multihop 净 +2），但 **MuSiQue 整体仍未超过 baseline**；
- 单纯"多查几跳"带来新退化：长链证据累积（题均 10 段、上下文 ~5.8k 字符）后，中间实体选错/证据稀释/拒答波动；
- 下一步应针对**证据聚合与中间实体校验**：
  - 对每一步的中间答案做实体锚定/一致性检查（避免跳到错误实体后继续链式推理）；
  - 聚合时区分"已支持中间结论的证据"与新增噪声/预算管理；
  - 失败题需人工核对是否为内容审核/采样噪声（本轮 7 条内容审核错误）。
