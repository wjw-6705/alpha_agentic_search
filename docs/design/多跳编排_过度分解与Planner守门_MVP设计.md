# 多跳编排：过度分解与 Planner 误触发守门（P2）MVP 设计

> 对应 8 例退化归因的第三类问题：BCZ-202（辅助线索当硬门槛）与 GAIA-008（纯推理题 planner 误触发）。

## 1. 目标
- 分解阶段区分 `core`（答案链必答）与 `auxiliary`（辅助核验，可选）；循环只以 core 覆盖驱动停止，optional 默认跳过。
- 纯推理/数学谜题：分解输出 `reasoning_only=true`，首跳后直接停止，不调用 planner、不追加跳。
- planner 下一跳必须给出 `fills_gap`（要补的缺失事实），并通过实体/词面锚定校验。
- 不新增 LLM 调用、可开关、可降级、trace 可观测。

## 2. 改动内容

| 文件 | 改动 |
|---|---|
| `src/pipeline/decomposer.py` | 新增 `SubQuestion(text, role)` / `DecomposePlan(sub_questions, reasoning_only)` / `decompose_structured()`；prompt 输出 core/auxiliary 与 reasoning_only；`decompose()` 保留为兼容包装 |
| `src/pipeline/multihop.py` | pending 分 core/optional；`MULTIHOP_SEARCH_OPTIONAL` 默认跳过 optional；`reasoning_only` 守卫跳过 planner；planner prompt 增加 `fills_gap` + `_query_grounded` 锚定校验；trace 扩展 |
| `src/pipeline/subq_validator.py` | 新增 `is_query_grounded(query, question, evidence_text)`，复用 I-2 锚点规则校验 planner 下一跳 |
| `tests/test_p2_orchestration.py` | 结构化分解解析、可选子问题跳过/按需检索、reasoning_only 守卫、planner 校验与 trace 单测 |

## 3. 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `MULTIHOP_SUBQ_ROLES` | `1` | core/auxiliary 角色；0=旧行为（均 core） |
| `MULTIHOP_SEARCH_OPTIONAL` | `0` | 是否在 core 覆盖后继续检索 auxiliary |
| `MULTIHOP_REASONING_GUARD` | `1` | reasoning_only 时跳过 planner |
| `MULTIHOP_PLANNER_VALIDATE` | `1` | 要求 fills_gap 非空且 query 锚定 |

## 4. Trace 扩展
- `MultiHopTrace.optional_sub_questions`、`sub_question_roles`；
- `HopRecord.fills_gap`；
- 新停止原因：`reasoning_only`、`planner_no_gap`、`planner_query_unanchored`。

## 5. 冒烟结果（2026-12-15，glm-4.6）
- GAIA-008：`reasoning_only=True` → `stop=reasoning_only`，`hops=1`，无 planner 调用（3.9s；历史 2 跳/35.9s）。
- BCZ-202：core=“哪款沙盒生存游戏…经典地图原型是真实岛屿”，auxiliary=“该游戏成就数目是否约为70”；optional 被跳过，`stop=subs_covered`，`hops=2`（历史 3 跳 max_hops 追成就数）。
