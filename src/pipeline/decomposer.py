# src/pipeline/decomposer.py
"""问题分解器：把复杂问题拆成**有先后依赖**的子问题，供多跳循环逐跳检索。

P2 扩展（2026-12-15）
────────────────────────────────────────────────────────────────────
* 每个子问题带 role：`core`（答案链必答）/ `auxiliary`（辅助核验，可选）；
  循环只为 core 子问题负责，optional 不阻塞停止/作答。
* 当问题属于纯推理/数学/谜题（外部检索补不到答案）时输出
  `reasoning_only: true`，供循环跳过 planner 追加跳。
* 解析同时兼容旧格式（纯字符串列表）与新的对象列表，失败仍返回空计划。

设计取舍
────────────────────────────────────────────────────────────────────
* 不追求"分解得越细越好"。子问题过多会直接放大跳数与成本，实测 2~4 个
  是最稳的区间；拆不出来时宁可返回空列表，让循环退化回单跳。
* 分解只做**一次** LLM 调用，放在循环之前；循环里不再反复分解，
  避免"分解—检索—再分解"的成本螺旋。
* 解析失败一律返回空计划（而不是抛异常）：多跳是增强功能，
  不能因为它挂掉而拖垮整条主链路。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from src.core import llm_client


@dataclass
class SubQuestion:
    text: str
    role: str = "core"        # "core" | "auxiliary"


@dataclass
class DecomposePlan:
    sub_questions: list[SubQuestion] = field(default_factory=list)
    reasoning_only: bool = False


_DECOMPOSE_SYS = """你是检索规划器。请判断用户问题能否**一次检索**回答，以及是否为纯推理题。

情况 A：需要多跳检索
把它拆成 2~4 个**有先后依赖**的子问题，每个子问题都是可独立检索的完整问句；
后面的子问题可以引用前面的结论（用"它/该实体"指代）。
每个子问题必须带 role：
- "core"：直接推导最终答案所必需的一环；
- "auxiliary"：仅用于核验旁证/额外数字/附加细节，即使未查到也不妨碍给出最佳答案。
不要把辅助核验（如"某成就是否约 70"）混进 core；含辅助数字的复合约束应拆成
一条 core 识别链 + 一条 auxiliary 核验。
严格只输出一行 JSON，不要解释：
{"sub_questions": [{"question": "子问题1", "role": "core"}, {"question": "子问题2", "role": "auxiliary"}], "reasoning_only": false}

情况 B：需要一次检索即可（单跳事实题）
{"sub_questions": [], "reasoning_only": false}

情况 C：纯推理/数学/谜题，答案靠计算或常识推导，外部检索补不到答案
{"sub_questions": [], "reasoning_only": true}"""

_JSON_RE = re.compile(r"\{.*\}", re.S)
_AUX_ROLES = {"auxiliary", "optional", "verify", "verification"}


def _as_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def decompose_structured(
    question: str,
    *,
    max_subs: int = 4,
    stage: str = "rewriter",
    timeout: Optional[float] = None,
) -> DecomposePlan:
    """结构化分解：返回带 role 的子问题列表与 reasoning_only 标志。"""
    q = (question or "").strip()
    if len(q) < 8:
        return DecomposePlan()

    try:
        raw = llm_client.chat(
            stage,
            [
                {"role": "system", "content": _DECOMPOSE_SYS},
                {"role": "user", "content": q},
            ],
            **({"timeout": timeout} if timeout else {}),
        )
    except Exception as e:  # 多跳是增强，不能拖垮主链路
        print(f"[decomposer] LLM 调用失败，退化为单跳: {type(e).__name__}")
        return DecomposePlan()

    m = _JSON_RE.search(raw or "")
    if not m:
        return DecomposePlan()
    try:
        data = json.loads(m.group(0))
    except Exception:
        return DecomposePlan()

    raw_subs = data.get("sub_questions") or []
    out: list[SubQuestion] = []
    seen: set[str] = set()
    for item in raw_subs:
        role = "core"
        if isinstance(item, dict):
            text = str(item.get("question") or item.get("text") or "").strip()
            r = str(item.get("role") or "").strip().lower()
            if r in _AUX_ROLES or item.get("optional") is True or item.get("required") is False:
                role = "auxiliary"
        else:
            text = str(item).strip()
        if not text or text == q or text in seen:
            continue
        seen.add(text)
        out.append(SubQuestion(text=text, role=role))

    out = out[:max_subs]
    reasoning_only = _as_bool(data.get("reasoning_only")) and not out
    return DecomposePlan(sub_questions=out, reasoning_only=reasoning_only)


def decompose(
    question: str,
    *,
    max_subs: int = 4,
    stage: str = "rewriter",
    timeout: Optional[float] = None,
) -> list[str]:
    """兼容包装：只返回子问题文本列表（单跳/无法分解返回 []）。"""
    plan = decompose_structured(
        question, max_subs=max_subs, stage=stage, timeout=timeout
    )
    return [sq.text for sq in plan.sub_questions]
