# src/pipeline/decomposer.py
"""问题分解器：把复杂问题拆成**有先后依赖**的子问题，供多跳循环逐跳检索。

设计取舍
────────────────────────────────────────────────────────────────────
* 不追求"分解得越细越好"。子问题过多会直接放大跳数与成本，实测 2~4 个
  是最稳的区间；拆不出来时宁可返回空列表，让循环退化回单跳。
* 分解只做**一次** LLM 调用，放在循环之前；循环里不再反复分解，
  避免"分解—检索—再分解"的成本螺旋。
* 解析失败一律返回空列表（而不是抛异常）：多跳是增强功能，
  不能因为它挂掉而拖垮整条主链路。
"""
from __future__ import annotations

import json
import re
from typing import Optional

from src.core import llm_client

_DECOMPOSE_SYS = """你是检索规划器。请判断用户问题能否**一次检索**回答。

若不能，把它拆成 2~4 个**有先后依赖**的子问题，每个子问题都必须是
可独立检索的完整问句；后面的子问题可以引用前面的结论（用"它/该实体"指代）。

严格只输出一行 JSON，不要解释：
{"sub_questions": ["子问题1", "子问题2"]}

若问题一次检索就能回答，输出：
{"sub_questions": []}"""

_JSON_RE = re.compile(r"\{.*\}", re.S)


def decompose(
    question: str,
    *,
    max_subs: int = 4,
    stage: str = "rewriter",
    timeout: Optional[float] = None,
) -> list[str]:
    """把问题拆成子问题列表；单跳问题返回 []（表示不需要多跳）。"""
    q = (question or "").strip()
    if len(q) < 8:
        return []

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
        return []

    m = _JSON_RE.search(raw or "")
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except Exception:
        return []

    subs = data.get("sub_questions") or []
    out: list[str] = []
    for s in subs:
        s = str(s).strip()
        if s and s not in out and s != q:
            out.append(s)
    return out[:max_subs]
