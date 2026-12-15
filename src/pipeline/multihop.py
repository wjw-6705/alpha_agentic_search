# src/pipeline/multihop.py
"""多跳检索的循环控制器（项目路线图第一项的生产版实现）。

职责
────────────────────────────────────────────────────────────────────
给定一个复杂问题，把「分解 → 逐跳检索 → 证据累加 → 停止判定」串成一个
**有预算约束**的循环，并返回与单跳完全兼容的 `RetrievalResult`，
这样上层（agent / 前端 / 评测）不需要为多跳写第二套代码。

三条硬约束（都是踩坑换来的）
────────────────────────────────────────────────────────────────────
1. **必须能停**：max_hops / 时间预算 / LLM 调用预算，任一超限立即收手。
   没有预算的 loop 在评测里会把单题拖到 400s+。
2. **必须能证明有收益**：连续两跳没有新增证据就停（no_new_evidence），
   避免"planner 原地打转"——这是评测里最常见的无效循环形态。
3. **必须可降级**：分解失败、planner 失败、检索异常都退化为单跳结果，
   绝不抛异常到主链路。

开关
────────────────────────────────────────────────────────────────────
```bash
export MULTIHOP_ENABLED=1     # 打开（默认关闭，保证基线行为不变）
export MULTIHOP_MAX_HOPS=3
export MULTIHOP_BUDGET_SEC=120
export MULTIHOP_DECOMPOSE=1   # 0 = 关闭 LLM 分解，只用 planner
# I-2 分解实体校验：子问题须锚定原问题实体或链式指代（默认开）
export MULTIHOP_VALIDATE_SUBQ=1
# I-1 跳间证据筛选：第 2 跳起先剔除明显低相关段落再合并（默认开）
export MULTIHOP_FILTER_EVIDENCE=1
export MULTIHOP_HOP_MIN_RELEVANCE=0.3
export MULTIHOP_HOP_MAX_PASSAGES=6
```
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from src.core import llm_client
from src.pipeline import decomposer as _decomposer
from src.pipeline import evidence_filter as _evf
from src.pipeline import subq_validator as _subq
from src.rag import answerability as _ans
from src.rag.types import Passage, RetrievalResult

_PLANNER_SYS = """你是检索规划器。给定用户问题和已检索到的证据，判断证据是否足以完整回答。
若不足，给出**下一步应该检索的具体 query**：必须是可独立检索的完整问句，
把已从证据中确认的中间实体名代入进去。
严格只输出一行 JSON：{"enough": true/false, "next_query": "..."}"""

_JSON_RE = re.compile(r"\{.*\}", re.S)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class HopRecord:
    """一次检索跳。"""
    index: int
    query: str
    passages: int = 0
    new_passages: int = 0
    elapsed_ms: int = 0
    stop_reason: str = ""
    dropped_passages: int = 0


@dataclass
class MultiHopTrace:
    """整轮多跳的可观测记录（前端轨迹 / 评测统计都用它）。"""
    hops: list[HopRecord] = field(default_factory=list)
    stop_reason: str = ""
    sub_questions: list[str] = field(default_factory=list)
    dropped_sub_questions: list[str] = field(default_factory=list)
    llm_calls: int = 0
    total_ms: int = 0

    def as_dict(self) -> dict:
        return {
            "stop_reason": self.stop_reason,
            "llm_calls": self.llm_calls,
            "total_ms": self.total_ms,
            "sub_questions": list(self.sub_questions),
            "dropped_sub_questions": list(self.dropped_sub_questions),
            "hops": [
                {
                    "index": h.index, "query": h.query,
                    "passages": h.passages, "new_passages": h.new_passages,
                    "elapsed_ms": h.elapsed_ms, "stop_reason": h.stop_reason,
                    "dropped_passages": h.dropped_passages,
                }
                for h in self.hops
            ],
        }


def _merge_passages(base: list[Passage], extra: list[Passage]) -> list[Passage]:
    """按正文前 120 字去重后拼接，保留先到者（首跳命中优先）。"""
    seen: set[str] = set()
    out: list[Passage] = []
    for p in list(base) + list(extra):
        key = (getattr(p, "text", "") or "")[:120]
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


class LoopController:
    """多跳检索循环：分解 → 逐跳检索 → 累加证据 → 停止。"""

    def __init__(
        self,
        retriever,
        *,
        max_hops: Optional[int] = None,
        budget_sec: Optional[float] = None,
        enable_decompose: Optional[bool] = None,
        min_new_passages: int = 1,
        planner_stage: str = "rewriter",
        validate_subq: Optional[bool] = None,
        filter_evidence: Optional[bool] = None,
        min_relevance: Optional[float] = None,
        max_passages_per_hop: Optional[int] = None,
    ) -> None:
        self.retriever = retriever
        self.max_hops = max_hops if max_hops is not None else _env_int("MULTIHOP_MAX_HOPS", 3)
        self.budget_sec = budget_sec if budget_sec is not None else _env_float("MULTIHOP_BUDGET_SEC", 120.0)
        self.enable_decompose = enable_decompose if enable_decompose is not None else _env_bool("MULTIHOP_DECOMPOSE", True)
        self.min_new_passages = max(0, min_new_passages)
        self.planner_stage = planner_stage
        self.validate_subq = (
            validate_subq if validate_subq is not None
            else _env_bool("MULTIHOP_VALIDATE_SUBQ", True)
        )
        self.filter_evidence = (
            filter_evidence if filter_evidence is not None
            else _env_bool("MULTIHOP_FILTER_EVIDENCE", True)
        )
        self.min_relevance = (
            min_relevance if min_relevance is not None
            else _env_float("MULTIHOP_HOP_MIN_RELEVANCE", _evf.DEFAULT_MIN_RELEVANCE)
        )
        self.max_passages_per_hop = (
            max_passages_per_hop if max_passages_per_hop is not None
            else _env_int("MULTIHOP_HOP_MAX_PASSAGES", _evf.DEFAULT_MAX_KEEP)
        )

    # ------------------------------------------------------------------ #
    def _plan_next(self, question: str, passages: list[Passage]) -> tuple[bool, str]:
        """让 planner 判断是否够了、下一跳查什么。失败则返回 (True, "")。"""
        block = "\n\n".join(
            f"[{i}] {p.title or p.layer}\n{p.text[:300]}"
            for i, p in enumerate(passages[:6], 1)
        )
        try:
            raw = llm_client.chat(
                self.planner_stage,
                [
                    {"role": "system", "content": _PLANNER_SYS},
                    {"role": "user", "content": f"{block}\n\n问题：{question}"},
                ],
            )
        except Exception as e:
            print(f"[multihop] planner 失败，停止迭代: {type(e).__name__}")
            return True, ""

        m = _JSON_RE.search(raw or "")
        if not m:
            return True, ""
        try:
            plan = json.loads(m.group(0))
        except Exception:
            return True, ""
        if plan.get("enough"):
            return True, ""
        return False, str(plan.get("next_query") or "").strip()

    # ------------------------------------------------------------------ #
    def run(
        self,
        question: str,
        *,
        retrieve_kwargs: Optional[dict] = None,
        on_event: Optional[Callable[[dict], None]] = None,
    ) -> tuple[RetrievalResult, MultiHopTrace]:
        """执行多跳检索；返回与单跳兼容的结果 + 轨迹。"""
        t0 = time.perf_counter()
        kw = dict(retrieve_kwargs or {})
        trace = MultiHopTrace()

        def emit(stage: str, detail: str) -> None:
            if on_event is None:
                return
            try:
                on_event({"type": "step", "stage": stage, "title": stage, "detail": detail})
            except Exception:
                pass

        # 1) 分解（一次 LLM；失败/单跳则返回空）
        subs: list[str] = []
        if self.enable_decompose:
            subs = _decomposer.decompose(question)
            trace.llm_calls += 1 if subs else 0
            if subs and self.validate_subq:
                kept, dropped = _subq.validate_sub_questions(question, subs)
                if dropped:
                    trace.dropped_sub_questions = list(dropped)
                    emit(
                        "decompose_filter",
                        f"筛除 {len(dropped)} 个未锚定子问题：{'; '.join(d[:20] for d in dropped)}",
                    )
                subs = kept
            if subs:
                trace.sub_questions = list(subs)
                emit("decompose", f"{len(subs)} 个子问题：{'; '.join(s[:20] for s in subs)}")

        # 2) 首跳
        _t = time.perf_counter()
        first = self.retriever.retrieve(question, **kw)
        passages = list(first.passages)
        layer_hits = dict(first.layer_hits or {})
        web_fallback = bool(getattr(first, "web_fallback", False))
        confidence = float(getattr(first, "confidence", 0.0) or 0.0)
        trace.hops.append(HopRecord(
            index=0, query=question, passages=len(passages), new_passages=len(passages),
            elapsed_ms=int((time.perf_counter() - _t) * 1000),
        ))

        used: set[str] = {question}
        pending = [s for s in subs if s not in used]
        hop = 0
        while True:
            if time.perf_counter() - t0 > self.budget_sec:
                trace.stop_reason = "budget"
                break
            if hop >= self.max_hops - 1:
                trace.stop_reason = "max_hops"
                break

            # 停止判定分两种模式：
            #   A) 有子问题 → 用「子问题覆盖率」驱动。原问题整体覆盖率会被
            #      "人口""大学"这类词偶然命中而误判为充分（实测首跳就停），
            #      必须逐个检查子问题，才能把分解真正执行下去。
            #   B) 无子问题（单跳题）→ 退回原问题覆盖率 gate + planner。
            nq = ""
            if pending:
                remain: list[str] = []
                for cand in pending:
                    cand = cand.strip()
                    if not cand or cand in used:
                        continue
                    insuf_sub, _c, _m = _ans.is_evidence_insufficient(cand, passages)
                    if insuf_sub and not nq:
                        nq = cand          # 第一个尚未被证据覆盖的子问题
                        remain.append(cand)  # 留到下一轮再判断
                    elif not insuf_sub:
                        continue            # 已覆盖，丢弃
                    else:
                        remain.append(cand)
                pending = remain
                if not nq:
                    trace.stop_reason = "subs_covered"
                    break
            else:
                insufficient, _cov, _missing = _ans.is_evidence_insufficient(question, passages)
                if not insufficient:
                    trace.stop_reason = "sufficient"
                    break
                enough, nq = self._plan_next(question, passages)
                trace.llm_calls += 1
                if enough:
                    trace.stop_reason = "planner_enough"
                    break

            if not nq:
                trace.stop_reason = "no_query"
                break
            if nq in used:
                trace.stop_reason = "duplicate_query"
                break

            used.add(nq)
            hop += 1
            _t = time.perf_counter()
            try:
                r = self.retriever.retrieve(nq, **kw)
            except Exception as e:
                print(f"[multihop] 第 {hop} 跳检索失败: {type(e).__name__}")
                trace.stop_reason = "retrieve_error"
                break

            raw_passages = list(r.passages)
            hop_passages = raw_passages
            dropped_cnt = 0
            if self.filter_evidence and hop_passages:
                hop_passages, dropped_cnt = _evf.filter_hop_passages(
                    hop_passages,
                    min_relevance=self.min_relevance,
                    max_keep=self.max_passages_per_hop,
                )
            merged = _merge_passages(passages, hop_passages)
            new_cnt = len(merged) - len(passages)
            passages = merged
            for k, v in (r.layer_hits or {}).items():
                layer_hits[k] = layer_hits.get(k, 0) + int(v)
            web_fallback = web_fallback or bool(getattr(r, "web_fallback", False))
            confidence = max(confidence, float(getattr(r, "confidence", 0.0) or 0.0))
            trace.hops.append(HopRecord(
                index=hop, query=nq, passages=len(raw_passages), new_passages=new_cnt,
                elapsed_ms=int((time.perf_counter() - _t) * 1000),
                dropped_passages=dropped_cnt,
            ))
            emit(
                "hop",
                f"第 {hop} 跳「{nq[:30]}」新增 {new_cnt} 段"
                + (f"，筛除 {dropped_cnt} 段" if dropped_cnt else ""),
            )

            if new_cnt < self.min_new_passages:
                trace.stop_reason = "no_new_evidence"
                break

        # 3) 收尾：用最终证据重算覆盖率/可答性
        insufficient, cov, missing = _ans.is_evidence_insufficient(question, passages)
        trace.total_ms = int((time.perf_counter() - t0) * 1000)
        if not trace.stop_reason:
            trace.stop_reason = "sufficient" if not insufficient else "exhausted"
        emit("stop", f"{trace.stop_reason}（{len(trace.hops)} 跳 / {trace.total_ms}ms）")

        result = RetrievalResult(
            query=question,
            passages=passages,
            layer_hits=layer_hits,
            cache_hit=bool(getattr(first, "cache_hit", False)),
            cache_answer=getattr(first, "cache_answer", None),
            confidence=confidence,
            low_evidence=insufficient or confidence < 0.3,
            web_fallback=web_fallback,
            term_coverage=cov,
            missing_terms=sorted(missing)[:20],
        )
        return result, trace
