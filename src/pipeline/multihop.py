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
# P2 多跳编排守门（默认开）
export MULTIHOP_SUBQ_ROLES=1          # core/auxiliary 子问题角色
export MULTIHOP_SEARCH_OPTIONAL=0     # 是否额外检索 auxiliary（默认跳过）
export MULTIHOP_REASONING_GUARD=1     # reasoning_only 时跳过 planner 追加跳
export MULTIHOP_PLANNER_VALIDATE=1    # planner query 的 fills_gap + 锚定校验
# MuSiQue 类长链多跳的停止/预算改进（默认开）
export MULTIHOP_DYNAMIC_HOPS=1        # 按 core 子问题数放宽 max_hops（len(core)+1）
export MULTIHOP_MAX_HOPS_HARD=5       # 动态放宽后的硬上限
export MULTIHOP_ENSURE_CHAIN_HOPS=1   # 未执行的核心子问题 + 原问题覆盖不足时不早停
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
把已从证据中确认的中间实体名代入进去，且必须锚定原问题或证据中出现的实体。

如果缺失的是需要自身推理/计算的内容（数学、谜题、常识推断），而不是某个
外部可检索的具体事实，必须输出 enough=true，不要追加检索。

严格只输出一行 JSON，不要解释：
{"enough": true/false, "next_query": "...", "fills_gap": "这一步要补的缺失事实是什么"}
enough=true 时 next_query 与 fills_gap 可留空；enough=false 时 fills_gap 必填。"""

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
    fills_gap: str = ""


@dataclass
class MultiHopTrace:
    """整轮多跳的可观测记录（前端轨迹 / 评测统计都用它）。"""
    hops: list[HopRecord] = field(default_factory=list)
    stop_reason: str = ""
    sub_questions: list[str] = field(default_factory=list)
    dropped_sub_questions: list[str] = field(default_factory=list)
    optional_sub_questions: list[str] = field(default_factory=list)
    sub_question_roles: dict[str, str] = field(default_factory=dict)
    llm_calls: int = 0
    total_ms: int = 0

    def as_dict(self) -> dict:
        return {
            "stop_reason": self.stop_reason,
            "llm_calls": self.llm_calls,
            "total_ms": self.total_ms,
            "sub_questions": list(self.sub_questions),
            "dropped_sub_questions": list(self.dropped_sub_questions),
            "optional_sub_questions": list(self.optional_sub_questions),
            "sub_question_roles": dict(self.sub_question_roles),
            "hops": [
                {
                    "index": h.index, "query": h.query,
                    "passages": h.passages, "new_passages": h.new_passages,
                    "elapsed_ms": h.elapsed_ms, "stop_reason": h.stop_reason,
                    "dropped_passages": h.dropped_passages,
                    "fills_gap": h.fills_gap,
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
        subq_roles: Optional[bool] = None,
        search_optional: Optional[bool] = None,
        reasoning_guard: Optional[bool] = None,
        planner_validate: Optional[bool] = None,
        dynamic_hops: Optional[bool] = None,
        max_hops_hard: Optional[int] = None,
        ensure_chain_hops: Optional[bool] = None,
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
        self.subq_roles = (
            subq_roles if subq_roles is not None
            else _env_bool("MULTIHOP_SUBQ_ROLES", True)
        )
        self.search_optional = (
            search_optional if search_optional is not None
            else _env_bool("MULTIHOP_SEARCH_OPTIONAL", False)
        )
        self.reasoning_guard = (
            reasoning_guard if reasoning_guard is not None
            else _env_bool("MULTIHOP_REASONING_GUARD", True)
        )
        self.planner_validate = (
            planner_validate if planner_validate is not None
            else _env_bool("MULTIHOP_PLANNER_VALIDATE", True)
        )
        self.dynamic_hops = (
            dynamic_hops if dynamic_hops is not None
            else _env_bool("MULTIHOP_DYNAMIC_HOPS", True)
        )
        self.max_hops_hard = max(
            self.max_hops,
            max_hops_hard if max_hops_hard is not None
            else _env_int("MULTIHOP_MAX_HOPS_HARD", 5),
        )
        self.ensure_chain_hops = (
            ensure_chain_hops if ensure_chain_hops is not None
            else _env_bool("MULTIHOP_ENSURE_CHAIN_HOPS", True)
        )

    def _make_plan(self, question: str):
        """按 subq_roles 开关取结构化分解计划（失败降级为空计划）。"""
        if self.subq_roles and hasattr(_decomposer, "decompose_structured"):
            return _decomposer.decompose_structured(question)
        subs = _decomposer.decompose(question) or []
        return _decomposer.DecomposePlan(
            sub_questions=[_decomposer.SubQuestion(text=str(s), role="core") for s in subs],
            reasoning_only=False,
        )

    def _query_grounded(self, query: str, question: str, passages: list[Passage]) -> bool:
        parts: list[str] = []
        for p in passages[:3]:
            parts.append((getattr(p, "title", "") or "")[:80])
            parts.append((getattr(p, "text", "") or "")[:200])
        return _subq.is_query_grounded(query, question, "\n".join(parts))

    @staticmethod
    def _pick_next_sub(
        cands: list[str], passages: list[Passage], used: set[str]
    ) -> tuple[str, list[str]]:
        """从候选子问题里选出第一个尚未被证据覆盖的，并保留其余未覆盖者。"""
        remain: list[str] = []
        nq = ""
        for cand in cands:
            cand = (cand or "").strip()
            if not cand or cand in used:
                continue
            insuf_sub, _c, _m = _ans.is_evidence_insufficient(cand, passages)
            if insuf_sub and not nq:
                nq = cand
                remain.append(cand)
            elif not insuf_sub:
                continue
            else:
                remain.append(cand)
        return nq, remain

    # ------------------------------------------------------------------ #
    def _plan_next(self, question: str, passages: list[Passage]) -> tuple[bool, str, str]:
        """让 planner 判断是否够了、下一跳查什么、要补什么缺口。

        返回 (enough, next_query, fills_gap)；失败则 (True, "", "")。
        """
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
            return True, "", ""

        m = _JSON_RE.search(raw or "")
        if not m:
            return True, "", ""
        try:
            plan = json.loads(m.group(0))
        except Exception:
            return True, "", ""
        if plan.get("enough"):
            return True, "", ""
        return (
            False,
            str(plan.get("next_query") or "").strip(),
            str(plan.get("fills_gap") or "").strip(),
        )

    # ------------------------------------------------------------------ #
    def run(
        self,
        question: str,
        *,
        planning_question: Optional[str] = None,
        retrieve_kwargs: Optional[dict] = None,
        on_event: Optional[Callable[[dict], None]] = None,
    ) -> tuple[RetrievalResult, MultiHopTrace]:
        """执行多跳检索；返回与单跳兼容的结果 + 轨迹。

        Args:
            question: 检索用 query（可能是改写后的短 query），用于首跳/覆盖判定。
            planning_question: 分解、I-2 校验与 planner 使用的原始问题；
                缺省为 question。主链路会传原始用户问题，避免搜索引擎短 query
                丢失题干约束导致 core/auxiliary 拆偏。
        """
        t0 = time.perf_counter()
        kw = dict(retrieve_kwargs or {})
        trace = MultiHopTrace()
        pq = (planning_question or question or "").strip() or question

        def emit(stage: str, detail: str) -> None:
            if on_event is None:
                return
            try:
                on_event({"type": "step", "stage": stage, "title": stage, "detail": detail})
            except Exception:
                pass

        # 1) 分解（一次 LLM；失败/单跳则返回空）
        plan = _decomposer.DecomposePlan()
        core_texts: list[str] = []
        optional_texts: list[str] = []
        if self.enable_decompose:
            plan = self._make_plan(pq)
            kept_sqs = list(plan.sub_questions)
            trace.llm_calls += 1 if (kept_sqs or plan.reasoning_only) else 0
            if kept_sqs and self.validate_subq:
                texts = [sq.text for sq in kept_sqs]
                kept_texts, dropped = _subq.validate_sub_questions(pq, texts)
                if dropped:
                    trace.dropped_sub_questions = list(dropped)
                    emit(
                        "decompose_filter",
                        f"筛除 {len(dropped)} 个未锚定子问题：{'; '.join(d[:20] for d in dropped)}",
                    )
                kept_set = set(kept_texts)
                kept_sqs = [sq for sq in kept_sqs if sq.text in kept_set]
            if kept_sqs:
                core_sqs = [sq for sq in kept_sqs if sq.role == "core"]
                opt_sqs = [sq for sq in kept_sqs if sq.role == "auxiliary"]
                if not core_sqs:
                    core_sqs, opt_sqs = opt_sqs, []
                core_set = {sq.text for sq in core_sqs}
                core_texts = [sq.text for sq in kept_sqs if sq.text in core_set]
                optional_texts = [sq.text for sq in kept_sqs if sq.text not in core_set]
                trace.sub_questions = [sq.text for sq in kept_sqs]
                trace.optional_sub_questions = list(optional_texts)
                trace.sub_question_roles = {
                    sq.text: ("core" if sq.text in core_set else "auxiliary")
                    for sq in kept_sqs
                }
                opt_part = (
                    f" / {len(optional_texts)} 个辅助子问题" if optional_texts else ""
                )
                emit(
                    "decompose",
                    f"{len(core_texts)} 个核心子问题{opt_part}："
                    f"{'; '.join(s[:20] for s in core_texts)}",
                )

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
        pending_core = [s for s in core_texts if s not in used]
        pending_optional = (
            [s for s in optional_texts if s not in used] if self.search_optional else []
        )
        has_subs = bool(core_texts)
        # P2/MuSiQue 改进：按 core 子问题数动态放宽跳数上限（1 首跳 + N 条 core 链）
        effective_max_hops = self.max_hops
        if self.dynamic_hops and core_texts:
            effective_max_hops = max(
                self.max_hops, min(self.max_hops_hard, len(core_texts) + 1)
            )
        # P2：纯推理/计算题（无 core 子问题且 reasoning_only=true）不再触发 planner 追加跳
        skip_loop = bool(
            self.reasoning_guard and plan.reasoning_only and not core_texts
        )
        hop = 0
        if skip_loop:
            trace.stop_reason = "reasoning_only"
        while not skip_loop:
            if time.perf_counter() - t0 > self.budget_sec:
                trace.stop_reason = "budget"
                break
            if hop >= effective_max_hops - 1:
                trace.stop_reason = "max_hops"
                break

            # 停止判定分两种模式：
            #   A) 有 core 子问题 → 用「core 子问题覆盖率」驱动（auxiliary 默认不阻塞）；
            #   B) 无子问题（单跳题）→ 原问题覆盖率 gate + planner（带 P2 守门校验）。
            nq = ""
            fills_gap = ""
            if has_subs:
                nq, pending_core = self._pick_next_sub(pending_core, passages, used)
                if not nq and self.search_optional:
                    nq, pending_optional = self._pick_next_sub(
                        pending_optional, passages, used
                    )
                if (
                    not nq
                    and self.ensure_chain_hops
                    and len(core_texts) >= 2
                    and hop < effective_max_hops - 1
                ):
                    # 词面覆盖率把 core 子问题判成"已覆盖"时可能早停（MuSiQue 2hop
                    # 实测大量 1 跳即停）；若原问题覆盖仍不足且有 core 子问题从未
                    # 真正检索过，则补执行下一条链式子问题，防止假收敛。
                    unqueried = [s for s in core_texts if s not in used]
                    if unqueried:
                        insuf_q, _cq, _mq = _ans.is_evidence_insufficient(pq, passages)
                        if insuf_q:
                            nq = unqueried[0]
                if not nq:
                    trace.stop_reason = "subs_covered"
                    break
            else:
                insufficient, _cov, _missing = _ans.is_evidence_insufficient(question, passages)
                if not insufficient:
                    trace.stop_reason = "sufficient"
                    break
                enough, nq, fills_gap = self._plan_next(pq, passages)
                trace.llm_calls += 1
                if enough:
                    trace.stop_reason = "planner_enough"
                    break
                if not nq:
                    trace.stop_reason = "no_query"
                    break
                if self.planner_validate:
                    if not fills_gap:
                        trace.stop_reason = "planner_no_gap"
                        break
                    if not self._query_grounded(nq, question, passages):
                        trace.stop_reason = "planner_query_unanchored"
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
                fills_gap=fills_gap,
            ))
            emit(
                "hop",
                f"第 {hop} 跳「{nq[:30]}」新增 {new_cnt} 段"
                + (f"，筛除 {dropped_cnt} 段" if dropped_cnt else "")
                + (f"，缺口：{fills_gap[:30]}" if fills_gap else ""),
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
