# -*- coding: utf-8 -*-
"""MuSiQue 类长链多跳改进：动态跳数上限 + 链式补跳守卫。"""
from __future__ import annotations

from src.pipeline import decomposer
from src.pipeline import multihop as mh
from src.rag.types import Passage, RetrievalResult


class FakeRetriever:
    def __init__(self, plan):
        self.plan = plan
        self.calls = []

    def retrieve(self, query, **kw):
        self.calls.append(query)
        return self.plan.get(query) or RetrievalResult(
            query=query, passages=[Passage(text=f"evidence for {query}")], confidence=0.4
        )


def _plan(pairs):
    return decomposer.DecomposePlan(
        sub_questions=[decomposer.SubQuestion(text=t, role=r) for t, r in pairs]
    )


def _p(t):
    return Passage(text=t, metadata={"calibrated": 0.9})


def test_dynamic_hops_allows_long_chain(monkeypatch):
    q = "Q"
    subs = ["sub A", "sub B", "sub C"]
    plan = _plan([(s, "core") for s in subs])
    monkeypatch.setattr(mh._decomposer, "decompose_structured", lambda q, **kw: plan)
    monkeypatch.setattr(
        mh._ans, "is_evidence_insufficient", lambda query, passages, **kw: (True, 0.0, set())
    )
    retr = FakeRetriever({q: RetrievalResult(query=q, passages=[_p("first")])})
    lc = mh.LoopController(retr, max_hops=3, filter_evidence=False, dynamic_hops=True)
    _res, trace = lc.run(q)
    assert trace.stop_reason == "max_hops"
    assert len(trace.hops) == 4          # 1 首跳 + 3 core 链（动态放宽到 4）
    assert retr.calls == [q] + subs

    retr2 = FakeRetriever({q: RetrievalResult(query=q, passages=[_p("first")])})
    lc2 = mh.LoopController(retr2, max_hops=3, filter_evidence=False, dynamic_hops=False)
    _res2, trace2 = lc2.run(q)
    assert len(trace2.hops) == 3          # 旧行为：最多 3 跳
    assert retr2.calls == [q] + subs[:2]


def test_ensure_chain_hops_forces_unqueried_cores_when_original_uncovered(monkeypatch):
    q = "original question"
    subs = ["sub A", "sub B"]
    plan = _plan([(s, "core") for s in subs])
    monkeypatch.setattr(mh._decomposer, "decompose_structured", lambda q, **kw: plan)

    def insuf(query, passages, **kw):
        # 子问题都被词面覆盖判 False，但原问题仍覆盖不足
        return (query == q, 0.0, set())

    monkeypatch.setattr(mh._ans, "is_evidence_insufficient", insuf)
    retr = FakeRetriever({q: RetrievalResult(query=q, passages=[_p("first")])})
    lc = mh.LoopController(retr, max_hops=4, filter_evidence=False, ensure_chain_hops=True, validate_subq=False)
    _res, trace = lc.run(q)
    assert retr.calls == [q, "sub A", "sub B"]
    assert trace.stop_reason == "subs_covered"


def test_ensure_chain_hops_disabled_stops_early(monkeypatch):
    q = "original question"
    plan = _plan([("sub A", "core"), ("sub B", "core")])
    monkeypatch.setattr(mh._decomposer, "decompose_structured", lambda q, **kw: plan)
    monkeypatch.setattr(
        mh._ans, "is_evidence_insufficient",
        lambda query, passages, **kw: (query == q, 0.0, set()),
    )
    retr = FakeRetriever({q: RetrievalResult(query=q, passages=[_p("first")])})
    lc = mh.LoopController(retr, max_hops=3, filter_evidence=False, ensure_chain_hops=False, validate_subq=False)
    _res, trace = lc.run(q)
    assert retr.calls == [q]
    assert trace.stop_reason == "subs_covered"
    assert len(trace.hops) == 1


def test_ensure_chain_hops_does_not_force_when_original_covered(monkeypatch):
    q = "original question"
    plan = _plan([("sub A", "core"), ("sub B", "core")])
    monkeypatch.setattr(mh._decomposer, "decompose_structured", lambda q, **kw: plan)
    monkeypatch.setattr(
        mh._ans, "is_evidence_insufficient", lambda query, passages, **kw: (False, 1.0, set())
    )
    retr = FakeRetriever({q: RetrievalResult(query=q, passages=[_p("first")])})
    lc = mh.LoopController(retr, max_hops=3, filter_evidence=False, ensure_chain_hops=True, validate_subq=False)
    _res, trace = lc.run(q)
    assert retr.calls == [q]
    assert trace.stop_reason == "subs_covered"
