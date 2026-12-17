# -*- coding: utf-8 -*-
"""P2 MVP：结构化分解（core/auxiliary）、reasoning_only 守卫与 planner 校验。"""
from __future__ import annotations

import json

from src.pipeline import decomposer
from src.pipeline import multihop as mh
from src.pipeline import subq_validator as sv
from src.rag.types import Passage, RetrievalResult


def _p(text: str, *, calibrated: float = 0.9) -> Passage:
    return Passage(text=text, metadata={"calibrated": calibrated})


class FakeRetriever:
    def __init__(self, plan: dict):
        self.plan = plan
        self.calls: list[str] = []

    def retrieve(self, query: str, **kwargs) -> RetrievalResult:
        self.calls.append(query)
        return self.plan.get(query) or RetrievalResult(query=query, passages=[], confidence=0.4)


# ============================================================
#                  1. 结构化分解与兼容解析
# ============================================================
class TestStructuredDecompose:
    def test_parses_roles_and_compat_strings(self, monkeypatch):
        payload = {
            "sub_questions": [
                {"question": "核心子问题一？", "role": "core"},
                {"question": "辅助核验子问题二？", "role": "auxiliary"},
                {"question": "旧格式字符串子问题？"},
                {"question": "核心子问题一？", "role": "core"},  # 重复
            ],
            "reasoning_only": False,
        }
        monkeypatch.setattr(
            decomposer.llm_client, "chat", lambda *a, **k: json.dumps(payload)
        )
        plan = decomposer.decompose_structured("这是一个足够长的测试问题用于触发分解")
        assert [sq.text for sq in plan.sub_questions] == [
            "核心子问题一？", "辅助核验子问题二？", "旧格式字符串子问题？",
        ]
        assert [sq.role for sq in plan.sub_questions] == ["core", "auxiliary", "core"]
        assert plan.reasoning_only is False
        assert decomposer.decompose("这是一个足够长的测试问题用于触发分解") == [
            "核心子问题一？", "辅助核验子问题二？", "旧格式字符串子问题？",
        ]

    def test_reasoning_only_when_no_subs(self, monkeypatch):
        monkeypatch.setattr(
            decomposer.llm_client,
            "chat",
            lambda *a, **k: '{"sub_questions": [], "reasoning_only": true}',
        )
        plan = decomposer.decompose_structured("一个需要自己推理计算的谜题问题")
        assert plan.sub_questions == []
        assert plan.reasoning_only is True

    def test_reasoning_only_ignored_when_subs_exist(self, monkeypatch):
        monkeypatch.setattr(
            decomposer.llm_client,
            "chat",
            lambda *a, **k: json.dumps({
                "sub_questions": [{"question": "子问题？", "role": "core"}],
                "reasoning_only": True,
            }),
        )
        plan = decomposer.decompose_structured("一个足够长的测试问题用于触发分解")
        assert len(plan.sub_questions) == 1
        assert plan.reasoning_only is False

    def test_parse_failure_returns_empty_plan(self, monkeypatch):
        monkeypatch.setattr(decomposer.llm_client, "chat", lambda *a, **k: "not json")
        plan = decomposer.decompose_structured("一个足够长的测试问题用于触发分解")
        assert plan.sub_questions == []
        assert plan.reasoning_only is False


# ============================================================
#                  2. planner query 锚定校验
# ============================================================
class TestQueryGrounded:
    Q = "2026年诺贝尔物理学奖得主所在城市人口"

    def test_shared_strong_anchor_is_grounded(self):
        assert sv.is_query_grounded("2026年诺贝尔物理学奖得主是谁？", self.Q) is True

    def test_drifted_query_is_rejected(self):
        assert sv.is_query_grounded("2025年图灵奖得主是谁？", self.Q) is False

    def test_evidence_entity_anchors_query(self):
        q = "What industry does the company founded in 1993 focus on?"
        ev = "Acme Robotics was founded in 1993 and listed in 2010."
        assert sv.is_query_grounded("When was Acme Robotics listed?", q, ev) is True
        assert sv.is_query_grounded("What is the capital of France?", q, ev) is False


# ============================================================
#                  3. LoopController 编排行为
# ============================================================
class TestP2Loop:
    Q = "2026年诺贝尔物理学奖得主所在城市人口"
    CORE = "2026年诺贝尔物理学奖得主所在城市是哪个？"
    AUX = "2026年诺贝尔物理学奖得主所在城市人口是多少？"

    def _plan(self, pairs):
        return decomposer.DecomposePlan(
            sub_questions=[
                decomposer.SubQuestion(text=t, role=r) for t, r in pairs
            ],
            reasoning_only=False,
        )

    def test_optional_subquestion_not_searched_by_default(self, monkeypatch):
        plan = self._plan([(self.CORE, "core"), (self.AUX, "auxiliary")])
        monkeypatch.setattr(
            mh._decomposer, "decompose_structured", lambda q, **kw: plan
        )
        monkeypatch.setattr(
            mh._ans,
            "is_evidence_insufficient",
            lambda query, passages, **kw: (len(list(passages)) <= 1, 0.5, set()),
        )
        retr = FakeRetriever({
            self.Q: RetrievalResult(query=self.Q, passages=[_p("first")]),
            self.CORE: RetrievalResult(query=self.CORE, passages=[_p("core-hop")]),
            self.AUX: RetrievalResult(query=self.AUX, passages=[_p("aux-hop")]),
        })
        lc = mh.LoopController(retr, max_hops=3, filter_evidence=False)
        _res, trace = lc.run(self.Q)
        assert retr.calls == [self.Q, self.CORE]
        assert trace.stop_reason == "subs_covered"
        assert len(trace.hops) == 2
        assert trace.optional_sub_questions == [self.AUX]
        assert trace.sub_question_roles == {self.CORE: "core", self.AUX: "auxiliary"}
        d = trace.as_dict()
        assert d["optional_sub_questions"] == [self.AUX]
        assert d["sub_question_roles"][self.AUX] == "auxiliary"

    def test_optional_searched_when_enabled_after_core(self, monkeypatch):
        plan = self._plan([(self.CORE, "core"), (self.AUX, "auxiliary")])
        monkeypatch.setattr(
            mh._decomposer, "decompose_structured", lambda q, **kw: plan
        )
        retr = FakeRetriever({
            self.Q: RetrievalResult(query=self.Q, passages=[_p("first")]),
            self.CORE: RetrievalResult(query=self.CORE, passages=[_p("core-hop")]),
            self.AUX: RetrievalResult(query=self.AUX, passages=[_p("aux-hop")]),
        })

        def insuf(query, passages, **kw):
            if query == self.AUX:
                return (self.AUX not in retr.calls, 0.5, set())
            return (len(list(passages)) <= 1, 0.5, set())

        monkeypatch.setattr(mh._ans, "is_evidence_insufficient", insuf)
        lc = mh.LoopController(
            retr, max_hops=4, filter_evidence=False, search_optional=True
        )
        _res, trace = lc.run(self.Q)
        assert retr.calls == [self.Q, self.CORE, self.AUX]
        assert trace.stop_reason == "subs_covered"
        assert trace.hops[-1].query == self.AUX

    def test_all_auxiliary_fallback_to_core(self, monkeypatch):
        plan = self._plan([(self.CORE, "auxiliary")])
        monkeypatch.setattr(
            mh._decomposer, "decompose_structured", lambda q, **kw: plan
        )
        monkeypatch.setattr(
            mh._ans,
            "is_evidence_insufficient",
            lambda query, passages, **kw: (len(list(passages)) <= 1, 0.5, set()),
        )
        retr = FakeRetriever({
            self.Q: RetrievalResult(query=self.Q, passages=[_p("first")]),
            self.CORE: RetrievalResult(query=self.CORE, passages=[_p("hop")]),
        })
        lc = mh.LoopController(retr, max_hops=3, filter_evidence=False)
        _res, trace = lc.run(self.Q)
        assert self.CORE in retr.calls
        assert trace.optional_sub_questions == []
        assert trace.sub_question_roles[self.CORE] == "core"

    def test_reasoning_only_skips_planner_and_extra_hop(self, monkeypatch):
        plan = decomposer.DecomposePlan(sub_questions=[], reasoning_only=True)
        monkeypatch.setattr(
            mh._decomposer, "decompose_structured", lambda q, **kw: plan
        )
        monkeypatch.setattr(
            mh._ans,
            "is_evidence_insufficient",
            lambda query, passages, **kw: (True, 0.0, set()),
        )
        retr = FakeRetriever({
            self.Q: RetrievalResult(query=self.Q, passages=[_p("first")]),
        })
        lc = mh.LoopController(retr, max_hops=3, filter_evidence=False)

        def boom(*a, **k):
            raise AssertionError("planner should not be called")

        monkeypatch.setattr(lc, "_plan_next", boom)
        _res, trace = lc.run(self.Q)
        assert retr.calls == [self.Q]
        assert len(trace.hops) == 1
        assert trace.stop_reason == "reasoning_only"
        assert trace.llm_calls == 1          # decompose 调用计入，planner 未调用

    def test_reasoning_guard_disabled_falls_back_to_planner(self, monkeypatch):
        plan = decomposer.DecomposePlan(sub_questions=[], reasoning_only=True)
        monkeypatch.setattr(
            mh._decomposer, "decompose_structured", lambda q, **kw: plan
        )
        monkeypatch.setattr(
            mh._ans,
            "is_evidence_insufficient",
            lambda query, passages, **kw: (True, 0.0, set()),
        )
        retr = FakeRetriever({
            self.Q: RetrievalResult(query=self.Q, passages=[_p("first")]),
        })
        lc = mh.LoopController(
            retr, max_hops=2, filter_evidence=False, reasoning_guard=False
        )
        monkeypatch.setattr(lc, "_plan_next", lambda q, p: (True, "", ""))
        _res, trace = lc.run(self.Q)
        assert trace.stop_reason == "planner_enough"
        assert trace.llm_calls == 2          # decompose + planner

    def _planner_ctx(self, monkeypatch, next_query, fills_gap):
        plan = decomposer.DecomposePlan(sub_questions=[], reasoning_only=False)
        monkeypatch.setattr(
            mh._decomposer, "decompose_structured", lambda q, **kw: plan
        )
        monkeypatch.setattr(
            mh._ans,
            "is_evidence_insufficient",
            lambda query, passages, **kw: (len(list(passages)) <= 1, 0.5, set()),
        )
        retr = FakeRetriever({
            self.Q: RetrievalResult(query=self.Q, passages=[_p("first")]),
            next_query: RetrievalResult(query=next_query, passages=[_p("next-hop")]),
        })
        lc = mh.LoopController(retr, max_hops=3, filter_evidence=False)
        monkeypatch.setattr(
            lc, "_plan_next", lambda q, p: (False, next_query, fills_gap)
        )
        return lc, retr

    def test_planner_missing_fills_gap_stops(self, monkeypatch):
        lc, retr = self._planner_ctx(
            monkeypatch, "2026年诺贝尔物理学奖得主是谁？", ""
        )
        _res, trace = lc.run(self.Q)
        assert trace.stop_reason == "planner_no_gap"
        assert retr.calls == [self.Q]

    def test_planner_unanchored_query_stops(self, monkeypatch):
        lc, retr = self._planner_ctx(
            monkeypatch, "2025年图灵奖得主是谁？", "图灵奖得主"
        )
        _res, trace = lc.run(self.Q)
        assert trace.stop_reason == "planner_query_unanchored"
        assert retr.calls == [self.Q]

    def test_planning_question_used_for_decompose_validate_and_planner(self, monkeypatch):
        """planning_question（原始问题）用于分解/I-2/planner，检索仍用 question。"""
        plan = self._plan([(self.CORE, "core")])
        seen = {}

        def dec(q, **kw):
            seen["decompose_q"] = q
            return plan

        def valid(q, subs):
            seen["validate_q"] = q
            return list(subs), []

        monkeypatch.setattr(mh._decomposer, "decompose_structured", dec)
        monkeypatch.setattr(mh._subq, "validate_sub_questions", valid)
        monkeypatch.setattr(
            mh._ans,
            "is_evidence_insufficient",
            lambda query, passages, **kw: (len(list(passages)) <= 1, 0.5, set()),
        )
        retr = FakeRetriever({
            "rewritten q": RetrievalResult(query="rewritten q", passages=[_p("first")]),
            self.CORE: RetrievalResult(query=self.CORE, passages=[_p("hop")]),
        })
        lc = mh.LoopController(retr, max_hops=2, filter_evidence=False)
        lc.run("rewritten q", planning_question="original full question")
        assert seen["decompose_q"] == "original full question"
        assert seen["validate_q"] == "original full question"
        assert retr.calls[0] == "rewritten q"

        # planner 路径同样用原始问题
        plan2 = decomposer.DecomposePlan(sub_questions=[], reasoning_only=False)
        monkeypatch.setattr(
            mh._decomposer, "decompose_structured", lambda q, **kw: plan2
        )
        monkeypatch.setattr(
            mh._ans,
            "is_evidence_insufficient",
            lambda query, passages, **kw: (True, 0.0, set()),
        )
        retr2 = FakeRetriever({
            "rewritten q": RetrievalResult(query="rewritten q", passages=[_p("first")]),
        })
        lc2 = mh.LoopController(retr2, max_hops=2, filter_evidence=False)
        monkeypatch.setattr(
            lc2, "_plan_next",
            lambda q, p: (seen.setdefault("planner_q", q) is not None, "", ""),
        )
        lc2.run("rewritten q", planning_question="original full question")
        assert seen["planner_q"] == "original full question"

    def test_planner_valid_query_runs_with_fills_gap_trace(self, monkeypatch):
        lc, retr = self._planner_ctx(
            monkeypatch, "2026年诺贝尔物理学奖得主是谁？", "2026年诺贝尔物理学奖得主"
        )
        _res, trace = lc.run(self.Q)
        assert trace.stop_reason == "sufficient"
        assert len(trace.hops) == 2
        assert trace.hops[1].query == "2026年诺贝尔物理学奖得主是谁？"
        assert trace.hops[1].fills_gap == "2026年诺贝尔物理学奖得主"
        assert trace.as_dict()["hops"][1]["fills_gap"] == "2026年诺贝尔物理学奖得主"
