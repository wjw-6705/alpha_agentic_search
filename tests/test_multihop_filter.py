# -*- coding: utf-8 -*-
"""I-1 跳间证据筛选 + I-2 分解实体校验（MVP）单元测试。

覆盖：
  * subq_validator：漂移子问题被拦、链式指代保留、英文漂移拦截、无锚点全保留；
  * evidence_filter：阈值过滤、每跳上限、未校准段落回退校准、空输入；
  * LoopController 集成：首跳不过滤、第 2 跳过滤并计数、trace 字段、
    分解校验丢弃漂移子问题、开关关闭透传。
"""
from __future__ import annotations

import pytest

from src.pipeline import evidence_filter as evf
from src.pipeline import multihop as mh
from src.pipeline import subq_validator as sv
from src.rag.types import Passage, RetrievalResult


def _p(text: str, *, calibrated=None, layer: str = "L4_web", score: float = 0.0) -> Passage:
    meta = {} if calibrated is None else {"calibrated": calibrated}
    return Passage(text=text, layer=layer, score=score, metadata=meta)


class FakeRetriever:
    def __init__(self, plan: dict):
        self.plan = plan
        self.calls: list[str] = []

    def retrieve(self, query: str, **kwargs) -> RetrievalResult:
        self.calls.append(query)
        return self.plan.get(query) or RetrievalResult(query=query, passages=[], confidence=0.4)


# ============================================================
#                         I-2 分解实体校验
# ============================================================
class TestSubqValidator:
    def test_drops_drifted_subquestion_and_keeps_chain(self):
        q = "2026年诺贝尔物理学奖得主所在大学的所在城市人口是多少"
        subs = [
            "2026年诺贝尔物理学奖得主是谁？",
            "该得主所在大学是？",
            "该大学所在城市？",
            "该城市人口？",
            "2025年图灵奖得主是谁？",
        ]
        kept, dropped = sv.validate_sub_questions(q, subs)
        assert kept == subs[:4]
        assert dropped == ["2025年图灵奖得主是谁？"]

    def test_english_chain_kept_and_drift_dropped(self):
        q = "Who won the 2024 Turing Award and what university do they work at?"
        subs = [
            "Who won the 2024 Turing Award?",
            "Which university does that person work at?",
            "What is the capital of France?",
            "What is the population of Paris?",
        ]
        kept, dropped = sv.validate_sub_questions(q, subs)
        assert kept == subs[:2]
        assert dropped == subs[2:]

    def test_all_drifted_returns_empty(self):
        q = "2026年诺贝尔物理学奖得主是谁？"
        kept, dropped = sv.validate_sub_questions(q, ["2025年图灵奖得主是谁？"])
        assert kept == []
        assert dropped == ["2025年图灵奖得主是谁？"]

    def test_question_without_anchors_keeps_all(self):
        subs = ["What is the capital of France?", "Who painted the Mona Lisa?"]
        kept, dropped = sv.validate_sub_questions("ok", subs)
        assert kept == subs
        assert dropped == []

    def test_reference_only_chain_is_kept(self):
        q = "2026年图灵奖得主是谁？"
        kept, dropped = sv.validate_sub_questions(
            q, ["2026年图灵奖得主是谁？", "他的出生地是哪里？"]
        )
        assert kept == ["2026年图灵奖得主是谁？", "他的出生地是哪里？"]
        assert dropped == []

    def test_empty_inputs(self):
        assert sv.validate_sub_questions("", ["a"]) == ([], [])
        assert sv.validate_sub_questions("问题", []) == ([], [])

    def test_new_strong_anchor_with_shared_content_is_kept(self):
        """对模糊表述做具体化/别名推断（新强锚点 + 共享 >=2 实词）不算漂移。"""
        q = ("What is the last word before the second chorus of the King of Pop's "
             "fifth single from his sixth studio album?")
        kept, dropped = sv.validate_sub_questions(q, [
            "What is the fifth single from Michael Jackson's sixth studio album?",
            "What is the last word before the second chorus of that song?",
        ])
        assert len(kept) == 2
        assert dropped == []

        q2 = ("在世界体育史上，有一位运动员被称为“飞人”，他在极具古老历史的“古神话之地”"
              "举办的赛事上取得辉煌胜利；这一年模仿动物姿态在水上项目获得第一名的女生，"
              "请问她在电商之都的第一个教练是谁？")
        kept2, dropped2 = sv.validate_sub_questions(
            q2, ["在世界体育史上，被称为'飞人'并在'古神话之地'（如雅典或奥林匹亚）"
                 "举办的赛事上取得辉煌胜利的跨栏运动员是谁？"]
        )
        assert len(kept2) == 1
        assert dropped2 == []


# ============================================================
#                         I-1 跳间证据筛选
# ============================================================
class TestEvidenceFilter:
    def test_threshold_filtering(self):
        items = [
            _p("a", calibrated=0.9),
            _p("b", calibrated=0.6),
            _p("c", calibrated=0.49),
            _p("d", calibrated=0.2),
        ]
        kept, dropped = evf.filter_hop_passages(items, min_relevance=0.5, max_keep=4)
        assert [p.text for p in kept] == ["a", "b"]
        assert dropped == 2

    def test_max_keep_cap_keeps_original_order(self):
        """超限时按相关性选出 top-k，但输出保持原检索顺序（不重排 prompt）。"""
        items = [_p(str(i), calibrated=0.5 + 0.05 * i) for i in range(6)]
        kept, dropped = evf.filter_hop_passages(items, min_relevance=0.5, max_keep=3)
        assert [p.text for p in kept] == ["3", "4", "5"]
        assert dropped == 3

    def test_all_passing_hop_is_byte_identical(self):
        """全部过筛时输出必须与原列表完全同序（含相同对象）。"""
        items = [
            _p("a", calibrated=0.4),
            _p("b", calibrated=0.9),
            _p("c", calibrated=0.6),
        ]
        kept, dropped = evf.filter_hop_passages(items)
        assert kept == items
        assert dropped == 0

    def test_uncalibrated_uses_layer_calibration_fallback(self):
        # L4_web raw 1.0(rank1) → P≈0.769 保留；raw 0.5(rank10) → P≈0.055 筛除
        items = [
            _p("web1", layer="L4_web", score=1.0),
            _p("web10", layer="L4_web", score=0.5),
        ]
        kept, dropped = evf.filter_hop_passages(items, min_relevance=0.5, max_keep=4)
        assert [p.text for p in kept] == ["web1"]
        assert dropped == 1

    def test_empty_input(self):
        assert evf.filter_hop_passages([], min_relevance=0.5, max_keep=4) == ([], 0)

    def test_max_keep_zero_means_unlimited(self):
        items = [_p(str(i), calibrated=0.9) for i in range(6)]
        kept, dropped = evf.filter_hop_passages(items, min_relevance=0.5, max_keep=0)
        assert len(kept) == 6
        assert dropped == 0

    def test_default_params_are_recall_oriented(self, monkeypatch):
        """默认 0.30/6：保留 0.43 的有效 L2，剔除 L5 噪声，不因 4 段上限误伤。"""
        monkeypatch.delenv("MULTIHOP_HOP_MIN_RELEVANCE", raising=False)
        monkeypatch.delenv("MULTIHOP_HOP_MAX_PASSAGES", raising=False)
        items = [
            _p("l2-043", calibrated=0.43),
            _p("l2-030", calibrated=0.30),
            _p("l5-noise", calibrated=0.003),
        ]
        kept, dropped = evf.filter_hop_passages(items)
        assert [p.text for p in kept] == ["l2-043", "l2-030"]
        assert dropped == 1

        six = [_p(str(i), calibrated=0.4 + 0.05 * i) for i in range(6)]
        kept6, dropped6 = evf.filter_hop_passages(six)
        assert len(kept6) == 6
        assert dropped6 == 0


# ============================================================
#                     LoopController 集成
# ============================================================
class TestLoopControllerFilters:
    Q = "2026年诺贝尔物理学奖得主所在城市人口"
    SUB = "2026年诺贝尔物理学奖得主所在城市是哪个？"

    def _patch(self, monkeypatch, subs):
        monkeypatch.setattr(
            mh._decomposer,
            "decompose_structured",
            lambda question, **kw: mh._decomposer.DecomposePlan(
                sub_questions=[
                    mh._decomposer.SubQuestion(text=str(s), role="core") for s in subs
                ],
                reasoning_only=False,
            ),
        )
        # 首跳后仍不足（passages <= 1），合并新证据后视为充分
        monkeypatch.setattr(
            mh._ans,
            "is_evidence_insufficient",
            lambda query, passages, **kw: (len(list(passages)) <= 1, 0.5, set()),
        )

    def test_first_hop_unfiltered_second_hop_filtered_with_trace(self, monkeypatch):
        self._patch(monkeypatch, [self.SUB])
        first_p = _p("first-hop-evidence", calibrated=0.05)
        hop_passages = [
            _p("keep-high", calibrated=0.9),
            _p("keep-mid", calibrated=0.6),
            _p("drop-low", calibrated=0.2),
        ]
        retr = FakeRetriever({
            self.Q: RetrievalResult(query=self.Q, passages=[first_p], confidence=0.4),
            self.SUB: RetrievalResult(query=self.SUB, passages=hop_passages, confidence=0.4),
        })
        lc = mh.LoopController(
            retr, max_hops=3,
            validate_subq=True, filter_evidence=True,
            min_relevance=0.5, max_passages_per_hop=4,
        )
        res, trace = lc.run(self.Q)

        texts = [p.text for p in res.passages]
        assert "first-hop-evidence" in texts          # 首跳低分也不过滤
        assert "keep-high" in texts and "keep-mid" in texts
        assert "drop-low" not in texts

        assert len(trace.hops) == 2
        hop1 = trace.hops[1]
        assert hop1.passages == 3                     # 原始返回条数
        assert hop1.new_passages == 2                 # 合并后的新增条数
        assert hop1.dropped_passages == 1
        assert trace.as_dict()["hops"][1]["dropped_passages"] == 1

    def test_filter_disabled_passes_all(self, monkeypatch):
        self._patch(monkeypatch, [self.SUB])
        retr = FakeRetriever({
            self.Q: RetrievalResult(query=self.Q, passages=[_p("first", calibrated=0.9)]),
            self.SUB: RetrievalResult(query=self.SUB, passages=[
                _p("keep-high", calibrated=0.9),
                _p("drop-low", calibrated=0.2),
            ]),
        })
        lc = mh.LoopController(
            retr, max_hops=3,
            validate_subq=True, filter_evidence=False,
            min_relevance=0.5, max_passages_per_hop=4,
        )
        res, trace = lc.run(self.Q)
        texts = [p.text for p in res.passages]
        assert "drop-low" in texts
        assert trace.hops[1].dropped_passages == 0

    def test_all_hop_passages_filtered_stops_with_no_new_evidence(self, monkeypatch):
        self._patch(monkeypatch, [self.SUB])
        retr = FakeRetriever({
            self.Q: RetrievalResult(query=self.Q, passages=[_p("first", calibrated=0.9)]),
            self.SUB: RetrievalResult(query=self.SUB, passages=[_p("low", calibrated=0.1)]),
        })
        lc = mh.LoopController(
            retr, max_hops=3,
            validate_subq=True, filter_evidence=True,
            min_relevance=0.5, max_passages_per_hop=4,
        )
        res, trace = lc.run(self.Q)
        assert [p.text for p in res.passages] == ["first"]
        assert trace.hops[1].dropped_passages == 1
        assert trace.hops[1].new_passages == 0
        assert trace.stop_reason == "no_new_evidence"

    def test_drifted_subquestion_dropped_before_retrieval(self, monkeypatch):
        drift = "2025年图灵奖得主是谁？"
        self._patch(monkeypatch, [self.SUB, drift])
        retr = FakeRetriever({
            self.Q: RetrievalResult(query=self.Q, passages=[_p("first", calibrated=0.9)]),
            self.SUB: RetrievalResult(query=self.SUB, passages=[_p("hop", calibrated=0.9)]),
        })
        lc = mh.LoopController(
            retr, max_hops=2,
            validate_subq=True, filter_evidence=True,
            min_relevance=0.5, max_passages_per_hop=4,
        )
        _res, trace = lc.run(self.Q)
        assert drift not in retr.calls
        assert trace.dropped_sub_questions == [drift]
        assert trace.sub_questions == [self.SUB]
        assert trace.as_dict()["dropped_sub_questions"] == [drift]

    def test_validation_disabled_keeps_drifted_subquestion(self, monkeypatch):
        drift = "2025年图灵奖得主是谁？"
        self._patch(monkeypatch, [self.SUB, drift])
        retr = FakeRetriever({
            self.Q: RetrievalResult(query=self.Q, passages=[_p("first", calibrated=0.9)]),
            self.SUB: RetrievalResult(query=self.SUB, passages=[_p("hop", calibrated=0.9)]),
        })
        lc = mh.LoopController(
            retr, max_hops=2,
            validate_subq=False, filter_evidence=True,
            min_relevance=0.5, max_passages_per_hop=4,
        )
        _res, trace = lc.run(self.Q)
        assert trace.sub_questions == [self.SUB, drift]
        assert trace.dropped_sub_questions == []
