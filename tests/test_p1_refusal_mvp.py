# -*- coding: utf-8 -*-
"""P1 MVP：summary 拒答边界 prompt + 评测侧多采样多数投票。"""
from __future__ import annotations

from evals.scoring import (
    answer_vote_key,
    parse_final,
    select_majority_answer,
)


def test_summary_prompt_has_refusal_boundary() -> None:
    from src.configs.prompts import build_summary_system

    p = build_summary_system(context="[环境信息]\n当前日期时间：2026-12-15")
    assert "拒答边界" in p
    assert "辅助细节" in p
    # 原有规则/安全段落不能丢
    assert "诚实说明信息不足" in p
    assert "外部资料安全规则" in p


def test_answer_vote_key_normalization() -> None:
    assert answer_vote_key("China, 4") == answer_vote_key("4, china")
    assert answer_vote_key("10.0") == answer_vote_key("10")
    assert answer_vote_key("Unturned（未转变者）") == answer_vote_key("unturned（未转变者）")
    assert answer_vote_key("12 个车站") != answer_vote_key("10 个车站")


def test_select_majority_answer_takes_mode() -> None:
    samples = [
        "推理过程……\nFINAL_ANSWER: 10",
        "推理过程……\nFINAL_ANSWER: UNKNOWN",
        "推理过程……\nFINAL_ANSWER: 10",
    ]
    sel, meta = select_majority_answer(samples)
    assert parse_final(sel) == "10"
    assert meta["summary_samples"] == 3
    assert meta["summary_missing_markers"] == 0
    assert meta["summary_selected_final"] == "10"
    assert meta["summary_votes_for_selected"] == 2
    assert meta["summary_vote_dist"] == {"10": 2, "unknown": 1}


def test_tie_prefers_non_refusal() -> None:
    samples = [
        "FINAL_ANSWER: UNKNOWN\n说明",
        "FINAL_ANSWER: 12\n说明",
    ]
    sel, meta = select_majority_answer(samples)
    assert parse_final(sel) == "12"
    assert meta["summary_selected_final"] == "12"
    assert meta["summary_votes_for_selected"] == 1


def test_refusal_majority_still_wins() -> None:
    samples = [
        "FINAL_ANSWER: UNKNOWN\n说明",
        "FINAL_ANSWER: UNKNOWN\n说明",
        "FINAL_ANSWER: 12\n说明",
    ]
    sel, meta = select_majority_answer(samples)
    assert parse_final(sel) == "UNKNOWN"
    assert meta["summary_selected_final"] == "UNKNOWN"
    assert meta["summary_votes_for_selected"] == 2


def test_missing_marker_samples_excluded_from_vote() -> None:
    samples = [
        "这里没有标记，只有 1/3 数字",
        "FINAL_ANSWER: 5\n说明",
        "FINAL_ANSWER: 5\n说明",
    ]
    sel, meta = select_majority_answer(samples)
    assert parse_final(sel) == "5"
    assert meta["summary_samples"] == 3
    assert meta["summary_missing_markers"] == 1
    assert meta["summary_vote_dist"] == {"5": 2}


def test_all_missing_markers_returns_last_sample() -> None:
    samples = ["无标记甲", "无标记乙"]
    sel, meta = select_majority_answer(samples)
    assert sel == "无标记乙"
    assert meta["summary_selected_final"] is None
    assert meta["summary_missing_markers"] == 2
    assert meta["summary_vote_dist"] == {}
