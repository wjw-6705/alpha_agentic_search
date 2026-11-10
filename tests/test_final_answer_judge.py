"""FINAL_ANSWER 短答案判分回归测试。"""
from __future__ import annotations

from evals.eval_datasets import (
    extract_final_answer,
    judge,
    judge_final_exact,
    judge_final_set,
)


def test_extract_first_marker() -> None:
    raw = "FINAL_ANSWER: 900000\n证据不足以给出更多细节。\nFINAL_ANSWER: 1"
    got = extract_final_answer(raw)
    assert got.text == "900000"
    assert got.found is True
    assert got.warning == "multiple_markers"


def test_extract_chinese_colon() -> None:
    assert extract_final_answer("FINAL_ANSWER：Yoshida").text == "Yoshida"


def test_missing_marker_has_no_fallback() -> None:
    got = extract_final_answer("答案可能是 11，但我不能确认。")
    assert got.text == ""
    assert got.found is False
    assert judge_final_set(got.text, "11") is False


def test_unknown_is_format_valid_but_wrong() -> None:
    raw = "FINAL_ANSWER: UNKNOWN\n正文提到了 11。"
    got = extract_final_answer(raw)
    assert got.found is True
    assert judge_final_set(got.text, "11") is False


def test_body_cannot_leak_gold_into_final_score() -> None:
    raw = "FINAL_ANSWER: UNKNOWN\n资料不足，其余 11 件与主题相关 [3]。"
    assert judge(raw, "11") is True
    final = extract_final_answer(raw)
    assert judge_final_exact(final.text, "11") is False
    assert judge_final_set(final.text, "11") is False


def test_numeric_normalization() -> None:
    assert judge_final_exact(".1777", "0.1777") is True
    assert judge_final_exact("0.17770", "0.1777") is True
    assert judge_final_exact("1.1777", "0.1777") is False


def test_multi_item_order() -> None:
    gold = "Yoshida, Uehara"
    assert judge_final_exact("Yoshida, Uehara", gold) is True
    assert judge_final_exact("Uehara, Yoshida", gold) is False
    assert judge_final_set("Uehara, Yoshida", gold) is True
    assert judge_final_set("Yoshida, Uehara, Another", gold) is False
