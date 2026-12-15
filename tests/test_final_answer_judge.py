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


# ── P0：严格判分只读 FINAL_ANSWER 段（2026-12-15） ──────────────────────

def test_strict_missing_marker_is_wrong_even_if_body_matches() -> None:
    """无 FINAL_ANSWER 不再回退末 200 字：截断正文里的数字/片段不能判对。"""
    from evals.scoring import judge_strict

    # 模拟 GAIA-008/013：输出被截断、无 marker，正文里有 1/3、236.6 等数字
    raw = "球在位置 1 时概率是 1/3，位置 3 也是 1/3；每杯 236.6 mL，解方程…"
    assert judge_strict(raw, "3") is False
    assert judge_strict(raw, "6") is False


def test_strict_ignores_refusal_words_in_explanation_tail() -> None:
    """正文/尾部免责声明里的“资料中未/无法给出”不误伤正确 FINAL_ANSWER。"""
    from evals.scoring import judge_strict

    raw = (
        "资料中未找到确切对应景区，因此这里只能给出假设前提下的答案，"
        "我无法给出更可靠的核验。\n"
        "FINAL_ANSWER: 8849 米（假设该景区在中国）\n"
        "###FOLLOWUP### 三座雪山分别叫什么？"
    )
    assert judge_strict(raw, "8849米") is True

    raw2 = (
        "因此我无法给出可靠答案，但资料标注了参考答案。\n"
        "FINAL_ANSWER: Brunei, China, Morocco, Singapore\n"
    )
    assert judge_strict(raw2, "Brunei, China, Morocco, Singapore") is True


def test_strict_refusal_in_final_answer_is_wrong() -> None:
    from evals.scoring import judge_strict

    assert judge_strict("推理……\nFINAL_ANSWER: UNKNOWN\n正文提到 11。", "11") is False
    assert judge_strict("FINAL_ANSWER: 资料不足，无法确定杯数", "6") is False
    assert judge_strict("FINAL_ANSWER: 资料缺蛋黄酱密度，无法按该教材数据确定杯数", "6") is False

