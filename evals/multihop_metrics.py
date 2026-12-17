# -*- coding: utf-8 -*-
"""多跳 QA 数据集的短答案归一化与 EM/F1 指标（SQuAD 风格）。

用于 HotpotQA / 2WikiMultiHopQA / MuSiQue 的扩展评测：
现有 strict judge 只看 FINAL_ANSWER 是否包含 gold，对大小写/冠词/词形/别名
较敏感；这里补充官方常用 normalize + EM/F1，二者并列报告。
"""
from __future__ import annotations

import re
import string
import unicodedata

_PUNCT = set(string.punctuation) | set("，。；：！？、（）【】《》“”‘’—…·")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.I)


def normalize_answer(s: str) -> str:
    """SQuAD 风格归一化：NFKC、小写、去冠词/标点/多余空白。"""
    t = unicodedata.normalize("NFKC", str(s or "")).lower()
    t = _ARTICLES_RE.sub(" ", t)
    t = "".join(ch for ch in t if ch not in _PUNCT)
    return " ".join(t.split())


def exact_match(pred: str, gold: str) -> bool:
    p, g = normalize_answer(pred), normalize_answer(gold)
    return bool(g) and p == g


def f1_score(pred: str, gold: str) -> float:
    p_toks = normalize_answer(pred).split()
    g_toks = normalize_answer(gold).split()
    if not p_toks or not g_toks:
        return float(p_toks == g_toks)
    common = 0
    g_left = list(g_toks)
    for t in p_toks:
        if t in g_left:
            common += 1
            g_left.remove(t)
    if common == 0:
        return 0.0
    precision = common / len(p_toks)
    recall = common / len(g_toks)
    return round(2 * precision * recall / (precision + recall), 4)


def best_metrics(pred: str, golds) -> dict:
    """对多个 alias 取最优，返回 {em, f1}。"""
    gl = [str(g) for g in (golds or []) if str(g).strip()]
    if not gl:
        return {"em": False, "f1": 0.0}
    return {
        "em": any(exact_match(pred, g) for g in gl),
        "f1": max((f1_score(pred, g) for g in gl), default=0.0),
    }


def containment_match(pred: str, gold: str) -> bool:
    """归一化后的包含匹配（比 strict 略宽，贴近当前 judge_legacy 口径）。"""
    p, g = normalize_answer(pred), normalize_answer(gold)
    return bool(g) and (p == g or g in p)
