# -*- coding: utf-8 -*-
"""FINAL_ANSWER 严格判分（**仅评测用**，不进生产链路）。

背景
────────────────────────────────────────────────────────────────────
仓库原来的 judge() 是"全文包含匹配"：答案任意位置出现标准答案就算对。
实测它系统性高估"话多"的回答——拒答里顺手复述了题干候选、推理正文猜过
答案但结论说"无法确定"，都会被判成对。组内周报里 baseline 在 30 题上
legacy 6/30 而严格 4/30，就是这个问题。

做法
────────────────────────────────────────────────────────────────────
1. 评测专用 prompt 要求模型在正文后另起一行输出
   FINAL_ANSWER: <不超过 30 字的短答案>
2. 判分只读这一行；缺失则回退末 200 字，并记为"格式失败"
3. 拒答（抱歉/无法确定/信息不足…）一律判错

与生产的关系：生产 prompt 不变，前端与引用解析完全不受影响。
"""
from __future__ import annotations

import re

from evals.eval_datasets import judge as judge_legacy

# 兼容半角/全角冒号、大小写、前后空格
_MARK = re.compile(r"FINAL_ANSWER\s*[:：]\s*(.+)", re.I)

_REFUSAL = (
    "无法确定", "无法给出", "无法根据", "无法可靠", "抱歉", "信息不足",
    "不能确定", "没有足够", "资料中未", "资料没有", "无法回答", "不知道",
    "无法确认", "尚不清楚",
)


def parse_final(text: str) -> str | None:
    """取最后一个 FINAL_ANSWER 行；没有返回 None。"""
    if not text:
        return None
    matches = _MARK.findall(text)
    if not matches:
        return None
    # 取最后一条，防止模型在推理里先写一次
    return str(matches[-1]).strip().strip("*_ ").strip()


def has_refusal(text: str) -> bool:
    s = text or ""
    return any(k in s for k in _REFUSAL)


def judge_strict(text: str, gold: str) -> bool:
    """严格判分：只看 FINAL_ANSWER，拒答判错。"""
    s = text or ""
    if not s.strip():
        return False
    fin = parse_final(s)
    seg = fin if fin is not None else s[-200:]
    # 拒答检查：既看最终答案段，也看回答尾部（模型常在结论处承认失败）
    if has_refusal(seg) or has_refusal(s[-200:]):
        return False
    return judge_legacy(seg, gold)


def format_ok(text: str) -> bool:
    """是否输出了 FINAL_ANSWER 标记（格式有效率的分母用）。"""
    return parse_final(text) is not None
