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
2. 判分只读这一行；缺失直接判格式失败（不再回退末 200 字做宽松匹配，
   否则截断推理里的数字 1/3、236.6 会被误判命中 gold）
3. 拒答检查只看 FINAL_ANSWER 段（正文/尾部免责声明里的"资料中未/无法给出"
   不再误伤正确短答案；FINAL_ANSWER 本身拒答则一律判错）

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
    """严格判分：只看 FINAL_ANSWER 行，缺失直接判错，拒答判错。

    与旧版的区别（2026-12-15 P0 修正）：
      * 无 FINAL_ANSWER → 直接 False，不再回退末 200 字做宽松包含，
        避免截断输出里的数字/FOLLOWUP 文本造成假阳性（GAIA-008/013）；
      * 拒答判断只作用于 FINAL_ANSWER 段，不扫描正文/尾部 200 字，
        避免解释里的"资料中未找到/无法给出可靠答案"误杀正确短答案
        （BCZ-148/GAIA-073）。
    """
    s = text or ""
    if not s.strip():
        return False
    fin = parse_final(s)
    if fin is None:
        return False
    if fin.strip().upper() in ("UNKNOWN", "N/A"):
        return False
    if has_refusal(fin):
        return False
    return judge_legacy(fin, gold)


def format_ok(text: str) -> bool:
    """是否输出了 FINAL_ANSWER 标记（格式有效率的分母用）。"""
    return parse_final(text) is not None
