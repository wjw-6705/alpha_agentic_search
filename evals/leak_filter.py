# -*- coding: utf-8 -*-
"""扩展评测集的答案泄漏信号检测（HotpotQA/2Wiki/MuSiQue 等公开数据集）。"""
from __future__ import annotations

import re

SUSPICIOUS_DOMAINS = {
    "huggingface.co", "hf-mirror.com", "github.com", "raw.githubusercontent.com",
    "modelscope.cn", "kaggle.com", "opendatalab.com", "paperswithcode.com",
    "aistudio.baidu.com", "selectdataset.com", "csdn.net", "zhihu.com",
    "arxiv.org",
}
DATASET_NAME_HINTS = ("hotpotqa", "hotpot", "2wikimultihop", "2wiki", "musique")


def _norm(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", (s or "").lower())


def detect_leak(question: str, gold, sources: list[dict]) -> dict:
    """根据检索来源判断是否疑似命中数据集/答案页。

    sources: [{title,url,domain,layer,snippet}, ...]
    """
    golds = list(gold) if isinstance(gold, (list, tuple)) else [str(gold or "")]
    joined = " ".join(
        f"{d.get('title','')} {d.get('snippet','')} {d.get('url','')}"
        for d in (sources or [])
    )
    low_joined = joined.lower()
    norm_joined = _norm(joined)
    norm_q = _norm(question)
    domains = {str(d.get("domain") or "").lower() for d in (sources or [])}
    suspicious = sorted(
        dom for dom in domains
        if dom and any(dom == s or dom.endswith("." + s) for s in SUSPICIOUS_DOMAINS)
    )
    gold_hit = any(len(_norm(g)) >= 3 and _norm(g) in norm_joined for g in golds if g)
    return {
        "suspicious_domains": suspicious,
        "dataset_name_in_source": any(h in low_joined for h in DATASET_NAME_HINTS),
        "question_in_source": len(norm_q) >= 15 and norm_q in norm_joined,
        "gold_in_source": gold_hit,
    }


def is_leak(flags: dict) -> bool:
    """是否按严格口径剔除：可疑域名 / 数据集名 / 题干原文命中。"""
    f = flags or {}
    return bool(f.get("suspicious_domains") or f.get("dataset_name_in_source")
                or f.get("question_in_source"))
