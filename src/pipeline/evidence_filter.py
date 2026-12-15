# src/pipeline/evidence_filter.py
"""跳间证据筛选（I-1）：每跳先剔除明显低相关段落，再合入累计证据。

════════════════════════════════════════════════════════════════════
为什么需要这个模块
════════════════════════════════════════════════════════════════════
232 题严格口径测评显示 multihop 修 12 坏 8、P90 耗时翻倍。逐题分析指向
证据稀释：第 2 跳把 6 段首跳证据扩成 12 段，关键信息被无关段落淹没。
12.07 周报把"每跳先过相关性阈值再合并"列为 I-1。

判据选 `rag/calibration.py` 的 P(relevant) 而不是 Passage.score：
  * 原始 score 各层量纲不同（L2 余弦 / L4 位次衰减），不能直接比阈值；
  * calibration 已经把各层映射到统一概率空间。

════════════════════════════════════════════════════════════════════
参数修正记录（2026-12-15 验证后）
════════════════════════════════════════════════════════════════════
第一版用 min_relevance=0.5 + max_keep=4，10 题受控回放（两臂复用同一份
检索与分解结果，只切换开关）发现两处误伤：

  1) 阈值 0.5 对"保留证据"过严：L2 维基段落被筛的中位校准分 0.43，
     其中 0.43~0.48（余弦约 0.53~0.54）包含"三大影展 / 贾樟柯"这类与
     子问题词面高度重合的有效证据；
  2) max_keep=4 按校准分跨层排序截断，把过了阈值（0.566 / 0.577）的
     L2 段落也截掉；L4 位次校准分天然 0.6~0.77，会系统性挤掉 L2。

修正为：min_relevance=0.30（只剔除明显低相关噪声，如校准分 ~0.001 的
L5 垃圾段落与 0.28~0.30 的无关 L2），max_keep=6（默认单跳融合已返回
6 段，等于默认不额外截断；需要更激进时用环境变量调小做消融）。

首跳（hop 0）不经过本模块，保证单跳题与基线行为完全一致。
"""
from __future__ import annotations

import os
from typing import Iterable, Optional

from src.rag import calibration as _cal

DEFAULT_MIN_RELEVANCE = 0.30
DEFAULT_MAX_KEEP = 6


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def passage_relevance(passage) -> float:
    """单段证据的跨层可比相关性 P(relevant) ∈ [0, 1]。

    优先读 retriever 融合前写入的 metadata["calibrated"]；
    没有时用 calibrate(layer, score) 现场补算；任何异常返回 0.0（保守筛除）。
    """
    try:
        meta = getattr(passage, "metadata", None) or {}
        val = meta.get("calibrated")
        if val is not None:
            return max(0.0, min(1.0, float(val)))
        layer = str(getattr(passage, "layer", "") or "")
        score = float(getattr(passage, "score", 0.0) or 0.0)
        return max(0.0, min(1.0, float(_cal.calibrate(layer, score))))
    except Exception:
        return 0.0


def filter_hop_passages(
    passages: Iterable,
    *,
    min_relevance: Optional[float] = None,
    max_keep: Optional[int] = None,
) -> tuple[list, int]:
    """筛掉低相关与超额段落，返回 (保留段落, 被筛除条数)。

    Args:
        passages: 某一跳检索返回的段落列表。
        min_relevance: 相关性阈值，默认读 MULTIHOP_HOP_MIN_RELEVANCE 或 0.30。
        max_keep: 每跳最多保留条数，默认读 MULTIHOP_HOP_MAX_PASSAGES 或 6；
                  传入 <= 0 表示不限制数量。

    保留段落保持原检索顺序（不按校准分重排）：一是尊重检索器的 RRF 融合
    排序，二是让"全部过筛"的跳与不过滤时证据块逐字节一致，避免无谓扰动
    summarizer 的上下文顺序。仅当超出 max_keep 时按相关性选出保留者，
    再还原它们原来的相对顺序。任何异常降级为保留全部、筛除 0。
    """
    items = list(passages or [])
    if not items:
        return [], 0
    try:
        thr = (
            _env_float("MULTIHOP_HOP_MIN_RELEVANCE", DEFAULT_MIN_RELEVANCE)
            if min_relevance is None
            else float(min_relevance)
        )
        cap = (
            _env_int("MULTIHOP_HOP_MAX_PASSAGES", DEFAULT_MAX_KEEP)
            if max_keep is None
            else int(max_keep)
        )
        thr = max(0.0, min(1.0, thr))

        scored = [(passage_relevance(p), i, p) for i, p in enumerate(items)]
        passed = [t for t in scored if t[0] >= thr]
        if cap > 0 and len(passed) > cap:
            chosen = sorted(passed, key=lambda t: (-t[0], t[1]))[:cap]
            passed = sorted(chosen, key=lambda t: t[1])
        kept = [p for _rel, _i, p in passed]
        return kept, len(items) - len(kept)
    except Exception:
        return items, 0
