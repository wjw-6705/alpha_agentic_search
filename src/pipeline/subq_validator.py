# src/pipeline/subq_validator.py
"""分解结果实体校验（I-2）：子问题必须锚定原问题实体或链式指代。

════════════════════════════════════════════════════════════════════
为什么需要这个模块
════════════════════════════════════════════════════════════════════
分解器一次 LLM 调用产出 2~4 个子问题，后续每一跳都按子问题检索。
如果某个子问题脱离原问题实体（例如原问题问 2026 诺贝尔物理学奖，
子问题却写成"2025 年图灵奖得主是谁"），该跳检索和后续推理全部跑偏。
12.07 周报把这列为 I-2，实现说明 §7.4 也写明"暂未做分解结果二次校验"。

这里的判据刻意做成**零 LLM 的确定性规则**：
  * 分解校验在主链路上，每跳省下的 1.9s 比多判对一个子问题更值钱；
  * 词面/专名锚定可解释、可单测、无幻觉风险；
  * 保守方向：宁可少丢，不可误杀链式追问——误杀会让多跳退化为单跳。

════════════════════════════════════════════════════════════════════
离线验证与修正（2026-12-15）
════════════════════════════════════════════════════════════════════
* 232 题历史分解（526 个子问题）：0 误杀；
* 修正后 232 题实测（431 个子问题）曾暴露 4 次误杀：题干预留模糊表述
  （如 "King of Pop" → "Michael Jackson"、"飞翔者" → "大疆/无人机"），
  分解器为可检索而引入推断实体是合理行为，不能因"新强锚点"直接丢弃。
  规则修正为：新强锚点且无指代词时，若与上下文共享 >=2 个实词则保留
  （上述 4 例共享实词 13/2/12/5 个，全部救回；合成漂移样本共享 0~1 个
  实词，仍被拦截）。
"""
from __future__ import annotations

import re
from typing import Iterable

# 新强锚点且无指代词时，需共享多少个一般实词才视为"合理具体化"而非漂移。
MIN_SHARED_CONTENT_FOR_NEW_ANCHOR = 2

# 英文停用词 + 疑问词。不扩充 answerability.py 的表，避免影响其覆盖率口径。
_EN_STOP: frozenset[str] = frozenset("""
a an the and or but if then than that this these those of in on at to for from by
with without into onto about as is are was were be been being am do does did done
have has had having will would shall should can could may might must not no nor so
such very more most less least other others some any each every all both either
neither it its they them their he she his her him we us our you your i me my
what which who whom whose when where why how whether there here also only just
like according use used using get got give given make made take taken find found
show shown tell told say said one two three first second third last next new old
answer answers question questions please list name names exact exactly appears
""".split())

# 中文虚词/疑问词：不携带检索实体，不计入一般实词（避免"多少/什么"凑重叠）。
_CN_STOP: frozenset[str] = frozenset("""
的 了 是 在 有 和 与 及 也 都 就 而 或 等 被 把 从 对 向 为 以 由 于
个 位 条 名 部 届 次 种 家 座 项 请 帮 我 你 他 她 它 我们 你们 他们
这 那 这些 那些 其 之 一共 总共 目前 现在 当前 已经 曾经 还有 以及
关于 根据 按照 多少 哪些 哪个 哪里 什么 怎么 怎样 如何 为什么 为何
是否 能否 一共 几个 哪种 哪一年 哪一个
""".split())

# 指代表达：链式追问的标志（后续子问题可指代前文结论）
_REF_CN = (
    "它", "它们", "他", "他们", "她", "她们", "其", "该", "此", "这", "那",
    "上述", "前者", "后者", "这些", "那些", "这个", "那个", "同一个", "另外",
)
_REF_EN = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|he|she|his|her|him|"
    r"such|same|former|latter|above)\b",
    re.I,
)

_NUM_RE = re.compile(r"\d[\d.,\-]*\d|\d+")
_CN_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_EN_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z'\-]*$")
_ASCII_ANCHOR_RE = re.compile(r"^[a-z0-9][a-z0-9.,'\-]*$")

# jieba 词性中代表专有名词的一组标签（与 rag/entities.py 同口径）
_CN_PROPER_POS = {"nr", "ns", "nt", "nz", "nrt"}


def _tokens(text: str) -> list[tuple[str, str]]:
    try:
        import jieba.posseg as pseg
        return [(w.strip(), pos) for w, pos in pseg.cut(text) if w and w.strip()]
    except Exception:
        out: list[tuple[str, str]] = []
        for m in re.finditer(r"[A-Za-z][A-Za-z'\-]*|\d[\d.,\-]*\d|\d+|[\u4e00-\u9fff]+", text):
            out.append((m.group(0), ""))
        return out


def extract_anchors(text: str) -> tuple[set[str], set[str]]:
    """抽取 (强锚点, 一般实词)，全部做小写归一化。

    强锚点 = 数字/年份 + 中文专名（jieba 词性）+ 英文句中大写词（非停用词）。
    一般实词 = 长度 >= 2 的非停用词，用于链式匹配的兜底。
    """
    raw = text or ""
    strong: set[str] = {n.lower() for n in _NUM_RE.findall(raw)}
    content: set[str] = set()
    for w, pos in _tokens(raw):
        lw = w.lower()
        if _EN_WORD_RE.match(w):
            if lw in _EN_STOP or len(lw) < 3:
                continue
            content.add(lw)
            if w[0].isupper():
                strong.add(lw)
        elif _CN_RE.match(w):
            if len(w) < 2 or w in _CN_STOP:
                continue
            content.add(w)
            if pos in _CN_PROPER_POS:
                strong.add(w)
        elif len(w) >= 2 and any(ch.isalnum() for ch in w):
            content.add(lw)
    return strong, content


def _contains(haystack: str, anchor: str) -> bool:
    h = haystack.lower()
    a = anchor.lower()
    if not a:
        return False
    if _ASCII_ANCHOR_RE.match(a):
        if re.fullmatch(r"\d[\d.,\-]*", a):
            # 数字锚点只按数字边界匹配："2" 要能命中 "2D"，"105" 要能命中 "105W"
            return re.search(rf"(?<![\d.]){re.escape(a)}(?![\d.])", h) is not None
        return re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", h) is not None
    if a in h:
        return True
    return a.replace(" ", "") in h.replace(" ", "")


def _has_reference(text: str) -> bool:
    if any(cue in text for cue in _REF_CN):
        return True
    return bool(_REF_EN.search(text))


def validate_sub_questions(
    question: str,
    subs: Iterable[str],
) -> tuple[list[str], list[str]]:
    """校验分解结果，返回 (保留的子问题, 被丢弃的子问题)。

    判定顺序（维护"原问题 + 已接受子问题"的链式上下文）：
      1. 与原问题/上下文共享强锚点 → 保留；
      2. 引入上下文中没有的新强锚点且无指代词：
         与上下文共享 >= MIN_SHARED_CONTENT_FOR_NEW_ANCHOR(2) 个实词
         → 视为对模糊表述的合理具体化/别名推断，保留；
         否则 → 丢弃（漂移）；
      3. 含指代且与上下文共享实词，或指代型无新强锚点 → 保留（链式追问）；
      4. 其余无重叠 → 丢弃。

    原问题抽不出任何锚点（极短/纯泛化表达）时全部保留，避免误杀。
    """
    q = (question or "").strip()
    items = [str(s).strip() for s in (subs or []) if str(s).strip()]
    if not q or not items:
        return [], []

    q_strong, q_content = extract_anchors(q)
    if not q_strong and not q_content:
        return items, []

    kept: list[str] = []
    dropped: list[str] = []
    ctx_strong = set(q_strong)
    ctx_content = set(q_content)

    for s in items:
        s_strong, s_content = extract_anchors(s)
        shared_strong = any(_contains(s, a) for a in ctx_strong)
        shared_content_count = sum(1 for a in ctx_content if _contains(s, a))
        shared_content = shared_content_count > 0
        has_ref = _has_reference(s)

        if shared_strong:
            keep = True
        elif s_strong and not has_ref:
            keep = shared_content_count >= MIN_SHARED_CONTENT_FOR_NEW_ANCHOR
        else:
            keep = shared_content or (has_ref and not s_strong)

        if keep:
            kept.append(s)
            ctx_strong |= s_strong
            ctx_content |= s_content
        else:
            dropped.append(s)

    return kept, dropped


def is_query_grounded(
    query: str,
    question: str,
    evidence_text: str = "",
) -> bool:
    """planner 下一跳查询锚定校验（P2）。

    上下文 = 原问题 ∪ 已检索证据文本（调用方应只传前几段摘要，避免 jieba
    处理超长文本）。规则与 validate_sub_questions 同源：
      1. 共享强锚点 → 通过；
      2. 引入上下文没有的新强锚点且无指代词：
         共享 >= 2 个实词视为合理具体化，通过；否则拒绝（漂移）；
      3. 指代链或存在一般实词重叠 → 通过；
      4. 上下文没有任何锚点（无法判定）→ 保守通过。
    """
    q = (query or "").strip()
    if not q:
        return False
    q_strong, q_content = extract_anchors(question or "")
    e_strong, e_content = extract_anchors(evidence_text or "") if evidence_text else (set(), set())
    ctx_strong = q_strong | e_strong
    ctx_content = q_content | e_content
    if not ctx_strong and not ctx_content:
        return True

    s_strong, _s_content = extract_anchors(q)
    if any(_contains(q, a) for a in ctx_strong):
        return True
    shared_content_count = sum(1 for a in ctx_content if _contains(q, a))
    if s_strong and not _has_reference(q):
        return shared_content_count >= MIN_SHARED_CONTENT_FOR_NEW_ANCHOR
    return shared_content_count > 0 or (_has_reference(q) and not s_strong)
