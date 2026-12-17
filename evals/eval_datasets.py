# -*- coding: utf-8 -*-
"""真实评测集加载器：GAIA + BrowseComp-ZH。

数据来源
────────────────────────────────────────────────────────────────────
GAIA          gaia-benchmark/GAIA 是 gated（401），改用公开的纯文本子集
              sayan1101/gaia_filtered_text_only（validation split，127 题，
              带 Final answer 与 Level 1/2/3）。
              选 validation 而非 test：test 的答案不公开，必须提交
              leaderboard 才有分，没法本地判分。
              选"纯文本子集"也符合我们的实际能力 —— 本系统没有
              读 xlsx/mp3/png 的工具，含附件的题无论如何都会挂，
              把它们算进分母只会得到一个无法用于决策的低分。

BrowseComp-ZH PALIN2018/BrowseComp-ZH（test.parquet，289 题）。
              原始 Topic/Question/Answer 三列是 XOR 加密的，密码是
              每行自带的 canary 字段，用官方 decrypt 脚本还原。

拉取方式见 evals/README.md。数据文件不入库（.gitignore）。

⚠️ 关于难度的重要提示
────────────────────────────────────────────────────────────────────
这两个集都是**故意设计成搜索引擎难解**的：
  · GAIA Level 2/3 平均需要 5~10+ 次工具调用，官方 baseline
    GPT-4 + 插件在 Level 1 仅 ~30%、Level 3 接近 0%。
  · BrowseComp-ZH 刻意把实体名**混淆掉**（"某个知名的葡萄酒产区中的
    某个地区…20-40公里范围内存在一家足球俱乐部"），OpenAI 自己的
    BrowseComp 上 GPT-4o 只有 0.6%、带浏览的 o1 约 9.9%。
所以低分是预期内的，绝对分数没有意义；**有意义的是三个 arm 之间的
相对差异** —— 这才是"要不要上 loop agent"的判据。
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import NamedTuple

DATA_DIR = Path(__file__).resolve().parent / "data"

# ── GAIA 里需要读附件才能做的题：本系统无此能力，直接排除 ──
_FILE_HINT = re.compile(
    r"attached|the file|this file|spreadsheet|xlsx|\.csv|\.pdf|\.mp3|\.png|"
    r"\.jpg|\.docx|\.pptx|\.zip|audio|image|video|recording",
    re.I,
)


class Case:
    """一道评测题。

    Attributes:
        cid:      题号（含数据集前缀）
        source:   gaia / bcz
        level:    GAIA 的 Level（1/2/3）；BrowseComp-ZH 用 Topic
        question: 题干
        answer:   标准答案（短答案，用于判分）
    """

    __slots__ = ("cid", "source", "level", "question", "answer", "aliases")

    def __init__(self, cid, source, level, question, answer, aliases=None):
        self.cid = cid
        self.source = source
        self.level = str(level)
        self.question = question
        self.answer = str(answer)
        al = [str(x).strip() for x in (aliases or []) if str(x).strip()]
        self.aliases = tuple(al) if al else ((self.answer,) if self.answer else ())

    def __repr__(self) -> str:
        return f"<{self.cid} L{self.level} {self.question[:40]}…>"


def load_gaia(limit: int = 0, levels: tuple[str, ...] = ("1", "2", "3"),
              exclude_file_tasks: bool = True) -> list[Case]:
    import pandas as pd
    p = DATA_DIR / "gaia_val.parquet"
    if not p.exists():
        raise FileNotFoundError(f"缺 {p}，先看 evals/README.md 拉数据")
    df = pd.read_parquet(p)
    out: list[Case] = []
    for i, row in df.iterrows():
        lvl = str(row["Level"])
        if lvl not in levels:
            continue
        q = str(row["Question"]).strip()
        fn = row.get("file_name")
        # 双重过滤：有 file_name 字段的，以及题干里明确提到附件的
        if exclude_file_tasks:
            if fn is not None and str(fn).strip() not in ("", "None", "nan"):
                continue
            if _FILE_HINT.search(q):
                continue
        out.append(Case(f"GAIA-{i:03d}", "gaia", lvl, q, row["Final answer"]))
    return out[:limit] if limit else out


def load_bcz(limit: int = 0, topics: tuple[str, ...] = ()) -> list[Case]:
    import pandas as pd
    p = DATA_DIR / "bcz_plain.parquet"
    if not p.exists():
        raise FileNotFoundError(f"缺 {p}（需先解密），见 evals/README.md")
    df = pd.read_parquet(p)
    out: list[Case] = []
    for i, row in df.iterrows():
        topic = str(row["Topic"])
        if topics and topic not in topics:
            continue
        out.append(Case(f"BCZ-{i:03d}", "bcz", topic,
                        str(row["Question"]).strip(), row["Answer"]))
    return out[:limit] if limit else out


def _golden_all(v) -> tuple[str, ...]:
    if v is None:
        return ()
    if isinstance(v, str):
        return (v.strip(),) if v.strip() else ()
    try:
        return tuple(str(x).strip() for x in v if str(x).strip())
    except Exception:
        return (str(v).strip(),)


def _golden_first(v) -> str:
    """把 golden_answers（list/ndarray/str）统一成单个答案字符串。"""
    items = _golden_all(v)
    return items[0] if items else ""


def _load_ms_multi_hop(
    filename: str, prefix: str, source: str, level_fn
) -> list[Case]:
    """三个多跳 QA 集在 ModelScope 上的 validation parquet 结构一致：
    id / question / golden_answers / metadata。"""
    import pandas as pd
    p = DATA_DIR / filename
    if not p.exists():
        raise FileNotFoundError(
            f"缺 {p}；从 ModelScope cmriat 对应数据集下载 "
            f"data/validation-00000-of-00001.parquet 到 evals/data/"
        )
    df = pd.read_parquet(p)
    out: list[Case] = []
    for i, row in df.iterrows():
        q = str(row.get("question") or "").strip()
        if not q:
            continue
        meta = row.get("metadata")
        try:
            meta = dict(meta) if meta is not None else {}
        except Exception:
            meta = {}
        out.append(Case(
            f"{prefix}-{i:04d}", source, str(level_fn(meta) or ""),
            q, _golden_first(row.get("golden_answers")),
            aliases=_golden_all(row.get("golden_answers")),
        ))
    return out


def load_hotpotqa(limit: int = 0) -> list[Case]:
    rows = _load_ms_multi_hop(
        "hotpotqa_val.parquet", "HOTPOT", "hotpotqa",
        lambda m: m.get("type") or m.get("level") or "",
    )
    return rows[:limit] if limit else rows


def load_2wiki(limit: int = 0) -> list[Case]:
    rows = _load_ms_multi_hop(
        "2wiki_val.parquet", "2WIKI", "2wiki",
        lambda m: m.get("type") or "",
    )
    return rows[:limit] if limit else rows


def load_musique(limit: int = 0) -> list[Case]:
    def _lvl(m: dict) -> str:
        qd = m.get("question_decomposition")
        try:
            n = len(list(qd)) if qd is not None else 0
        except Exception:
            n = 0
        return f"{n}hop" if n else ""

    rows = _load_ms_multi_hop("musique_val.parquet", "MUSIQUE", "musique", _lvl)
    return rows[:limit] if limit else rows


# ════════════════════════════════════════════════════════════════════
#                              判分
# ════════════════════════════════════════════════════════════════════
_PUNCT = re.compile(r"[\s,，。、；;：:！!？?（）()\[\]【】\"'`*_#\-—~]+")


def _norm(s: str) -> str:
    return _PUNCT.sub("", str(s)).lower()


def judge(answer_text: str, gold: str) -> bool:
    """宽松 exact-match：标准答案（归一化后）出现在模型答案里即算对。

    为什么用"包含"而不是严格相等：我们的 summary 模型输出的是带引用
    标注的自然语言段落（"…因此他获奖那年是 55 岁[2,5]"），不是短答案。
    强制严格相等会把全部题判错，测不出 arm 差异。

    对纯数字答案额外做边界检查 —— 否则 gold="41" 会被 "2041年" 误判为对。
    """
    if not answer_text:
        return False
    g = _norm(gold)
    if not g:
        return False
    t = _norm(answer_text)

    if re.fullmatch(r"[\d.]+", g):
        # 数字答案：要求前后不是数字，避免 41 命中 2041
        return re.search(rf"(?<![\d.]){re.escape(g)}(?![\d.])", t) is not None
    return g in t


# ── FINAL_ANSWER 短答案协议 ──────────────────────────────────────────────
# 只解析显式 marker 后面的短答案；推理正文、引用编号和问题复述都不参与判分。
_FINAL_ANSWER_RE = re.compile(
    r"^\s*FINAL_ANSWER\s*[:：]\s*(.*?)\s*$",
    re.MULTILINE,
)
_ANSWER_SEPARATOR_RE = re.compile(r"[,，;；、]|\s+and\s+", re.I)
_ANSWER_WRAPPER_RE = re.compile(
    r"^[\s\"'`“”‘’<(\[{《【$€£¥]+|[\s\"'`“”‘’>)\]}》】。.!？?；;：:,，]+$"
)


class FinalAnswer(NamedTuple):
    """从模型输出中解析出的最终短答案。

    Attributes:
        text: 第一个 FINAL_ANSWER 后面的短答案；缺失或为空时是空串。
        found: 是否找到了非空 marker 行。
        warning: 格式异常提示，例如 marker 出现多次。
    """

    text: str
    found: bool
    warning: str | None


def extract_final_answer(raw: str) -> FinalAnswer:
    """提取第一个 FINAL_ANSWER 行，不做全文兜底。

    取第一个而不是最后一个：模型后文、网页摘录或 FOLLOWUP 生成结果中
    可能重复/伪造 marker，第一个显式结论最接近模型的最终判断。
    """
    matches = list(_FINAL_ANSWER_RE.finditer(raw or ""))
    if not matches:
        return FinalAnswer("", False, None)

    text = matches[0].group(1).strip()
    warning = "multiple_markers" if len(matches) > 1 else None
    return FinalAnswer(text, bool(text), warning)


def _canonical_answer_item(item: str) -> str:
    s = unicodedata.normalize("NFKC", str(item)).strip()
    s = _ANSWER_WRAPPER_RE.sub("", s).strip()
    s = unicodedata.normalize("NFKC", s).casefold()
    # 保留数值符号；移除普通标点、Markdown 和空白，让 "Yoshida." 和
    # "yoshida" 等价，但不做同义改写或翻译。
    return "".join(
        ch for ch in s
        if ch.isalnum() or ch in ".+-"
    )


def _numeric_key(s: str) -> str | None:
    """把可解析数字归一到统一字符串；非数字返回 None。"""
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", s):
        return None
    try:
        value = Decimal(s)
    except InvalidOperation:
        return None
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-"):
        text = "0"
    return text


def _answer_item_key(item: str) -> str:
    canonical = _canonical_answer_item(item)
    return _numeric_key(canonical) or canonical


def _split_answer_items(answer: str) -> list[str]:
    return [x for x in _ANSWER_SEPARATOR_RE.split(answer or "") if x.strip()]


def judge_final_exact(final_answer: str, gold: str) -> bool:
    """顺序敏感的 FINAL_ANSWER 判分。"""
    pred, target = _canonical_answer_item(final_answer), _canonical_answer_item(gold)
    if not pred or not target:
        return False
    if pred == target:
        return True
    return _numeric_key(pred) is not None and _numeric_key(pred) == _numeric_key(target)


def judge_final_set(final_answer: str, gold: str) -> bool:
    """多项答案集合判分：单项仍等价 exact；多项允许顺序变化。"""
    if judge_final_exact(final_answer, gold):
        return True

    pred_items = _split_answer_items(final_answer)
    gold_items = _split_answer_items(gold)
    if len(pred_items) < 2 or len(gold_items) < 2:
        return False
    return Counter(_answer_item_key(x) for x in pred_items) == Counter(
        _answer_item_key(x) for x in gold_items
    )


if __name__ == "__main__":
    g = load_gaia()
    b = load_bcz()
    print(f"GAIA (纯文本、无附件): {len(g)} 题")
    from collections import Counter
    print("  Level:", dict(Counter(c.level for c in g)))
    print(f"BrowseComp-ZH: {len(b)} 题")
    print("  Topic:", dict(Counter(c.level for c in b)))
    print("\n样例：")
    for c in g[:2] + b[:2]:
        print(f"  [{c.cid}] {c.question[:90]}…\n      → {c.answer}")
