# -*- coding: utf-8 -*-
"""新评测集 pilot：HotpotQA / 2WikiMultiHopQA / MuSiQue 各抽 N 题。

走主链路 baseline（MULTIHOP_ENABLED=0）+ 注入 P0/P1 评测协议（FINAL_ANSWER 严格判分），
额外调用 decompose_structured 检查多跳拆分与 core/auxiliary 是否合理，
并记录 NO_SEARCH、层命中、延迟、LLM 调用次数与潜在答案泄漏信号。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from evals import eval_datasets as ed  # noqa: E402
from evals import run_multihop_eval as ev  # noqa: E402
from evals import scoring  # noqa: E402
from src.configs.models_config import override_stage  # noqa: E402
from src.pipeline import decomposer, subq_validator  # noqa: E402
from src.rag import config as rag_config  # noqa: E402

SUSPICIOUS_DOMAINS = {
    "huggingface.co", "hf-mirror.com", "github.com", "raw.githubusercontent.com",
    "modelscope.cn", "kaggle.com", "opendatalab.com", "paperswithcode.com",
    "aistudio.baidu.com", "selectdataset.com", "csdn.net", "zhihu.com",
    "arxiv.org",
}
DATASET_NAME_HINTS = ("hotpotqa", "hotpot", "2wikimultihop", "2wiki", "musique")


def _norm(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", (s or "").lower())


def build_samples(per_src: int, seed: int):
    loaders = [
        ("hotpotqa", ed.load_hotpotqa),
        ("2wiki", ed.load_2wiki),
        ("musique", ed.load_musique),
    ]
    rnd = random.Random(seed)
    out = []
    for name, fn in loaders:
        rows = fn()
        rnd.shuffle(rows)
        out.extend(rows[:per_src])
        print(f"[pilot] {name}: loaded {len(rows)}, sampled {min(per_src, len(rows))}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-src", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=450)
    ap.add_argument("--out", default="evals/out/pilot_new_datasets.json")
    args = ap.parse_args()

    override_stage("summary", extra={"max_tokens": args.max_tokens})
    override_stage("rewriter", temperature=0.0)
    override_stage("router", temperature=0.0)
    ev.LLM_TIMEOUT = 120.0
    os.environ["MULTIHOP_ENABLED"] = "0"
    os.environ.setdefault("MULTIHOP_MAX_HOPS", "3")

    cases = build_samples(args.per_src, args.seed)

    tmp = tempfile.mkdtemp(prefix="pilot_new_datasets_")
    rag_config.L3_HISTORY_INDEX_DIR = os.path.join(tmp, "l3_history")
    os.makedirs(rag_config.L3_HISTORY_INDEX_DIR, exist_ok=True)

    import src.core.agent as agent_mod

    orig_chat = agent_mod.llm_chat
    call_counts = {}

    def eval_llm_chat(stage, messages, **overrides):
        call_counts[stage] = call_counts.get(stage, 0) + 1
        if stage != "summary":
            return orig_chat(stage, messages, **overrides)
        msgs = [dict(m) for m in messages]
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = str(msgs[0].get("content", "")) + ev._EVAL_SYSTEM_OVERRIDE
        if msgs and msgs[-1].get("role") == "user":
            msgs[-1]["content"] = str(msgs[-1].get("content", "")) + ev._FINAL_ANSWER_INSTRUCTION
        texts = []
        for _ in range(max(1, args.repeats)):
            text = ""
            for attempt in range(4):
                try:
                    call_counts["summary"] = call_counts.get("summary", 0) + 1
                    text = orig_chat(stage, msgs, **overrides)
                    break
                except Exception as e:
                    if "429" in str(e) or "RateLimit" in type(e).__name__ or "timeout" in str(e).lower():
                        time.sleep(4 * (attempt + 1))
                        continue
                    raise
            if scoring.parse_final(text) is None:
                retry_msgs = [dict(m) for m in msgs]
                if retry_msgs and retry_msgs[-1].get("role") == "user":
                    retry_msgs[-1]["content"] = str(retry_msgs[-1].get("content", "")) + ev._FINAL_ANSWER_RETRY
                try:
                    call_counts["summary"] = call_counts.get("summary", 0) + 1
                    text = orig_chat(stage, retry_msgs, **overrides)
                except Exception:
                    pass
            texts.append(text)
        sel_text, _ = scoring.select_majority_answer(texts)
        return sel_text

    agent_mod.llm_chat = eval_llm_chat

    from src.core.agent import AgenticSearchAgent
    t0 = time.perf_counter()
    agent = AgenticSearchAgent(qa_cache_backend="memory")
    agent.warmup(verbose=False)
    print(f"[pilot] agent ready {time.perf_counter()-t0:.1f}s multihop={agent.enable_multihop}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    if out_path.exists():
        try:
            results = json.load(open(out_path))
        except Exception:
            results = []
    done = {r["cid"] for r in results if r.get("done")}

    def save():
        tmpf = str(out_path) + ".tmp"
        json.dump(results, open(tmpf, "w"), ensure_ascii=False, indent=1)
        os.replace(tmpf, out_path)

    try:
        for i, c in enumerate(cases, 1):
            if c.cid in done:
                continue
            call_counts.clear()
            events = []
            row = {
                "cid": c.cid, "src": c.source, "level": c.level,
                "question": c.question, "gold": c.answer,
            }
            t1 = time.perf_counter()
            try:
                res = agent.chat(
                    c.question,
                    verbose=False,
                    on_event=events.append,
                    session_id=f"pilot-{c.cid}",
                    return_result=True,
                )
                ms = round((time.perf_counter() - t1) * 1000)
                text = res.text or ""
                final = scoring.parse_final(text)
                strict_ok = scoring.judge_strict(text, c.answer)
                fmt = scoring.format_ok(text)
                refusal = bool(final is not None and (
                    final.strip().upper() in ("UNKNOWN", "N/A")
                    or scoring.has_refusal(final)
                ))
                stages = [e.get("stage") for e in events if e.get("type") == "step"]
                rewrite_details = [e.get("detail", "") for e in events if e.get("stage") == "rewrite"]
                sources = res.sources or []
                src_dicts = [s.to_dict() if hasattr(s, "to_dict") else dict(s) for s in sources]
                norm_q = _norm(c.question)
                norm_g = _norm(c.answer)
                joined = " ".join(
                    f"{d.get('title','')} {d.get('snippet','')} {d.get('url','')}"
                    for d in src_dicts
                )
                norm_joined = _norm(joined)
                domains = {str(d.get("domain") or "").lower() for d in src_dicts}
                suspicious = sorted(dom for dom in domains if any(dom == s or dom.endswith("." + s) for s in SUSPICIOUS_DOMAINS))
                low_joined = joined.lower()
                row.update({
                    "done": True, "ok_agent": True, "ms": ms,
                    "text_len": len(text),
                    "final_answer": final,
                    "strict_ok": strict_ok,
                    "fmt": fmt,
                    "refusal": refusal,
                    "legacy_ok": ed.judge(text, c.answer),
                    "stages": stages,
                    "no_retrieve": "retrieve" not in stages,
                    "no_search_rewrite": any("NO_SEARCH" in str(d) for d in rewrite_details),
                    "used_tool": getattr(res, "used_tool", None),
                    "cache_hit": getattr(res, "cache_hit", None),
                    "layer_hits": dict(getattr(res, "layer_hits", {}) or {}),
                    "sources": len(src_dicts),
                    "citations": len(res.citations or []),
                    "invalid_citations": getattr(res, "invalid_citation_count", None),
                    "followups": len(getattr(res, "followups", []) or []),
                    "llm_calls": dict(call_counts),
                    "leak": {
                        "suspicious_domains": suspicious,
                        "dataset_name_in_source": any(h in low_joined for h in DATASET_NAME_HINTS),
                        "question_in_source": len(norm_q) >= 15 and norm_q in norm_joined,
                        "gold_in_source": len(norm_g) >= 3 and norm_g in norm_joined,
                    },
                    "sources_detail": [
                        {
                            "id": d.get("id"), "title": (d.get("title") or "")[:120],
                            "url": (d.get("url") or "")[:160], "domain": d.get("domain"),
                            "layer": d.get("layer"), "snippet": (d.get("snippet") or "")[:200],
                        }
                        for d in src_dicts
                    ],
                })
            except Exception as e:
                row.update({
                    "done": True, "ok_agent": False,
                    "error": f"{type(e).__name__}: {e}"[:300],
                    "traceback": traceback.format_exc()[-1200:],
                    "strict_ok": False, "fmt": False, "refusal": False,
                })

            # 分解检查（与 baseline 独立调用一次）
            td = time.perf_counter()
            try:
                plan = decomposer.decompose_structured(c.question)
                texts = [sq.text for sq in plan.sub_questions]
                kept, dropped = subq_validator.validate_sub_questions(c.question, texts)
                row["decompose"] = {
                    "ok": True,
                    "ms": round((time.perf_counter() - td) * 1000),
                    "reasoning_only": plan.reasoning_only,
                    "n_sub": len(plan.sub_questions),
                    "n_core": sum(1 for sq in plan.sub_questions if sq.role == "core"),
                    "n_aux": sum(1 for sq in plan.sub_questions if sq.role == "auxiliary"),
                    "dropped": len(dropped),
                    "sub_questions": [{"text": sq.text[:160], "role": sq.role} for sq in plan.sub_questions],
                }
            except Exception as e:
                row["decompose"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}

            results.append(row)
            save()
            print(
                f"[{i}/{len(cases)}] {c.cid} ({c.source}/{c.level}) "
                f"ok={row.get('ok_agent')} {row.get('ms','-')}ms "
                f"strict={row.get('strict_ok')} fmt={row.get('fmt')} ref={row.get('refusal')} "
                f"nosearch={row.get('no_retrieve')} layer={row.get('layer_hits')} "
                f"src={row.get('sources')} leak={row.get('leak')} "
                f"dec={row.get('decompose',{}).get('n_sub')}/{row.get('decompose',{}).get('n_aux')}"
                f"{'/R' if row.get('decompose',{}).get('reasoning_only') else ''}",
                flush=True,
            )
    finally:
        try:
            agent.close()
        except Exception:
            pass
    print("[pilot] DONE", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
