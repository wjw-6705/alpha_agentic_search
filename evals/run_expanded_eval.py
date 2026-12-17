# -*- coding: utf-8 -*-
"""扩展评测集 baseline vs multihop 评测（HotpotQA / 2Wiki / MuSiQue）。

- 读取 expanded manifest（evals/expanded_sets.py 生成）；
- 同题首跳证据共享，baseline 与 multihop 的控制变量更干净；
- 两臂都走 P0 严格 FINAL_ANSWER + P1 拒答边界 prompt + K 次多数票；
- 额外记录归一化 EM/F1、答案泄漏信号（leak_filter）与多跳 trace。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from evals import eval_datasets as ed  # noqa: E402
from evals import run_multihop_eval as ev  # noqa: E402
from evals import scoring  # noqa: E402
from evals.leak_filter import detect_leak  # noqa: E402
from evals.multihop_metrics import best_metrics, containment_match  # noqa: E402
from src.configs.models_config import override_stage  # noqa: E402
from src.rag.retriever import LayeredRetriever  # noqa: E402


class FirstHopProxy:
    def __init__(self, inner, question, first_res):
        self.inner = inner
        self.question = question
        self.first_res = first_res

    def retrieve(self, query, **kw):
        if query == self.question:
            return self.first_res
        return self.inner.retrieve(query, **kw)


def passages_to_sources(passages) -> list[dict]:
    out = []
    for p in passages or []:
        url = getattr(p, "url", "") or ""
        dom = urlparse(url).netloc.lower() if url else ""
        out.append({
            "title": getattr(p, "title", "") or "",
            "url": url,
            "domain": dom,
            "layer": getattr(p, "layer", "") or "",
            "snippet": (getattr(p, "text", "") or "")[:300],
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="evals/out/expanded_300_manifest.json")
    ap.add_argument("--arms", default="baseline,multihop")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=450)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="evals/out/expanded_300_eval.json")
    args = ap.parse_args()

    override_stage("summary", extra={"max_tokens": args.max_tokens})
    override_stage("rewriter", temperature=0.0)
    override_stage("router", temperature=0.0)
    ev.LLM_TIMEOUT = 120.0
    ev._LLM_POOL = ThreadPoolExecutor(max_workers=args.workers)

    manifest = json.load(open(args.manifest))
    if args.limit:
        manifest = manifest[: args.limit]
    arms = [a.strip() for a in args.arms.split(",") if a.strip() in ("baseline", "multihop")]
    print(f"[exp-eval] cases={len(manifest)} arms={arms} repeats={args.repeats} workers={args.workers}", flush=True)

    system_prompt = ev.build_summary_system() + ev._EVAL_SYSTEM_OVERRIDE
    r = LayeredRetriever(qa_cache=None, enable_l3=False)
    r.warmup(verbose=False)

    entries = {}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        try:
            entries = json.load(open(out_path))
        except Exception:
            entries = {}
    done = {k for k, v in entries.items() if v.get("done")}

    def save():
        tmp = str(out_path) + ".tmp"
        json.dump(entries, open(tmp, "w"), ensure_ascii=False, indent=1)
        os.replace(tmp, out_path)

    fut_map = {}
    ex = ThreadPoolExecutor(max_workers=args.workers)

    def make_task(user_base: str, golds: list[str]):
        def task():
            user = user_base + ev._FINAL_ANSWER_INSTRUCTION
            texts, calls, last_err = [], 0, ""
            for _ in range(max(1, args.repeats)):
                text, err = "", ""
                for attempt in range(4):
                    try:
                        t, c = ev._answer_once(system_prompt, user, final_answer_protocol=True)
                        calls += c
                        text = t
                        break
                    except Exception as e:
                        etext = f"{type(e).__name__}: {e}"[:200]
                        if "429" in str(e) or "RateLimit" in type(e).__name__ or "timeout" in etext.lower():
                            time.sleep(4 * (attempt + 1))
                            continue
                        err = etext
                        break
                if err:
                    last_err = err
                    text = ""
                texts.append(text)
            sel_text, vote_meta = scoring.select_majority_answer(texts)
            sel_final = scoring.parse_final(sel_text)
            metrics = best_metrics(sel_final or "", golds)
            containment = any(containment_match(sel_final or "", g) for g in golds) if sel_final else False
            return {
                "selected_final": sel_final,
                "strict_ok": scoring.judge_strict(sel_text, golds[0] if golds else ""),
                "fmt": scoring.format_ok(sel_text),
                "refusal": bool(sel_final is not None and (
                    sel_final.strip().upper() in ("UNKNOWN", "N/A")
                    or scoring.has_refusal(sel_final)
                )),
                "legacy_ok": ed.judge(sel_text, golds[0] if golds else ""),
                "norm_containment_ok": containment,
                "em": metrics["em"],
                "f1": metrics["f1"],
                "vote_dist": vote_meta.get("summary_vote_dist"),
                "missing_markers": vote_meta.get("summary_missing_markers"),
                "summary_calls": calls,
                "err": last_err or None,
            }
        return task

    def drain(block=False):
        if not fut_map:
            return
        done_f, _ = (wait(list(fut_map)) if block else wait(list(fut_map), timeout=0))
        for fut in done_f:
            key, arm = fut_map.pop(fut)
            try:
                res = fut.result()
            except Exception as e:
                res = {"err": f"{type(e).__name__}: {e}"[:200], "strict_ok": False, "fmt": False}
            entries[key].setdefault("summary", {})[arm] = res
            entries[key]["done"] = all(a in entries[key].get("summary", {}) for a in arms)
        save()

    for qi, item in enumerate(manifest, 1):
        cid = item["cid"]
        if all(f"{cid}::{a}" in done for a in arms):
            continue
        q = item["question"]
        golds = list(item.get("aliases") or [item.get("answer", "")])
        if not golds:
            golds = [item.get("answer", "")]
        base_res = r.retrieve(q)
        base_passages = list(base_res.passages)
        base_block, _ = ev.build_evidence_block(base_passages)

        for arm in arms:
            key = f"{cid}::{arm}"
            if key in entries and entries[key].get("done"):
                continue
            t0 = time.perf_counter()
            try:
                if arm == "baseline":
                    res = base_res
                    passages = base_passages
                    block = base_block
                    trace = None
                    ms_retrieval = round((time.perf_counter() - t0) * 1000)
                else:
                    from src.pipeline.multihop import LoopController
                    lc = LoopController(FirstHopProxy(r, q, base_res), max_hops=3)
                    res, trace = lc.run(q)
                    passages = list(res.passages)
                    block, _ = ev.build_evidence_block(passages)
                    ms_retrieval = round((time.perf_counter() - t0) * 1000)
                sources = passages_to_sources(passages)
                entry = {
                    "cid": cid, "src": item.get("src"), "level": item.get("level"),
                    "arm": arm, "question": q, "gold": item.get("answer"),
                    "golds": golds, "done": False,
                    "ms_retrieval": ms_retrieval,
                    "hops": max(1, len(trace.hops)) if trace is not None else 1,
                    "stop_reason": trace.stop_reason if trace is not None else "baseline",
                    "sub_questions": trace.sub_questions if trace is not None else [],
                    "optional_sub_questions": trace.optional_sub_questions if trace is not None else [],
                    "dropped_sub_questions": trace.dropped_sub_questions if trace is not None else [],
                    "hop_records": [
                        {"index": h.index, "query": h.query[:120], "passages": h.passages,
                         "new_passages": h.new_passages, "dropped_passages": h.dropped_passages,
                         "fills_gap": h.fills_gap}
                        for h in (trace.hops if trace is not None else [])
                    ],
                    "layer_hits": dict(getattr(res, "layer_hits", {}) or {}),
                    "final_passages": len(passages),
                    "final_context_chars": len(block),
                    "sources": len(sources),
                    "leak": detect_leak(q, golds, sources),
                    "summary": {},
                }
                entries[key] = entry
                user_base = ev.build_user_message(q, block)
                fut = ex.submit(make_task(user_base, golds))
                fut_map[fut] = (key, arm)
            except Exception as e:
                entries[key] = {
                    "cid": cid, "src": item.get("src"), "level": item.get("level"),
                    "arm": arm, "question": q, "gold": item.get("answer"),
                    "done": True, "ok_loop": False,
                    "error": f"{type(e).__name__}: {e}"[:300],
                    "summary": {},
                }
                save()
        drain(block=False)
        while len(fut_map) > args.workers * 4:
            wait(list(fut_map), timeout=5, return_when="FIRST_COMPLETED")
            drain(block=False)
        save()
        print(f"[{qi}/{len(manifest)}] {cid} pending={len(fut_map)}", flush=True)

    drain(block=True)
    save()
    print("[exp-eval] DONE", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
