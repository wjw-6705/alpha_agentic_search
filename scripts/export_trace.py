# -*- coding: utf-8 -*-
"""导出一次问答的完整轨迹（trace replay 的数据源）。

用法
────────────────────────────────────────────────────────────────────
    python scripts/export_trace.py "问题"                    # 多跳（默认）
    python scripts/export_trace.py "问题" --no-multihop      # 基线单跳
    python scripts/export_trace.py "问题" -o 前端原型/demo_trace.json

输出格式 trace-v1
────────────────────────────────────────────────────────────────────
{
  "schema": "trace-v1",
  "meta":   {question, model, created_at, total_ms, multihop, confidence, low_evidence, rewritten},
  "steps":  [{stage, title, detail, elapsed_ms}],      # 与 on_event 同构
  "multihop": {stop_reason, llm_calls, total_ms, sub_questions, hops:[...]},
  "answer":  "...",
  "followups": [...],
  "citations": [...],
  "layers":  {"L2_wiki": 8, ...},
  "sources": [{title, url, layer, score, cited}]
}
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _src_dict(s) -> dict:
    if hasattr(s, "to_dict"):
        try:
            return s.to_dict()
        except Exception:
            pass
    return {k: getattr(s, k, None)
            for k in ("title", "url", "layer", "score", "cited", "text")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("-o", "--out", default="前端原型/demo_trace.json")
    ap.add_argument("--no-multihop", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()

    if args.no_multihop:
        os.environ["MULTIHOP_ENABLED"] = "0"
    else:
        os.environ.setdefault("MULTIHOP_ENABLED", "1")

    from src.core.agent import AgenticSearchAgent
    from src.configs import models_config as M

    agent = AgenticSearchAgent()
    if not args.no_warmup:
        agent.warmup(verbose=False)

    res = agent.chat(args.question, return_result=True)

    mh = getattr(agent, "last_multihop_trace", None)
    payload = {
        "schema": "trace-v1",
        "meta": {
            "question": args.question,
            "model": M.STAGES["summary"].get("model"),
            "provider": M.STAGES["summary"].get("provider"),
            "created_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "total_ms": getattr(res, "elapsed_ms", None),
            "multihop": mh is not None,
            "confidence": getattr(res, "confidence", None),
            "low_evidence": getattr(res, "low_evidence", None),
            "rewritten": getattr(res, "rewritten", None),
        },
        "steps": getattr(res, "trace", []) or [],
        "multihop": mh.as_dict() if hasattr(mh, "as_dict") else None,
        "answer": getattr(res, "text", str(res)),
        "followups": getattr(res, "followups", []) or [],
        "citations": getattr(res, "citations", []) or [],
        "layers": getattr(res, "layer_hits", {}) or {},
        "sources": [_src_dict(s) for s in (getattr(res, "sources", []) or [])],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # default=str：citations 里是 Citation 数据类，直接 json.dumps 会 TypeError。
    # 回放页只需要可读文本，转成 str 足够，且不会因为一个字段挂掉整个导出。
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print(f"[trace] 已写出 {out}")
    print(f"  steps={len(payload['steps'])} sources={len(payload['sources'])} "
          f"multihop={'yes' if mh else 'no'} total={payload['meta']['total_ms']}ms")
    agent.close()


if __name__ == "__main__":
    main()
