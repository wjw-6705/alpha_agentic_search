# -*- coding: utf-8 -*-
"""多跳检索演示：跑一个问题，打印每一跳与最终答案。

用法：
    python scripts/multihop_demo.py "问题"
    python scripts/multihop_demo.py "问题" --no-decompose --max-hops 2
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--max-hops", type=int, default=3)
    ap.add_argument("--budget-sec", type=float, default=120.0)
    ap.add_argument("--no-decompose", action="store_true")
    ap.add_argument("--stream", action="store_true")
    args = ap.parse_args()

    os.environ["MULTIHOP_ENABLED"] = "1"
    os.environ["MULTIHOP_MAX_HOPS"] = str(args.max_hops)
    os.environ["MULTIHOP_BUDGET_SEC"] = str(args.budget_sec)
    os.environ["MULTIHOP_DECOMPOSE"] = "0" if args.no_decompose else "1"

    from src.core.agent import AgenticSearchAgent

    agent = AgenticSearchAgent()
    agent.warmup(verbose=False)

    print(f"\n问题：{args.question}\n" + "=" * 70)
    ans = agent.chat(
        args.question,
        is_stream=args.stream,
        on_event=lambda e: print(
            f"  [{e.get('stage',''):<9}] {str(e.get('detail',''))[:100]}"
        ) if e.get("type") == "step" and e.get("stage") in (
            "decompose", "hop", "stop", "retrieve", "rewrite", "answer"
        ) else None,
    )
    print("=" * 70)
    print(str(ans))
    agent.close()


if __name__ == "__main__":
    main()
