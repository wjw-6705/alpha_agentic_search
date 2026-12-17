# -*- coding: utf-8 -*-
"""扩展评测集构建：三个新数据集的按题型/跳数分层确定性抽样与 manifest。"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from evals import eval_datasets as ed


def _case_dict(c) -> dict:
    return {
        "cid": c.cid, "src": c.source, "level": c.level,
        "question": c.question, "answer": c.answer,
        "aliases": list(getattr(c, "aliases", ()) or ()),
    }


def stratified_sample(rows: list, n: int, seed: int) -> list:
    """按 level 分组做比例分层抽样（最大余数法分配名额）。"""
    if n <= 0 or not rows:
        return []
    if n >= len(rows):
        out = list(rows)
        random.Random(seed).shuffle(out)
        return out
    rnd = random.Random(seed)
    groups: dict[str, list] = defaultdict(list)
    for c in rows:
        groups[str(c.level or "unknown")].append(c)
    for g in sorted(groups):
        rnd.shuffle(groups[g])
    total = len(rows)
    keys = sorted(groups)
    quotas = {k: n * len(groups[k]) / total for k in keys}
    counts = {k: int(math.floor(quotas[k])) for k in keys}
    remaining = n - sum(counts.values())
    for k in sorted(keys, key=lambda k: (-(quotas[k] - counts[k]), k))[:remaining]:
        counts[k] += 1
    out = []
    for k in keys:
        out.extend(groups[k][:counts[k]])
    rnd.shuffle(out)
    return out


def build_expanded(per_src: int = 100, seed: int = 42) -> list[dict]:
    loaders = [
        ("hotpotqa", ed.load_hotpotqa),
        ("2wiki", ed.load_2wiki),
        ("musique", ed.load_musique),
    ]
    out: list[dict] = []
    for name, fn in loaders:
        rows = fn()
        sampled = stratified_sample(rows, per_src, seed)
        out.extend(_case_dict(c) for c in sampled)
        print(f"[expanded] {name}: {len(rows)} available -> {len(sampled)} sampled", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-src", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="evals/out/expanded_300_manifest.json")
    args = ap.parse_args()
    items = build_expanded(args.per_src, args.seed)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(items, open(p, "w"), ensure_ascii=False, indent=1)
    from collections import Counter
    print("[expanded] total", len(items), "by src/level:",
          dict(Counter((x["src"], x["level"]) for x in items)), flush=True)
    print("[expanded] saved", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
