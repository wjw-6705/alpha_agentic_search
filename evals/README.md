# 多跳检索评测（GAIA / BrowseComp-ZH）

用来回答一个具体的决策问题：**要不要给系统加 Controllable loop agent？**

三个对照臂全部实现在 `run_multihop_eval.py` 内部，**不改动任何生产代码** ——
先用数据决策，再决定是否动主链路。

## 三个 arm

| arm | 做法 | 额外 LLM 调用 | 并发 |
|---|---|---|---|
| `baseline` | 现状，单轮 `retrieve()` | 0 | — |
| `suggest1` | 并列实体拆子 query **并发**检索（复用 `entities.extract_parallel_entities`） | **0** | 是，耗时取 max |
| `suggest3` | loop agent：planner 判断够不够 + 给下一跳，`MAX_HOP=3` | 每多一跳 +1（实测 ~1.9s） | 否，串行 |

`suggest1` 不需要 LLM 是关键差异：实体识别是纯规则的，实测 0.024ms、误报率 0。

## 拉数据

数据文件不入库（见 `.gitignore` 的 `evals/data/`）。

```bash
mkdir -p evals/data && cd evals/data

# ── BrowseComp-ZH（289 题，公开）──
# Topic/Question/Answer 三列是 XOR 加密的，密码是每行自带的 canary 字段
curl -sL -o bcz.parquet \
  "https://huggingface.co/datasets/PALIN2018/BrowseComp-ZH/resolve/main/test.parquet"
curl -sL -o decrypt.py \
  "https://huggingface.co/datasets/PALIN2018/BrowseComp-ZH/resolve/main/browsecomp-zh-decrypt-parquet.py"
python decrypt.py --input bcz.parquet --output bcz_plain.parquet

# ── GAIA（127 题纯文本子集）──
# 官方 gaia-benchmark/GAIA 是 gated（401），改用公开纯文本镜像。
# 取 validation 而非 test：test 答案不公开，必须提交 leaderboard 才有分。
curl -sL -o gaia_val.parquet \
  "https://huggingface.co/datasets/sayan1101/gaia_filtered_text_only/resolve/main/data/validation-00000-of-00001.parquet"
```

`load_gaia()` 默认再排除**需要读附件**的题（127 → 116）：本系统没有读
xlsx/mp3/png 的工具，这些题无论哪个 arm 都会挂，算进分母只会得到一个
无法用于决策的低分。

## 跑

```bash
python evals/datasets.py                                   # 检查数据
python evals/run_multihop_eval.py --dataset gaia --limit 20
python evals/run_multihop_eval.py --dataset bcz  --limit 20
python evals/run_multihop_eval.py --dataset both --limit 20 \
    --arms baseline,suggest1,suggest3 --out /tmp/eval_both.json
python evals/run_multihop_eval.py --dataset gaia --limit 30 \
    --arms baseline,suggest3 --judge both \
    --out evals/out/gaia30_final_vs_legacy.json
```

`--seed` 固定抽样（默认 42），三个 arm 跑的是同一批题。

## 判分协议

默认 `--judge final`：评测侧会在 summary prompt 后追加一条输出协议，要求
模型第一行输出 `FINAL_ANSWER: <short answer>`，然后只对这一行做短答案
判分。解释、引用编号和问题复述都不参与判分。这样测的是“最终给出的答案
是否正确”，而不是“回答中是否出现过标准答案”。

可用口径：

| 参数 | 行为 |
|---|---|
| `--judge final` | 默认；只判 `FINAL_ANSWER`，多项答案允许顺序变化 |
| `--judge legacy` | 旧的全文宽松包含判分，用于复现历史实验 |
| `--judge both` | 同时记录 legacy 与 final；主指标 `ok` 使用 final |

逐题 JSON 会额外记录 `format_ok`、`final_answer`、`final_exact_ok`、
`final_set_ok` 和 `legacy_ok`。迁移到新口径时先用 `both` 跑一个子集，检查
`format_ok` 比例和 legacy 虚高幅度；格式有效率达到 95% 以上再跑全量更稳。

## 读结果时注意

**绝对分数没有意义，只看 arm 之间的相对差异。**

这两个集是故意设计成搜索引擎难解的：

- GAIA Level 2/3 平均要 5~10+ 次工具调用；官方 baseline（GPT-4 + 插件）
  Level 1 约 30%、Level 3 接近 0%。
- BrowseComp-ZH 刻意把实体名**混淆掉**（"某个知名的葡萄酒产区中的某个
  地区…20-40 公里范围内存在一家足球俱乐部"）。同源的英文 BrowseComp 上
  GPT-4o 仅 0.6%、带浏览的 o1 约 9.9%。

所以低分是预期内的。决策看两件事：

1. **`suggest3` 相对 `baseline` 修好了几题、弄坏了几题**（报告最后一节直接列
   题号）。如果修好数 ≈ 弄坏数，那 loop 的收益就是噪声，不值得付延迟。
2. **耗时的 P90 / 最差值**，不是中位数 —— loop 的代价集中在长尾。

旧的 legacy 判分是宽松包含匹配，用于历史结果对照。它可能把“正文提到过
标准答案、但最终结论是 UNKNOWN”的题判对，因此不适合作为新实验的主指标。
