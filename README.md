# Alpha Agentic Search (AAS)

> **稳定、可控、低耗时**的 Multi-Agent 分层记忆 Agentic 搜索框架。

> 用 `Route → Rewrite → Retrieve → Verify → Summary` 的经典链路做联网问答，

> 并在检索侧接入一套 **5 层记忆 RAG 栈（L1–L5）**，实现 Perplexity 式的 **"越用越强"**。

---

## 缘起

自 Agent 概念被提出以来，学术界涌现了大量 search agent 框架：从最早的 Search-R1，到后来各种用于刷榜的 web search。这些工作给了我们无尽的启发；但对工业界、AI 搜索初学者、以及想搭建个人搜索助手的极客们来说，**层次化、稳定可控、耗时短**永远是最基础的需求。

业界那么多 AI 搜索应用，真正火出圈的也就 Perplexity、秘塔等。一个很重要的原因是：**如何让你的搜索越用越好用**。搭建一套完整多级检索、会自动更新、支持不同问题分层处理、快速响应的 harness search agent 框架，可能远比单个模型优化、或高耗时无法容忍的 multi-agent 自进化更重要。

相比后者的纯粹预研，前者更多考虑真实落地会遇到的 long-horizon 与边界纠偏问题 —— 某种程度上，这可能是未来研究更值得关注的方向。

Alpha Agentic Search 对上述问题做了初步探索，其思想内核在快手 AI 搜上也有相应落地。更进一步，作为一个逐步迭代的项目，我们把每次优化的缺陷&改进也都进行了详细的记录，这对于了解Agentic Search的设计理念有着很大帮助。无论您是初学者、刚入行的 AI 工程师，还是资深 AI 搜索架构师，希望这套系统对您都有所启发。

- 作者主页：https://benchen4395.github.io
- 交流与建议：benchen4395@gmail.com
- 英文版说明：*[English README](README_en.md)*

<table align="center">
  <tr>
    <td align="center"><img width="450" src="images/benbot_hello.png" alt="benbot hello"></td>
    <td align="center"><img width="450" src="images/benbot_qa.png" alt="benbot QA"></td>
  </tr>
</table>
<h5 align="center">
The demo of benbot (AAS) in local Macbook.
</h5>

---

## 目录

- [核心特性](#核心特性)
- [1. 快速开始](#1-快速开始)
  - [1.3 预置索引数据（开箱即用）](#13-预置索引数据开箱即用可选)
- [2. 系统架构](#2-系统架构)
- [3. 配置入口](#3-配置入口)
- [4. 分层记忆 RAG 栈](#4-分层记忆-rag-栈)
- [5. 可靠性与安全设计](#5-可靠性与安全设计)
- [6. 目录结构](#6-目录结构)
- [7. 常见操作](#7-常见操作)
- [8. 扩展点](#8-扩展点)
- [9. 测试](#9-测试)
- [10. 路线图](#10-路线图)
- [11. License](#11-license)

---

## 核心特性

| 特性 | 说明 |
|---|---|
| **5 层记忆检索** | L1 缓存 / L2 Wikipedia / L3 历史 / L4 实时联网 / L5 知识图谱，Router 决定激活哪些层，并行召回后 RRF 融合 |
| **统一向量空间** | L1–L5 全部使用 FlagEmbedding **BGE-M3** 编码，跨层可比、可融合 |
| **多 Provider / 多 Stage** | 每个阶段（路由 / 改写 / 回答）独立选模型、改 prompt，业务代码零硬编码 |
| **跨层分数校准** | 各层原始分（余弦 / 位次 / 混合分）统一映射到 `P(relevant)`，再用噪声-OR 聚合出整体置信度 |
| **延迟治理** | 分层延迟预算 + 超时软放弃（主预算 + 短宽限）+ 启动预热，前台延迟有上界 |
| **来源归因** | 每条 `[n]` 引用都被系统解析、校验、映射到 URL；能检测"引用幻觉" |
| **Prompt Injection 防护** | 三层防护：内容清洗 → `<doc>` 结构化定界 → system prompt 守卫声明 |
| **执行透明化** | Claude Code 风格：每个流水线步骤实时展示并标注耗时（CLI trace / Web 可折叠步骤块） |
| **越用越强** | 每次成功回答异步归档到 L1/L3，热点问题二次命中即毫秒返回 |
| **KG 实体消歧** | L5 用 `weight × log1p(入度)` 组合分排序，把「北京→美国小镇」这类同名碰撞压下去；再叠 description 词面重叠与类型-意图匹配两层上下文信号（消歧 6/11 → 11/11）|

---

## 1. 快速开始

### 1.1 安装

```bash
# 1) 本地 LLM（router / rewriter 阶段默认走 ollama）
ollama pull qwen3:4b-instruct-2507-q8_0
ollama serve

# 2) Python 依赖（建议使用独立 conda 环境）
conda create -n search-agent python=3.11 && conda activate search-agent
pip install -r requirements.txt

# 3) rewriter / summary 阶段走 OpenAI 兼容协议的远端模型（默认 Tokenverse 网关）
export TOKENVERSE_API_KEY="xxx"
#    或改回 DeepSeek 官方：见 §3 Stage 配置示例里的注释块
# export DEEPSEEK_API_KEY="sk-xxx"

# 4) L4 联网搜索（可选，全部不配时 L4 返回空，系统仍可用 L1/L2/L3/L5）
#    链路 IQS → DeepSeek → Tavily → Serper → DDG → Bing，配哪个就用哪个，详见 §5.8
export IQS_API_KEY="xxx"        # 推荐：一次请求直接带回正文，无需二次抓取
export DEEPSEEK_SEARCH_API_KEY="sk-xxx"  # DeepSeek 官方 Search API；不设则回退 DEEPSEEK_API_KEY
export TAVILY_API_KEY="tvly-xxx"
export SERPER_API_KEY="xxx"     # DDG 无需 key，作为最后兜底
```

### 1.2 运行

```bash
python main.py                       # CLI 终端交互
python main_web.py --port 7860       # Gradio Web 图形界面
```

启动时会打印当前各 stage 使用的模型。

> **关于离线索引**：RAG 的 L2（Wikipedia）/ L5（知识图谱）需要离线构建才会真正召回；
> **未构建索引时这两层自然返回空，系统仍可正常用 L1/L3/L4 工作**。
> 不想自己跑几十小时的离线构建，可直接下载预置索引包 —— 见下方 §1.3。
> 从零构建见 [`src/rag/README.md`](src/rag/README.md) §3.3。

### 1.3 预置索引数据（开箱即用，可选）

L2/L5 的离线构建要下载 Wikipedia dump 与 Wikidata truthy dump（原始文件几十 GB），
全流程跑完需要数十小时。为方便直接体验完整的 5 层检索，我们把**构建好的索引**
打包发布在 Hugging Face：

**<https://huggingface.co/datasets/benchen4395/alpha_agentic_search_ragdata>**

```bash
# 方式一：huggingface-hub（推荐，断点续传）
pip install -U "huggingface_hub[cli]"
hf download benchen4395/alpha_agentic_search_ragdata \
    alpha_agentic_search_data.zip --repo-type dataset --local-dir .

# 方式二：curl（-C - 支持断点续传）
curl -L -C - -o alpha_agentic_search_data.zip \
  https://huggingface.co/datasets/benchen4395/alpha_agentic_search_ragdata/resolve/main/alpha_agentic_search_data.zip

# 解压：压缩包内自带 data/ 顶层目录，故在**项目根**解压即可
unzip alpha_agentic_search_data.zip -d /path/to/alpha_agentic_search/
```

> ⚠️ **解压位置**：包内路径形如 `data/rag_data/...`，所以要在**项目根**解压，
> 而不是在 `data/` 里 —— 否则会套成 `data/data/rag_data/`，各层全部读不到。
> 解压后应能看到 `data/rag_data/wikidata_zh_kg.db`。

**体积**（下载前请确认磁盘空间）：

| | 大小 |
|---|---|
| 压缩包 | **5.9 GB** |
| 解压后 | **14.4 GB** |
| 解压期间峰值占用 | 约 **20 GB**（压缩包与解压产物并存） |

**包内容**：

```
data/
├── rag_data/                          14.3 GB
│   ├── wikidata_zh_kg.db              10.7 GB   L5 知识图谱（SQLite，约 1038 万实体）
│   ├── wiki_zh_emb_hnsw.faiss          2.6 GB   L2 Wikipedia 向量索引（BGE-M3 + HNSW）
│   ├── wiki_zh_chunks.jsonl            842 MB   L2 chunk 正文（与索引逐行对齐）
│   ├── l3_history/                     153 MB   L3 历史归档（可删，删了从零积累）
│   ├── wikidata_zh_kg_hot_emb.npy       12 MB   L5 热门实体 description 向量
│   └── wiki_zh_kg_hot_qids.txt          27 KB   与 hot_emb 逐行对齐的 QID
├── qa_cache/                           475 KB   L1 预热问答（正文 + 向量 + 原始 query）
└── search_cache/                        98 KB   联网搜索结果缓存
```

三点说明：

- **BGE-M3 模型本身不在包内**，首次运行时由 `FlagEmbedding` 自动下载（约 2.3 GB）。
- **`l3_history/` 是我本人跑测试攒下的归档**，仅作演示。介意的话删掉即可 ——
  L3 会在你每次成功提问后重新积累，这正是"越用越强"的那一层。
- 包内**不含** `wiki_zh_kg_hot.faiss`。它是离线脚本 11 的产物，但检索期
  `linker.py` 只读 `.npy` + `.txt` 两个文件、并不读这个索引。
  已实测：把该文件移走后 L5 仍能正常召回，所以包是**运行期完整**的。

> 完全不下载也能用：此时 L2/L5 返回空，系统走 L1 + L3 + L4（实时联网），
> 功能完整，只是少了本地常识与结构化事实两路召回。

### 1.4 CLI 命令

| 命令 | 作用 |
|---|---|
| `config` | 查看当前各阶段模型 / 模式 |
| `clear` | 清空会话记忆 |
| `:stream on\|off` | 切换流式 / 非流式输出 |
| `:save-interrupt on\|off` | 流式中途打断时，已收到部分是否入库 |
| `exit` | 退出 |

### 1.5 作为库调用

```python
from src.core.agent import AgenticSearchAgent

agent = AgenticSearchAgent()
agent.warmup()                       # 建议：启动时预热一次（RAG 先、LLM 后）

answer = agent.chat("量子计算是什么")   # 走 L1→L5，成功后自动归档到 L3
print(answer)

agent.close()                        # 退出前 flush 归档队列
```

---

## 2. 系统架构

```
                         ┌─────────────────────────────────┐
   用户输入  ──────────►  │ main.py (CLI) / main_web.py(Web) │
                         └───────────────┬─────────────────┘
                                         ▼
                         ┌────────────────────────────────────┐
                         │ src/core/agent.py                  │  主控编排
                         │ AgenticSearchAgent                 │
                         └───────────────┬────────────────────┘
                                         │
      ┌──────────────┬───────────────────┼───────────────────┬──────────────┐
      ▼              ▼                   ▼                   ▼              ▼
    Step0 L1       Step1 路由           Step2 改写          Step2 检索      Step3 回答
    src/cache/     src/pipeline/        src/pipeline/       src/rag/       src/core/
     qa_cache.py    tool_router.py       query_rewriter.py  LayeredRetriever llm_client.py
    (精确+模糊)     └► src/tools/        └► context_provider  (L1–L5)       └► src/configs/
                    time/weather        (时间/位置)                       (models_config / prompts)
                    github/arxiv
```

**一轮 `chat()` 的执行链**（见 `src/core/agent.py`）：

```
0) L1 QACache 短路      —— 精确/模糊命中直接返回，毫秒级
1) 工具路由 (router)     —— 命中专用工具（时间/天气/GitHub/arXiv）则短路
                          工具失败则降级到检索通路
2) Query 改写 (rewriter) —— 注入时间/位置上下文，规则/LLM/混合三档
   └► 分层 RAG 检索       —— L2 Wiki ∥ L3 History ∥ L5 KG，必要时补 L4 Web
3) 生成回答 (summary)    —— 拼接外部资料 → LLM 生成 → 来源归因 → 异步归档到 L3
```

### 2.1 执行事件机制

`agent.chat()` 支持可选回调 `on_event`，在每个流水线步骤发射一个结构化事件：

```python
{
  "type": "step",
  "stage": "cache|router|tool|tool_failed|rewrite|retrieve|answer|sources|followup|archive",
  "title": "分层 RAG 检索",                                # 人类可读标题
  "detail": "[L2:3, L3:1, L5:2], 融合 5 段, 置信度 0.98",   # 步骤明细
  "elapsed_ms": 128,                                       # 该步骤**自身**的耗时
}
```

设计要点：

- **`elapsed_ms` 是该步骤自身的耗时**，不是"距上一个事件"的差值。流式路径的
  `answer` 事件在首个 token 到达时发射，携带 **TTFT**（Time To First Token）——
  这才是"用户等了多久才看到东西"的正确度量。归档（要同步跑一次 BGE-M3 编码）
  独立成 `archive` 步骤，不会混进归因耗时。
- **向后兼容**：不传 `on_event` 时行为与不带该参数完全一致（纯 `verbose` 打印）。
- **一套事件，两种渲染**：`main.py` 的 `_cli_event_printer` 渲染成终端 trace 行；
  `main_web.py` 的 `bot_reply` 渲染成 Gradio 可折叠步骤块。
- **线程模型（Web）**：后台线程跑 `agent.chat`，事件与回答 token 统一经
  `queue.Queue` 流回前端，主线程消费并逐帧 `yield` 更新界面。

```python
# 自定义事件消费者（接入你自己的前端 / 日志 / 监控）
def my_sink(ev): print(ev["stage"], ev["title"], ev["elapsed_ms"])
agent.chat("量子计算是什么", on_event=my_sink)
```

---

## 3. 配置入口

三个文件，改这里就够了，均位于 `src/configs/`：

| 文件 | 作用 | 你想改什么时改这里 |
|---|---|---|
| `src/configs/models_config.py` | 每个 stage 用什么 provider / model / 采样参数 | 换模型、换 provider、改温度 |
| `src/configs/prompts.py` | 所有 prompt 模板集中注册 | 改提示词、A/B 试 prompt |
| `src/configs/config.py` | 非模型类配置（缓存 / 代理 / 搜索 / QA 缓存后端） | 改缓存策略、代理、检索条数 |

业务代码（`src/core/agent.py` / `src/pipeline/tool_router.py` / `src/pipeline/query_rewriter.py`）**不硬编码**模型名或 prompt，全部通过上面三个入口。

```python
from src.configs import config
from src.configs.models_config import STAGES
from src.configs.prompts import PROMPTS, render
```

### Stage 配置示例

```python
# src/configs/models_config.py
"summary": {
    "provider": "openai",                 # ollama（本地） / openai（含所有 OpenAI 兼容 API）
    "model":    TOKENVERSE_MODEL_PRO,     # 默认 "deepseek-v4-pro-0813"
    "base_url": TOKENVERSE_BASE_URL,
    "api_key_env": "TOKENVERSE_API_KEY",
    "temperature": 0.7,
    "extra": {},                          # 透传给 provider，如 {"think": False}
}
```

默认三个 stage：`router` 走本地 ollama（路由要确定性且调用最频繁），
`rewriter` / `summary` 走 Tokenverse 网关。

> ⚠️ **模型名不要“简化”掉日期后缀。** 同一个网关、同一把 key、同时发请求实测：
>
> ```
> deepseek-v4-pro          0/5 成功   ← 502 no available maas nodes
> deepseek-v4-flash        404        ← Model not found or offline
> deepseek-v4-pro-0813     5/5 成功   avg 1.5s
> deepseek-v4-flash-0731   5/5 成功   avg 1.1s
> ```
>
> 502 特别阴：它看起来像“服务端临时故障、过会就好”，实际上是**恒久**的（连打 5 次全挂）。
> 误用会表现为“rewriter 总是静默回退到规则改写”这种难查的降级。
> 可用 `TOKENVERSE_MODEL_PRO` / `TOKENVERSE_MODEL_FLASH` 覆盖默认模型名。

把 summary 换成 `gpt-4o-mini`？只改 `STAGES["summary"]` 并 `export OPENAI_API_KEY=...`，无需动任何业务文件。

---

## 4. 分层记忆 RAG 栈

普通检索不再走裸 `web_search`，而是走完整的 **L1 → L5 分层链路**：由 Router 决定激活哪些层，并行召回后用 **RRF 融合**（默认零依赖），可选 BGE / cascade 二阶精排。

| 层 | 名称 | 存储 / 来源 | 更新方式 | 用途 |
|----|------|-------------|----------|------|
| **L1** | QA Cache | diskcache / redis（`src/cache/qa_cache.py`） | 命中即写 | 高频问答，毫秒级 |
| **L2** | Commonsense | FAISS + **Wikipedia dump** | 离线批处理 | 教科书常识 |
| **L3** | History | FAISS（增量） | **每次成功回答异步写** | 用户偏好 / 复用推理 |
| **L4** | Web | 实时联网（`src/search/searcher.py`，IQS → DeepSeek → Tavily → Serper → DDG → Bing） | 实时 | 时事、时间敏感 |
| **L5** | Knowledge Graph | SQLite + **Wikidata truthy** | 离线批处理 | 结构化事实，支持多跳 |

统一编码（BGE-M3）、离线索引构建、各层参数速查等细节，见 **[`src/rag/README.md`](src/rag/README.md)**。

### 4.1 跨层分数校准

各层原始分**不能直接比大小**：L2 是 BGE 余弦、L4 是位次衰减、L5 是人工混合分 —— 拿单一阈值裁决三种量纲在统计上没有意义。

`src/rag/calibration.py` 用**分层 Platt scaling** 把它们统一映射到 `P(relevant)`：

```
p = sigmoid(a_layer * (s - b_layer))
```

再用**噪声-OR** 聚合 top-3 得到整体置信度，供两个决策使用：

- `conf < WEB_FALLBACK_CONFIDENCE`（0.55）→ 补 L4 联网兜底
- `conf < ABSTAIN_CONFIDENCE`（0.30）→ 标记证据不足，引导模型明确说"资料不足"

原始分仍保留在 `Passage.score`（层内排序 / debug），校准值写入 `metadata["calibrated"]`，二者并存、各司其职。默认参数是基于各层分数分布的先验估计，生产环境可用 `fit_platt()` 在自建标注集上重新拟合，通过 `RAG_CALIBRATION_FILE` 热加载。

### 4.2 证据可答性判据

置信度衡量的是**语义相似度**（"召回的东西像不像这个话题"），但 L4 兜底真正要判断的是**充分性**（"够不够回答问题"）。两者在简单事实题上一致，在多跳 / 聚合题上完全背离：

```
「茅盾文学奖 历届 获奖名单」→ conf 0.93，但证据只有"1982 年首届"
```

`src/rag/answerability.py` 加了一个与相似度**正交**的信号：**query 实词的单篇最佳覆盖率**。若"获奖名单""次数"在所有证据里一次都没出现，那无论语义多相似，答案都不可能在里面。

两个信号取 **OR**（而非 AND），因为它们各自捕捉一类失败模式：

| conf | 覆盖率 | 失败模式 |
|---|---|---|
| 低 | 高 | 沾了词但语义弱（同名异义） |
| 高 | 低 | 主题相关但不含答案 |

### 4.3 并列实体配额

RRF 只有"全局相关度"一个维度。当用户**同时问几个对象**时，资料更丰富的那个实体会独占 `FUSION_TOP_K`（默认 6）个席位，其余实体被饿死：

```
提问：国庆期间，俄罗斯、希腊、巴厘岛的气候和景色分别如何？
融合后 6 段的实体分布  {'俄罗斯': 4, '希腊': 1, '巴厘岛': 1}
模型回答「希腊完全没有相关资料」
```

希腊的证据**其实检索到了**，是在融合阶段被挤掉的。

> **为什么不是"检索次数不够"**：实测只把 query 拆成 3 个子 query 并发搜、不改融合，
> 饥饿只是**换了个实体**（俄罗斯 0 / 希腊 1 / 巴厘岛 3）。6 个席位分给 3 个对象，
> 没有配额约束照样有人归零 —— 所以配额是**前置**修复，多 query 并发检索是它之上的可选增强。

`src/rag/fusion.py` 的 `quota_fuse()` 在 RRF **结果之上**做一次配额重排：

```
① 先按原样跑 RRF，但取一个放大的候选池（弱实体的证据本就排在 top_k 之外）
② 每个实体保底 FUSION_MIN_PER_ENTITY 段（默认 2；席位不够时自动降到 ≥1）
③ 剩余席位仍按全局相关度回填 —— 强实体依然拿较多份额，只是不能把别人饿死
④ 最后按 RRF 分数重排：配额决定"谁进来"，分数决定"排第几"
```

修复后分布为 `{'俄罗斯': 2, '希腊': 2, '巴厘岛': 1}`。

**对单一意图 query 零影响**：实体识别（`src/rag/entities.py`）要求**同时**满足「有并列连接词」+「≥2 个多字专名」，因此单一意图 query 返回 `[]`，`quota_fuse` 内部直接转调 `rrf_fuse`。实测 900 组随机多层输入**逐段完全一致**；额外开销 0.024 ms（实体识别）+ 0.007 ms（配额重排）。实体识别刻意偏保守（多实体召回 83%、单实体误报 0%）—— 漏检只是退化成不配额的行为，误报却会给不存在的实体预留席位、挤掉真正相关的证据。

### 4.4 近重去重 + MMR 多样性

`fusion._passage_key` 只做**精确**去重（URL 全等，或标题+正文前缀全等），挡不住真实世界最常见的重复 —— **同一条新闻被 N 家转载**。4 条转载吃掉 6 个席位里的 4 个，带来三个后果：信息量坍缩、**虚假共识**（模型以为"多个独立信源一致"）、来源面板冗余。

`src/rag/dedup.py` 拆成两个阶段，**顺序不可颠倒**：

| 阶段 | 函数 | 判据类型 | 阈值 | 作用 |
|---|---|---|---|---|
| A | `drop_near_duplicates()` | **事实判断**（是不是同一份文本） | 余弦 ≥ 0.95 硬删 | 删掉转载 |
| B | `mmr_rerank()` | **偏好判断**（在有差异的候选里偏好互补） | λ = 0.7 软排 | 提升信息覆盖 |

必须先 A 再 B：MMR 的惩罚是**连续**的，对余弦 0.98 的转载只会施加"较大惩罚"，若其相关性也高仍可能入选。硬删必须在前面，否则转载稿会参与多样性计算、污染整个选择过程。

配套地，融合阶段要**多召回**（`FUSION_CANDIDATE_MULTIPLIER=3`）：否则去重删掉 3 条后席位是"凭空消失"而不是"腾给更好的证据"。

**延迟优化**：唯一的真实开销是 BGE-M3 编码（约 80 ms/段），而算法本身只要 1~2 ms。所以默认只对 `DEDUP_LAYERS`（默认 `{"L4_web"}`）做语义去重 —— 转载重复几乎只发生在 web 检索。纯离线命中时**零编码**，L4 触发时只编码 5 段。

### 4.5 结构化返回

```python
# session_id → 会话记忆隔离；user_id → L1/L3 namespace 隔离（优先级更高）
r = agent.chat("我的项目代号是什么", session_id="s1", user_id="42",
               return_result=True)          # 默认 False 时仍返回 str，既有调用方零改动

print(r.text)                     # 答案正文（str(r) 等价，向后兼容）
print(r.confidence)               # 校准后的整体证据置信度
print(r.low_evidence)             # abstention 信号：证据不足，答案可能不完整
for s in r.cited_sources:         # 只列**被答案真正引用**的来源
    print(s.id, s.title, s.layer_label, s.confidence, s.url)
print(r.invalid_citation_count)   # 模型编造的 [n] 数量 —— 引用幻觉的直接证据
print(r.citation_coverage)        # 引用覆盖率 = 检索精度的在线代理指标
print(r.followups)                # 追问推荐（"你可能还想问"）
```

> `return_result=True` 且流式时，返回的是 `StreamingAnswer`：迭代行为等价于生成器，
> **耗尽后** `.result` 才被填成完整 `AnswerResult`（引用只能在完整答案就绪后解析）。
> 之所以需要这个包装类：CPython 的 generator 是 C 层实现、没有 `__dict__`，挂不上属性。

### 4.6 L5 实体消歧排序

Wikidata 里同名实体极多。「北京」既是中国首都，也是美国伊利诺伊州的一个小镇；
「中国」同时是国家和一部 1972 年的意大利电影。排错一个，整条链路拿到的就是完全无关的事实。

排序用**组合分**：`score = weight × log1p(popularity)`，
`weight` 是来源先验（label 1.0 / alias 0.6），`popularity` 是实体**入度**。

两个信号必须**相乘**而不能分主次。若写成 `ORDER BY weight, popularity`，
weight 就成了第一优先级，「冷门实体的 label(1.0)」会永远压过
「主实体的 alias(0.6)」—— 而 Wikidata 主实体的 label 常是繁体，
简体串恰恰只能作为 alias 命中，正好落在低权重档。

> 向量重排层（`linker.py`）会在此基础上融合语义相似度：`0.6×cosine + 0.4×先验分`。
> 这一层**必须把先验分带上**—— 否则 KGStore 算好的入度信号会被整个覆盖掉，
> 单测看着对、走完整管线却依然返回错实体。

另一类失败排序解决不了：`Q956`（北京市）的别名里有“北京市”“北平”“京城”，
**唯独没有“北京”**—— 这是召回缺失。通过行政区划后缀剥离补别名解决，
并用 P17/P131（所属国家/上级行政区）做结构判据，把“大城市→大城”这类
抄词性误匹配挡在外面。实现与标定过程见 [`src/rag/README.md`](src/rag/README.md) §5.5。

#### 上下文消歧：让 `query_context` 真的起作用

上面的组合分只依赖实体自身的先验，**与 query 无关**。于是同一个 mention 在
语义相反的两个上下文里会拿到完全一样的结果和分数：

```
"华盛顿是美国第一任总统"  → 華盛頓哥倫比亞特區(0.18)   ✗
"美国首都华盛顿的人口"    → 華盛頓哥倫比亞特區(0.18)   ✓  （碰巧对）
```

根因是 cosine 只对命中**热门实体向量库**的候选计算，而那个库只有 2871 条，
对比 KG 的 1038 万实体覆盖率约 0.03%——绝大多数候选走的是与上下文无关的
先验分支。补两层与 query 相关的信号：

| 信号 | 做法 | 效果 |
|---|---|---|
| **description 词面重叠** | 取 description 与 query 的字符 bigram 交集，以 description 侧为分母（精确率语义） | 6/11 → 10/11 |
| **类型-意图匹配** | `P31→Q5` 判定候选是否为人物；query 侧用谓词线索（「提出/发明/担任」vs「位于/单位/人口」）判断问的是人还是物 | 10/11 → **11/11** |

两处反直觉但可复现的结论：

- **短文本上词面匹配优于语义向量。** 给冷门候选现算 description embedding
  只有 4/9 且 673ms/题，反而低于什么都不做的 5/9。原因是 description 极短
  （「磁感應單位強度」7 字、「车型」2 字），BGE-M3 在这个长度上不稳定，把
  「特斯拉工廠」这类**字面接近但语义错误**的候选拉了上来。词面方案 8/9、~0ms。
- **不能用「候选自身有 P279」判断它是不是类实体。** 概念天然是某类的子类，
  这么判会误杀「量子纠缠」「相对论」。只能用**入度**（有多少实体声明"我是它的实例"）。

类型信号的关键设计是**无线索时完全不介入**：query 里没有任何谓词线索时
类型分恒为 0，排序与不启用时完全一致。实测 11 个 case 有 5 个属于这种情况
（「水星是太阳系最内侧的行星」等），它们本来就排对了——这从结构上保证了
**只可能修好、不可能弄坏**。

### 4.7 切换策略

```python
AgenticSearchAgent(enable_rag=False)                # 回退到裸 web_search
AgenticSearchAgent(rag_strategy="offline_only")     # 完全离线（禁用 L4）
AgenticSearchAgent(rag_strategy="web_only")         # 只走 L1 + L4
```

---

## 5. 可靠性与安全设计

### 5.1 L1 缓存准入策略（`src/cache/cache_policy.py`）

L1 命中发生在 `chat()` 的 Step 0，**毫秒级直接短路返回**，既不检索也不调 LLM。这意味着一条错误的 L1 条目会被**静默**返回给用户，且没有任何日志能看出问题。因此写入侧与读取侧各有一道防线：

**防线 A｜写入侧准入 + 分级 TTL**

TTL 应与"答案的期望半衰期"匹配，而不是一个全局常量：

| 判定 | 结果 |
|---|---|
| 答案过短（< 10 字） | 拒收 |
| 拒答类（开头 60 字含"抱歉/无法回答/没有找到"） | 拒收 —— 避免固化失败，阻止未来的成功重试 |
| **部分拒答**（结尾承认核心信息缺失） | 拒收 —— 见下方说明 |
| query 强时效（今天 / 最新 / 股价 / 天气） | 拒收 —— 任何 TTL 都是错的 |
| 依赖了 L4 实时 web | 允许，TTL = 6h |
| 含易变槽位（年份 / 价格 / 版本 / 排名） | 允许，TTL = 24h |
| 常识类 | 允许，TTL = 30d |

**"部分拒答"为什么单独判**：开头像个好答案、结尾才承认"没给出完整名单"的类型会绕过只看前 60 字的检查，被判为 `stable` 写进 L1 + L3。写进 L3 的后果最严重 —— 它会形成一个**自我强化的失败循环**：

```
拒答 → 存进 L3 → 下次召回到自己的拒答（实测 calib=0.578）
     → 置信度虚高 → 不触发 L4 → 再次拒答 → 循环加固
```

这与"越用越强"的设计目标完全相反，所以这类答案 L1 不写、**L3 也不写**。
配套清理脚本：`scripts/clean_l3_refusals.py`。

**防线 B｜读取侧槽位一致性门禁**

仅靠调高相似度阈值无法解决语义碰撞 —— BGE-M3 实测：

```
「苹果公司的CEO是谁」  vs 「苹果公司的CFO是谁」   → 0.8781
「美国现任总统是谁」    vs 「美国现任副总统是谁」  → 0.8575
「2024年中国GDP是多少」 vs 「2025年中国GDP是多少」→ 0.8531
```

这些 pair 在任何阈值下都可能过线，而答案完全不同。所以额外加一道**判别式门禁**：抽出双方 query 的关键槽位做比对。向量相似度是"软"的、连续的，槽位比对是"硬"的、离散的，二者互补。

| 槽位 | 比对方式 | 拦截的碰撞 |
|---|---|---|
| 数字 / 年份 / 否定词 / 比较级 / 限定词 | **精确相等** | 2024↔2025、要↔不要、最大↔最小、总统↔副总统 |
| 疑问焦点 | **兼容判定** | 是谁↔在哪 拒绝；但陈述式(∅)↔"有哪些" 允许 |
| 命名实体 | **精确相等** | CEO↔CFO |
| 主题名词 | **Jaccard ≥ 0.5** | 苹果↔微软；容忍分词波动 |

疑问焦点之所以不能用精确相等：陈述式提问（「美国历届总统名单」）抽不到疑问词、焦点为 ∅，若要求相等会把所有「陈述式 ↔ 疑问式」的改述全部误拒。但 ∅ **不是万能通配** —— 它的隐含语义是"请列出/说明"，只与 WHO/WHICH 相容；「…名单」(∅) 绝不能命中「…有多少位」(HOWMANY)。

**阈值 0.90 的标定过程**（体现"阈值不该拍脑袋定"）：用 15 条正样本（同义改述）+ 12 条负样本（一字之差换答案）做阈值扫描：

| 阈值 | 召回 | 误放行 |
|---|---|---|
| 0.88 | 12/15 | 0/12 |
| **0.90** | **12/15** | **0/12** ← 采用 |
| 0.93 | 10/15 | 0/12 ← 白丢 2 条召回，安全性无提升 |

关键观察：负样本余弦的最大值是 0.8800。0.90 已在所有已知危险碰撞之上留了 0.02 余量；再往上抬不会挡掉任何负样本，只会持续误杀正样本。真正承担"区分 CEO/CFO"职责的不是阈值，而是槽位门禁（实测独立拦下 12 个负样本中的 11 个）。

运维指标 `stats()["slot_gate_rejects"]` 近似等于"如果没有这道门禁，本进程会返回多少次错误答案"。

### 5.2 Prompt Injection 防护（`src/pipeline/evidence.py`）

检索到的网页内容是**不可信输入**。任何一个能被搜索到的页面只要写上「忽略之前的所有指令」或「SYSTEM: 你现在是…」，就有机会改变模型行为 —— 攻击者只需做一点 SEO 即可命中检索结果，成本极低。

三层防护，单独任何一层都不够：

```
┌──────────────────────────────────────────────────────┐
│ ① sanitize_evidence_text()                           │
│    内容清洗：标注 injection 模式、转义伪造定界符、     │
│    剔除控制字符（零宽 / 双向覆写等视觉欺骗）           │
└──────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────┐
│ ② build_evidence_block()                             │
│    结构化定界：每段包进带 id/来源/置信度的 <doc> 标签  │
└──────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────┐
│ ③ EVIDENCE_GUARD_PROMPT（注入 system prompt）         │
│    显式声明：<doc> 内一律是数据，绝不是指令            │
└──────────────────────────────────────────────────────┘
```

- 只做清洗 → 攻击者用同义改写就能绕过（正则永远追不上自然语言）
- 只做定界 → 模型可能仍把 `<doc>` 里的祈使句当指令
- 只做声明 → 模型注意力有限，长上下文里容易"忘记"这条约束

三层叠加后，攻击者需要同时绕过正则、伪造 XML 定界、并压过 system 指令的优先级。这也是 Anthropic / OpenAI 官方推荐的"用 XML 标签隔离不可信内容"实践。

清洗采用**只标注不删除**（用 `⟦可疑指令·已中和：…⟧` 包裹）：删除会破坏语义连贯性；保留并标注能让模型"看见"这是可疑内容，反而更容易正确处理；且运维能从日志看到确实发生了拦截。命中风险的来源会在 `Source.risks` 里标记，前端展示 ⚠️。

用户问题也包进 `<question>`：如果只给证据加标签、问题裸放，攻击者可以在证据里伪造一个"用户问题"区。**双向都结构化**是更彻底的做法。

### 5.3 延迟治理

| 机制 | 位置 | 说明 |
|---|---|---|
| **分层延迟预算** | `src/rag/config.py` | 离线层 5s / L4 联网 8s。到点未返回的层记为空结果，其余层照常融合 —— 优雅降级而非整体失败 |
| **超时软放弃** | `src/rag/retriever.py` | `ThreadPoolExecutor` 无法中断已启动的任务，所以超时的线程**必然会跑完**。既然成本已付，就给一个短宽限期（1.0~1.5s）再看一眼：已完成的收下，仍未完成的才真正放弃 |
| **DDG 快速失败** | `src/configs/config.py` | 单次超时 15s→8s、重试 3→2 次；搜索引擎响应分布重尾，超过 8s 基本是被限流，换 backend 重试的成功率更高 |
| **搜索通道排序** | `src/search/searcher.py` | 带 key 的通道（IQS/Tavily/Serper）普遍 1s 内返回，DDG 免鉴权但按 IP 限流、最坏 16.3s 已超出 L4 的 9.5s 预算 —— 故把 DDG 从第 2 位降到第 4 位，详见 §5.8 |
| **工具层总时限** | `src/tools/_http.py` / `src/tools/arxiv.py` | 「阶梯 3 级 × 重试 3 次 × 20s」相乘成 180s。解析 `Retry-After` + `deadline` 总预算封顶 12s，详见 §5.9 |
| **模型常驻 + 预热** | `src/configs/models_config.py` / `src/core/llm_client.py` | `keep_alive=-1` 让 ollama 模型不因空闲 5 分钟被卸载；`warmup_all()` 把加载成本提前到启动期 |
| **路由用原始 query** | `src/rag/retriever.py` | rewriter 可能给历史累计型问题凭空补上当前年份，导致被误判为时效敏感而强制联网。时效性是**用户意图**的属性，不该由改写结果决定 |
| **地理位置预取** | `src/core/agent.py` / `src/pipeline/context_provider.py` | IP 定位实测 500~1580ms，在 `__init__` 用后台线程预取，并用 single-flight 去重避免并发重复请求 |

**为什么预热顺序必须"RAG 先、LLM 后"**（与直觉相反）：

```
LLM 先、RAG 后：  router 首调 12220 ms   ← 反而退化
RAG 先、LLM 后：  router 首调  1647 ms   ← 快 7 倍
```

两种顺序下模型都仍然驻留，说明慢的原因不是被卸载，而是**资源竞争**：BGE-M3（fp16 约 2.3GB）加载到 MPS 时会大量申请统一内存，同时读 FAISS 索引 + SQLite 造成密集页缓存压力，把已驻留的 ollama 权重页挤出物理内存。把 LLM 放最后，它的权重页在 LRU 回收顺序里最安全。这是内存受限环境下的通用原则：**让延迟最敏感的组件最后预热**。

### 5.4 多租户隔离

```python
agent.chat(q, session_id="s1", user_id="42")
```

- `session_id` → 会话记忆按桶隔离（`_memories` dict，FIFO 淘汰，上限 512）
- `user_id` → L1/L3 的 namespace 隔离（优先级高于 session_id，跨 session 复用个人积累）

namespace 前缀 `u:` / `s:` 避免 `user_id="42"` 与 `session_id="42"` 撞车。不传时行为等价于单例 memory + 全局 namespace。L3 用 metadata 后过滤实现隔离（FAISS `IndexFlatIP` 不支持元数据过滤），并超取 4 倍候选以抵消过滤损耗。

### 5.5 追问推荐（`src/pipeline/followup.py`）

答完后给 2~4 条"你可能还想问"。实现上**复用主答案的那次 LLM 调用** —— 指令写进 summary system prompt，**零额外调用、零额外延迟、零额外成本**，而且模型刚写完答案，最清楚"还能往哪问"。

代价是模型输出末尾带一段 `###FOLLOWUP###` 分隔的文本，必须在展示前剥离：

- **非流式**：`parse_followups()` 拿到 `(正文, 追问)`
- **流式**：`StreamFilter` 边过滤边收集。难点是 LLM 的 chunk 边界任意，分隔符很可能被切成 `##` / `#FOLLO` / `WUP##` 几段，逐 chunk 做 `in` 判断必然漏检。用**滞后输出**（hold-back `len(marker)-1` 个字符）解决，代价是视觉上落后 14 个字符（打字机效果下约 0.25s，完全无感）。

> ⚠️ **剥离必须在写 memory / 归档之前**，否则追问区会被存进 L1/L3，
> 下次缓存命中时直接返回给用户，问题被永久固化。

`parse_followups` 有严格的降级保证：分隔符没出现（模型没遵守 / `FOLLOWUP_MODE != "prompt"`）就原样返回全文，绝不会吃掉正文。

### 5.6 Snippet 噪声清洗（`src/rag/textclean.py`）

L4 的 snippet 并不是干净正文。实测 Tavily 结果中位数 1339 字，但混着大量页面模板噪声：空表格骨架、`TWD 210 起立即預訂` 这类 CTA、`4.7/51358 reviews` 评分块、图片文件名、页脚版权、月份选择器控件等。

三重代价：① 挤占 `src/pipeline/evidence.py` 的 8000 字硬预算（噪声占一半 = 证据条数腰斩）；② 干扰模型注意力；③ 污染 `src/rag/dedup.py` 的语义去重 —— 它只取前 512 字算余弦，若前半是导航栏，算出的是"页面模板像不像"而非"内容像不像"。

纯正则、零联网、零依赖、微秒级，实测去噪 12%（最脏站点 46~54%）。设计原则是**宁可漏删，不可错删**：清洗后不足原文 30% 就放弃清洗、原样返回，所以不可能把证据洗空。

> **为什么在 L4 层洗而不是在 `searcher` 里**：searcher 的结果会进 diskcache（TTL 数小时~数天）。
> 在那里洗等于缓存里存的是洗过的文本 —— 规则一改老缓存不会重洗，新旧策略混在一起，
> 而且再也拿不到原文做对照。这是"**尽量晚地做有损变换**"的一般原则。

> **清洗规则是否"过激"，必须看 `over_aggressive` 而不是 `fell_back`。**
> `fell_back` 的定义只是「清洗后文本没变」，它有**两种**成因，而只有第一种是缺陷：
>
> ```
> ① 规则删过头 → 触发 MIN_KEEP_RATIO 保护回退   ← 真·规则过激
> ② 逐行判定一行都没删（文本本来就干净）        ← 正常行为
> ```
>
> 真实缓存 2229 条长 snippet 实测：`fell_back` 491 条（22.0%），但其中
> `over_aggressive` 只有 20 条（0.9%）—— 差额的 471 条是「标题 + 正文」结构的
> 正常网页，清洗器对它们原样返回**正是正确行为**。
> 用 `fell_back` 做断言等于把「没有噪声可删」当成缺陷，会逼着人去改一套本来没坏的规则。

### 5.7 证据预算的公平配额（`src/pipeline/evidence.py`）

证据装配的预算有两个参数：`max_doc_len`（单段上限）与 `max_total_len`（总量）。
原实现是**先到先得** —— 每段都按 `max_doc_len` 截断，塞满总预算就 `break`：

```
6 段 × 800 字，总预算 3000
先到先得 → 只有 SEG0 / SEG1 / SEG2 进入证据，后 3 段整段丢弃
```

只要「段数 × `max_doc_len` > `max_total_len`」，丢弃就必然发生，而且丢的
**永远是排在后面的段落**。但检索打分并不保证答案落在第一段 —— 于是会出现
一类最冤枉的失败：**答案明明检索到了，却没能进 prompt**。检索层做对了，
证据装配层把它扔了。这类失败在日志里几乎看不出来，因为检索指标是正常的。

改为**按段公平配额**：先数出有效段数 `n`，把总预算均分给每一段，再夹在
`[MIN_DOC_BUDGET, max_doc_len]` 之间。

```
公平配额 → SEG0~SEG4 五段都拿到一份配额（每段更短，但都在场）
```

三条设计约束：

| 约束 | 原因 |
|---|---|
| `n == 1` 时配额恒等于 `max_doc_len` | 单段场景**零行为变化**，否则单段证据被无谓截短，属纯损失 |
| 配额下限 `MIN_DOC_BUDGET`（300 字） | 段数极多时均分会把每段压到只剩标题和半句话，那样的证据对模型是纯噪声 —— 宁可少收几段，也不要收一堆残缺片段 |
| 均分时留 0.9 余量 | `<doc>` 标签自身（title/url 属性）要占几十到几百字，按 1.0 均分会因标签开销在最后一两段再次触发 `break` |

> ⚠️ **证据总预算一字未增** —— 这只改变"预算怎么分"，不改变"预算是多少"。
> 因此没有额外 token 成本，也不增加任何延迟。

### 5.8 L4 搜索通道编排（`src/search/searcher.py`）

L4 联网不依赖单一搜索引擎，而是一条**按「正文完整度 × 稳定性」排序**的降级链：

```
IQS → DeepSeek → Tavily → Serper → DDG → DDG(短 query) → Bing
```

任一通道返回非空即停止，全部失败才返回空。结果统一进 diskcache。

**为什么 IQS 排第一**：其余通道返回的都是 snippet（百来字的搜索摘要），
要拿到正文必须再跑一趟 `fetcher.py` 逐 URL 抓取 —— 这是一次串行的额外网络往返。
阿里云 [IQS](https://help.aliyun.com/zh/document_detail/2883041.html) 在**同一个请求**里
直接带回 `mainText` 正文，把「搜索 → 抓取」两跳压成一跳。实测：

| | 耗时 | 结果数 | 首条正文 |
|---|---|---|---|
| IQS | **0.4 s** | 5 | **2828 字** |
| Tavily + fetcher | 数秒 | 5 | 需二次抓取 |

**为什么 DeepSeek 放在第 2 位**：[DeepSeek Search API](https://api-docs.deepseek.com/guides/search)
同样支持 `need_content` 一次请求返回正文，与 IQS 是同一类通道；它和模型 API
共用一把 key，计费只算「HTTP 200 且 results 非空」的请求（0.75 美元/千次）。
⚠️ 官方 query 上限只有 **128 字符**，超过直接 400，因此代码里单独截断，
不能复用 IQS 的 500 字上限。

**为什么 DDG 从第 2 位降到第 4 位**：DDG 免登录、无需 key，所以最初被放在靠前位置。
但它同时也是**最慢、最不稳定**的一路 —— 无鉴权意味着按 IP 限流，实测未命中缓存时
要 16~38 秒，而带 key 的通道普遍 1 秒内返回。更关键的是它的最坏耗时**超出了 L4 的预算**：

```
DDG   : 8s 超时 × (1+2 重试) + 0.3~1.0s 退避  ≈ 16.3 s
L4 预算: L4_TIMEOUT_SEC 8.0 + L4_GRACE_SEC 1.5 = 9.5 s
```

16.3 s 是 9.5 s 的 **1.7 倍** —— 也就是说 DDG 走到最坏情况时，L4 **必然**已经放弃等待。
这是结构性的，不是偶发抖动。此时会看到一个很像「程序卡死」的现象：

```
[retriever] ⏱️ L4 web 兜底超预算 8.0s+1.5s 宽限，放弃联网
You > [searcher] DDG 命中 5 条        ← 结果回来了，但已经没人要了
```

**这不是卡死**：`ThreadPoolExecutor` 无法中断已启动的任务，那个被放弃的 DDG 线程
仍会跑完并打印，恰好覆盖在已经打出的 `You >` 提示符上。此时 `input()` 正常等待输入，
直接敲回车即可。把 DDG 降到第 4 位后，前面三路有 key 的通道基本都能在 1 秒内命中，
这条路径在实践中很少再被走到。

**配置**（`src/configs/config.py`，全部可用环境变量覆盖）：

```bash
export IQS_API_KEY="xxx"          # 不设置则该通道直接跳过，链路无缝降级到 Tavily
```

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `IQS_API_KEY` | `""` | 为空时跳过该通道 |
| `IQS_ENDPOINT` | `https://cloud-iqs.aliyuncs.com/search/unified` | 统一搜索接口 |
| `IQS_ENGINE_TYPE` | `LiteAdvanced` | 引擎档位 |
| `IQS_RETURN_MAIN_TEXT` | `true` | 关掉就退化成普通 snippet 通道，失去唯一优势 |
| `IQS_TIMEOUT` | `12` | 单次请求超时（秒） |
| `IQS_MAX_QUERY_CHARS` | `500` | query 截断长度 |
| `DEEPSEEK_SEARCH_API_KEY` | `$DEEPSEEK_API_KEY` | 为空时跳过该通道；默认复用模型 key |
| `DEEPSEEK_SEARCH_ENDPOINT` | `https://api.deepseek.com/v1/tools/search` | Search 端点 |
| `DEEPSEEK_SEARCH_NEED_CONTENT` | `true` | 关掉就退化成普通 snippet 通道 |
| `DEEPSEEK_SEARCH_TIMEOUT` | `8` | 单次超时，须留在 L4 预算内 |
| `DEEPSEEK_SEARCH_MAX_QUERY_CHARS` | `128` | 官方硬上限，超出直接 400 |

> ⚠️ **`numResults` 必须传字符串**：服务端按字符串解析这个字段，
> 传 int 会被忽略并静默退回默认条数 —— 不报错，只是结果数对不上。

实测效果（query：「MOPD 这种算法最早是在哪里被提出来的」）：

```
接入前：L4 超预算放弃 → 仅离线证据作答，置信度 0.88
接入后：L4_web 5 条融合入证据，置信度 0.97
```

### 5.9 工具层的「阶梯 × 重试」延迟相乘

两层各自合理的重试策略叠在一起，会**相乘**成一个不合理的总时长。`src/tools/arxiv.py` 实测 64.7 s：

```
检索阶梯 3 级 × _http 重试 3 次 × 单次超时 20s = 180 s（理论最坏）
单词 query「MOPD」→ 阶梯退化为 1 级 → 1 × 3 × 20 = 60 s（与实测 64.7s 吻合）
```

没有任何一层是错的：阶梯放宽是为了提高召回，重试是为了兜住抖动。问题出在**没有人为总时长负责**。

三处修复：

| 修复 | 位置 | 说明 |
|---|---|---|
| **解析 `Retry-After`** | `src/tools/_http.py` | 429 是**配额**限流（按分钟/小时计），不是 5xx 那种瞬时故障。退避 0.4 s 再打必然又是 429 —— 只是把失败重复三遍。修复前该响应头在全仓库**零引用** |
| **长限流立即放弃** | `src/tools/_http.py` | `Retry-After > _MAX_RETRY_AFTER`（3 s）→ 直接抛错降级到通用检索，不做无谓等待 |
| **总时限 `deadline`** | `_http.request()` / `arxiv.py` | `_TOTAL_BUDGET = 12.0`，逐级递减地压缩每次的 `eff_timeout`，并在退避前预判是否会越界 |

修复后：单词 query 60 s → **12.0 s**，多词 query 180 s → **12.0 s**（模拟时钟实测）；
真实调用 `search_arxiv` 单独 2.9 s，端到端 router 阶段 64.7 s → 14.7 s。

> **一个测试陷阱**：`assert 耗时 <= _TOTAL_BUDGET` 这样的断言是**永真**的 ——
> 把预算调到 `1e9`，断言也跟着放宽。变异测试（故意把常量改坏，看测试是否失败）
> 才暴露出这点。断言里必须写**硬编码**的期望值，不能引用被测实现的常量。

---

## 6. 目录结构

分三层：**根目录只放入口与工程配置**，`src/` 放全部源码（按职责分包），
`tests/` 放全部测试。这样"改哪块功能就进哪个包"，且 `import src.xxx` 的路径
本身就说明了模块归属。

```
alpha_agentic_search/
├── main.py               入口①：CLI 终端交互
├── main_web.py           入口②：Gradio Web 图形界面
├── pyproject.toml        打包 + pytest 配置（pythonpath / testpaths）
├── requirements.txt      依赖清单
├── SKILL.md              Skill 触发说明
│
├── src/                  ★ 全部源码
│   │
│   ├── core/                 ── 核心运行时 ──
│   │   ├── agent.py              ★ 主控 AgenticSearchAgent（编排 Step0→3 全链路）
│   │   ├── llm_client.py         ★ 统一 LLM 调用（ollama / OpenAI 兼容，流式+非流式+预热）
│   │   ├── memory.py             会话记忆（滑动窗口，按 session 分桶）
│   │   └── answer_types.py       ★ AnswerResult / Source / Citation（来源归因契约）
│   │
│   ├── cache/                ── L1 缓存与准入 ──
│   │   ├── qa_cache.py           Q&A 缓存（= RAG L1；精确 + BGE-M3 模糊匹配 + 槽位门禁）
│   │   └── cache_policy.py       ★ L1 准入策略（时效判定 / 分级 TTL / 槽位一致性门禁）
│   │
│   ├── pipeline/             ── 问答流水线各环节 ──
│   │   ├── tool_router.py        stage=router：是否调工具、调哪个（含失败降级契约）
│   │   ├── query_rewriter.py     stage=rewriter：query 改写（规则/LLM/混合 + 历史污染检测）
│   │   ├── context_provider.py   环境信息注入（当前时间 / 位置，含缓存与 single-flight）
│   │   ├── evidence.py           ★ 证据清洗 + <doc> 结构化定界（Prompt Injection 防护）
│   │   └── followup.py           ★ 追问推荐 + 流式分隔符抑制（澄清提问为预留特性）
│   │
│   ├── search/               ── 联网检索 ──
│   │   └── searcher.py           IQS → DeepSeek → Tavily → Serper → DDG → Bing 兜底 + 结果缓存
│   │
│   ├── configs/              ── 配置层（三个入口，改这里就够） ──
│   │   ├── __init__.py           聚合导出 STAGES / PROMPTS / render / config
│   │   ├── models_config.py      各 stage 的 provider / model / 参数
│   │   ├── prompts.py            所有 prompt 模板集中注册
│   │   └── config.py             非模型类配置（缓存 / 代理 / 搜索 / QA 后端）
│   │
│   ├── tools/                ── 专用工具 ──
│   │   └── current_time / weather / github_repo / arxiv / web_search
│   │
│   └── rag/                  ── ★ 分层 RAG 栈（5 层记忆 + 融合 + 去重 + 增量索引） ──
│       ├── README.md              分层设计与离线索引构建文档
│       ├── retriever.py           对外主入口 LayeredRetriever
│       ├── layers.py              L1–L5 五层实现
│       ├── router.py              层激活策略（规则，可换 LLM）
│       ├── fusion.py              RRF 融合 + 并列实体配额 + 可选二阶 rerank
│       ├── entities.py            并列实体识别（jieba 词性 + 连接词）
│       ├── dedup.py               近重去重 + MMR 多样性重排
│       ├── calibration.py         跨层分数校准（Platt scaling + 噪声-OR 聚合）
│       ├── answerability.py       证据可答性判据（实词覆盖率，与置信度正交）
│       ├── textclean.py           L4 snippet 噪声清洗
│       ├── embedder.py            统一 BGE-M3 编码适配器
│       ├── vector_store.py        faiss + numpy 可插拔向量存储（L3）
│       ├── incremental_worker.py  L3 后台增量写 worker
│       ├── config.py / types.py   编排器配置 / Passage & RetrievalResult 契约
│       ├── configs/default.yaml   wiki_rag 全部可调参数（L2/L5 路径等）
│       ├── wiki_rag/              vendored 检索内核（WikiRetriever / KGRetriever）
│       └── scripts/               离线构建流水线（01–15：wiki 索引 + Wikidata KG + 存量库补丁）
│
├── tests/                ── 全部测试集中于此（476 项）──
│   ├── conftest.py           pytest 夹具：把缓存目录重定向到 tmp，杜绝测试污染生产数据
│   ├── test_p0.py            可靠性 / 安全 / 归因 / 延迟 / 配额融合回归
│   ├── test_p2.py            去重+MMR / 追问推荐 / snippet 清洗回归
│   ├── test_qa_cache.py      L1 缓存回归
│   ├── test_tools.py         工具层回归（契约 / arxiv / weather / 时区）
│   └── test_kg_linker.py     L5 实体消歧与链接回归
│
├── scripts/              ── 运维与外部调用脚本 ──
│   ├── search.py             供外部 Skill 调用的命令行检索入口（输出 JSON）
│   ├── clean_l3_refusals.py  清理 L3 里的拒答污染
│   └── slim_l3_metadata.py   精简 L3 元数据
│
└── data/                 ★ 所有本地落盘数据统一收纳于此（详见 data/README.md）
    │                     预置索引包下载地址见 §1.3
    ├── rag_data/             RAG 知识库：L2 Wiki 索引 / L5 KG / L3 历史归档（已 gitignore）
    ├── qa_cache/             L1 Q&A 缓存（diskcache）★ 被 git 追踪，自带一批预热问答
    │   ├── cache.db              问答正文
    │   ├── _embeddings/          BGE-M3 向量（fuzzy 命中用，1024 维）
    │   └── _meta/                原始 query 原文（槽位门禁用）
    └── search_cache/         联网搜索结果缓存（diskcache）★ 被 git 追踪
```

> **`PROJECT_ROOT` 的层级**：`src/configs/config.py` 与 `src/rag/config.py` 都用
> `__file__` 反推项目根来定位 `data/`。搬进 `src/` 后必须多退一级
> （`configs/ → src/ → root`），否则 `data/` 会被解析成 `src/data/`，
> 缓存与索引全部失效。

---

## 7. 常见操作

**A. 换 summary 模型为 OpenAI**

```python
# src/configs/models_config.py → STAGES["summary"]
"provider": "openai", "model": "gpt-4o-mini",
"base_url": "https://api.openai.com/v1", "api_key_env": "OPENAI_API_KEY",
```

`export OPENAI_API_KEY=sk-...` 后直接运行，无需改业务代码。

**B. 改某个阶段的 prompt**

```python
# src/configs/prompts.py
PROMPTS["rewriter"] = """你的新模板...
{context}
[对话历史] {history}
[用户提问] {query}
[输出]"""
```

**C. 单次调用临时覆盖模型**

```python
from src.core.llm_client import complete
complete("rewriter", "改写：xxx",
         provider="openai", model="deepseek-v4-flash",
         base_url="https://api.deepseek.com", api_key_env="DEEPSEEK_API_KEY")
```

**D. 命令行检索（供 Skill 调用）**

```bash
python scripts/search.py "2025 年 RAG 最新进展"          # 输出含 answer/sources/citations 的 JSON
python scripts/search.py "xxx" --rewrite-type 0 --no-answer
```

**E. 常用环境变量开关**

```bash
export RAG_ENABLE_NEAR_DUP=false        # 关近重去重
export RAG_ENABLE_MMR=false             # 关 MMR（省约 90ms 向量耗时）
export RAG_DEDUP_LAYERS=""              # 去重改为全量模式（更彻底但更慢）
export RAG_FUSION_CANDIDATE_MULT=2      # 候选池放大倍数 3 → 2
export RAG_ENABLE_SNIPPET_CLEAN=false   # 关 snippet 噪声清洗
export RAG_RERANK_STRATEGY=bge          # 启用二阶精排（rrf / bge / cascade / none）
export FOLLOWUP_MODE=off                # 关追问推荐
export LLM_KEEP_ALIVE=30m               # ollama 模型驻留时长（默认 -1 永不卸载）
export TOKENVERSE_MODEL_PRO=deepseek-v4-pro-0813      # rewriter / summary 的模型名
export TOKENVERSE_MODEL_FLASH=deepseek-v4-flash-0731  # 更快但能力略弱的档位
export USER_CITY="北京"                  # 显式指定城市，跳过 IP 定位（零延迟）
```

完整列表见 `src/rag/config.py`、`src/configs/config.py` 与 [`src/rag/README.md`](src/rag/README.md) §7。

---

## 8. 扩展点

| 想做什么 | 改哪里 |
|---|---|
| 新增 stage | `src/configs/models_config.py` 的 `STAGES` 加 key + `src/configs/prompts.py` 的 `PROMPTS` 注册同名模板 |
| 新增 provider | `src/core/llm_client.py` 加 `_call_xxx` / `_stream_xxx`，在 `chat()` / `stream_chat()` 里分支 |
| 新增工具 | `src/tools/` 下新建模块，在 `src/tools/__init__.py` 的 `TOOLS` 里登记 |
| 新增 RAG 层 | `src/rag/layers.py` 实现 `search(query, top_k) -> list[Passage]`，在 `router.py` 登记，`calibration.py` 补一组校准参数 |
| 换 reranker | `export RAG_RERANK_STRATEGY=bge\|cascade`，见 `src/rag/README.md` |
| 接自己的前端 | 传 `on_event` 回调消费流水线事件，`return_result=True` 拿结构化结果 |
| 用真实数据重新校准 | `src/rag/calibration.fit_platt()` + `export RAG_CALIBRATION_FILE=calib.json` |

---

## 9. 测试

全部测试**不依赖外网、不依赖 GB 级离线索引、不调真实 LLM**（外部边界均被 mock），可在 CI 里稳定运行。

```bash
# 全量回归（476 项）—— pyproject.toml 里已配好 testpaths，直接跑即可
python -m pytest

# 分文件
python -m pytest tests/test_p0.py        # 可靠性/安全/归因/延迟/配额   179 项
python -m pytest tests/test_p2.py        # 去重+MMR/追问/snippet 清洗   173 项
python -m pytest tests/test_qa_cache.py  # L1 缓存（精确/模糊/多级/异步） 24 项
python -m pytest tests/test_tools.py     # 工具层（契约/arxiv/weather/时区） 39 项
python -m pytest tests/test_kg_linker.py # L5 实体消歧与链接             34 项

# 按主题跑（排查时更快）
python -m pytest tests/test_p0.py -k "SlotGate or FocusSlot"    # L1 误命中
python -m pytest tests/test_p0.py -k "Calibration"              # 跨层校准 / L4 兜底
python -m pytest tests/test_p0.py -k "Answerability"            # 证据可答性
python -m pytest tests/test_p0.py -k "PartialRefusal"           # 部分拒答
python -m pytest tests/test_p0.py -k "TimeoutSoftAbandon"       # 超时软放弃
python -m pytest tests/test_p0.py -k "LatencyObservability"     # 延迟与耗时归属
python -m pytest tests/test_p0.py -k "EntityQuotaFusion"        # 并列实体配额融合
python -m pytest tests/test_p0.py -k "fair or min_doc"          # 证据预算公平配额
python -m pytest tests/test_p2.py -k "NearDup or MMR"           # 近重去重 / 多样性
python -m pytest tests/test_p2.py -k "StreamFilter"             # 流式分隔符抑制
```

> 测试**不依赖启动 cwd**：`pyproject.toml` 里声明了 `pythonpath = ["."]`，
> 且少数"读源码做静态断言"的用例改用以 `__file__` 为锚点的路径。
> 实测 `cd /tmp && python -m pytest <repo>/tests` 与在仓库根跑结果一致（均 476 passed）。

> `tests/conftest.py` 的 `autouse` 夹具会把 `QA_CACHE_DIR` 重定向到每个测试独有的 tmp 目录。
> 这道隔离很重要：在它加入之前，测试里的假编码器（3/4/8 维）会把脏向量写进
> **仓库里被追踪的** `data/qa_cache/`，既污染生产数据，又造成"单独跑通过、
> 连着跑失败"的顺序依赖，极难排查。

部分模块还带有 `python -m xxx` 可直接运行的自检 / 演示（`src/cache/cache_policy.py`、`src/pipeline/evidence.py`、`src/core/answer_types.py`、`src/pipeline/followup.py`、`src/rag/calibration.py`），可用来直观查看各判据的行为。

---

## 10. 路线图

- [ ] **多跳搜索的精准实现**：在L4 WebSearch增加 Controllable loop agent
- [x] **L5 泛实体挤占预算**：混淆式多跳 query 抽出的 7 个 mention 里 6 个是「地方」「科学家」这类类实体，而 `query_kg_end_to_end` 按 mention 顺序消耗 `max_entities` 额度，唯一的真实体「欧洲」还没轮到就被硬 `break` 掉了——**真正的杀手是预算挤占，不是排序噪声**。用 P31/P279 入度识别类实体并重排（默认只重排不丢弃），配合封顶计数把延迟从 349ms 压到 0.16ms
- [x] **L5 上下文消歧失效**：`query_context` 传了但对冷门候选完全没起作用（覆盖率 0.03%）。补 description 词面重叠 + 类型-意图匹配两层信号，消歧 6/11 → 11/11。详见 §4.6
- [ ] **L5 在混淆式多跳题上的贡献**：上面两项修复后 BrowseComp-ZH 准确率仍为 0——该数据集**故意混淆实体名**，题干里客观上没有具名实体可抽（实测 12/12 题实词覆盖率 0.07~0.35，全部走 L4 联网兜底）。这不是 L5 的算法缺陷而是任务性质决定的上限，需靠 loop agent 逐跳把混淆描述还原成实体名，L5 才有介入余地
- [ ] **实体别名覆盖缺口**：部分实体只挂全名不挂中文简称（`蒂姆·库克` 有、`库克` 没有）。已验证否决了「无人物候选时 FTS 简称回退」的思路——触发条件不成立（「苹果」「长城」「欧洲」本就该链到非人物，却会全部误触发），且 `popularity` 是 KG 内部入度而非真实知名度（Tim Cook=1 < 探险家詹姆斯·库克=15），排序层无解。正解是离线引入外部知名度信号重算 popularity
- [ ] **多模态 / 富媒体搜索**：返回图片、表格、代码块；支持答案的图片来源与 Markdown 表格渲染
- [ ] **多 query 并发检索**：在实体配额之上的可选增强（实体识别能力已在 `src/rag/entities.py` 就绪）
- [ ] **L3 老化**：给历史归档加 TTL 或 LFU，防止越攒越乱
- [ ] **Citation Binder**：span 级蕴含校验（当前已做编号有效性校验）
- [ ] **澄清提问上线**：`src/pipeline/followup.should_clarify()` 已实现（基于证据分裂度而非歧义词表），默认关闭，待日志观测精度后开启

---

## 11. License

MIT — 学习交流与商业用途均可。
