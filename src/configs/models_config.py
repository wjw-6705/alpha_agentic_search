# configs/models_config.py
"""各阶段（router / rewriter / summary）的模型与采样参数，集中配置。

每个 stage 是一个 dict：
  provider     : "ollama" | "openai"（后者泛指所有 OpenAI 兼容 API）
  model        : 模型名
  base_url     : endpoint；ollama 用本地 host
  api_key_env  : 从哪个环境变量读 key（ollama 留空）
  temperature  : 采样温度
  extra        : 透传给 provider 的额外参数，如 {"think": False}

改这一个文件即可换模型 / 换 provider / 改采样参数。

ollama 需要「常驻 + 预热」两件套，缺一不可：
  * 常驻：`keep_alive=-1`，把模型加载变成启动期一次性成本。默认 "5m"
    会在空闲 5 分钟后卸载，用户思考一会儿再提问就要重付一次冷加载。
  * 预热：启动时打一次 dummy 请求（见 `llm_client.warmup_stage`），
    把冷加载提前到用户输入之前。
  实测冷启动 5129ms vs 已驻留 ~580ms，差约 9 倍。
  只预热不常驻 → 5 分钟后打回原形；只常驻不预热 → 首条问题仍要等。
"""
from __future__ import annotations

import os
from typing import Any


# ---------- 共用 endpoint / key 配置 ----------
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

# ollama 模型驻留时长："-1" 永不卸载（推荐）｜"30m" 内存紧张时的折中｜"5m" ollama 默认值。
# ⚠️ 只对 provider="ollama" 生效；远端服务由服务方管理驻留，传这个参数会被拒。
OLLAMA_KEEP_ALIVE: str = os.getenv("LLM_KEEP_ALIVE", "-1")

# 单次 LLM 请求的超时上限（秒）。这不是调优参数，是**故障隔离**参数。
LLM_TIMEOUT_SEC: float = float(os.getenv("LLM_TIMEOUT_SEC", "90"))
LLM_STREAM_TIMEOUT_SEC: float = float(os.getenv("LLM_STREAM_TIMEOUT_SEC", "180"))

# 单次请求的重试次数（仅 openai 兼容 provider）。
# ⚠️ 重试与超时是**乘法关系**：SDK 默认 max_retries=2 意味着最坏 3×timeout，
# 会把 90s 超时变成 270s，等于废掉一半。取 1 保留一次机会兜住偶发网络抖动
# （实测遇到过 APIConnectionError），同时把最坏耗时限制在 2×timeout。
LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "1"))

OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_API_KEY_ENV: str = "OPENAI_API_KEY"

TOKENVERSE_BASE_URL: str = os.getenv("TOKENVERSE_BASE_URL", "https://tokenverse.corp.kuaishou.com/v1")
TOKENVERSE_API_KEY_ENV: str = "TOKENVERSE_API_KEY"

# ⚠️ 不要把这两个名字“简化”成 deepseek-v4-pro / deepseek-v4-flash。
TOKENVERSE_MODEL_PRO: str = os.getenv("TOKENVERSE_MODEL_PRO", "deepseek-v4-pro-0813")
TOKENVERSE_MODEL_FLASH: str = os.getenv("TOKENVERSE_MODEL_FLASH", "deepseek-v4-flash-0731")

# ---------- 中科大模型网关（OpenAI 兼容）----------
# 实测（同一道证据题，3518 字 prompt）：关思维链后 3.4~4.7s；
# 不关则 6.6s 且额外吐 reasoning_content。
USTC_BASE_URL: str = os.getenv("USTC_BASE_URL", "https://api.llm.ustc.edu.cn/v1")
USTC_API_KEY_ENV: str = "USTC_API_KEY"
USTC_MODEL: str = os.getenv("USTC_MODEL", "deepseek-flash")

# 关思维链（DeepSeek 官方 API 与 USTC 网关都认这个字段）。
# ⚠️ deepseek-flash 默认 effort=high，会把 reasoning 算进 max_tokens：
#     max_tokens=200 时实测 finish_reason=length、推理 200 tok、正文 0 字，
#     正是 override_stage 文档里那个"评测全空答案"的坑。故默认关掉。
_NO_THINK: dict[str, Any] = {"extra_body": {"thinking": {"type": "disabled"}}}

# ---------- DeepSeek 官方 API ----------
# 2026-11-23 起改用这里：比网关快（实测 20+ tok/s），且 max_tokens 走标准 OpenAI 参数。
# 2026-12-07：模型切到 DeepSeek-V4.1-Flash。官方 /models 当前只提供
# deepseek-flash（1048k 上下文）与 deepseek-v4-pro，旧的 deepseek-chat 已不在列表。
DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_API_KEY_ENV: str = "DEEPSEEK_API_KEY"
DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")


# key = stage 名称：router（工具路由）/ rewriter（Query 改写）/ summary（最终回答）。
# 新增阶段直接加 key，业务里用 get_stage_config("xxx") 读取。
#
# router 刻意留在本地 ollama，不跟着切网关：它只做一次极短的分类判断，
# 而远端推理模型再短的任务也要走一遍思维链。实测中位延迟：
#     ollama qwen3:4b       663ms
#     tokenverse v4-pro    6023ms   ← 慢 9 倍
STAGES: dict[str, dict[str, Any]] = {
    # router / rewriter 原本在本地 ollama（作者实测 663ms），但那是在 GPU 上且
    # 模型常驻的前提下。本机实测：router 3.7s、rewriter 6.4~17.2s，因为
    # 4B 模型在 4GB 显存上会和 BGE-M3 抢显存、被挤到 CPU。
    # 改走网关后两者各约 1~2s，且释放显存给嵌入模型。
    # 想回本地：把 provider/base_url/api_key_env 换回 ollama / OLLAMA_HOST / ""，
    # 并把 extra 改成 {"think": False}。
    # 2026-11-23 起：三个 stage 全部走 DeepSeek 官方 API。
    # 换本地 ollama：provider="ollama" / base_url=OLLAMA_HOST / api_key_env="" /
    # extra={"think": False}，model 改 qwen3:4b-instruct-2507-q8_0。
    "router": {
        "provider": "openai",
        "model": DEEPSEEK_MODEL,
        "base_url": DEEPSEEK_BASE_URL,
        "api_key_env": DEEPSEEK_API_KEY_ENV,
        "temperature": 0.0,           # 路由要确定性
        "extra": _NO_THINK,
    },

    "rewriter": {
        "provider": "openai",
        "model": DEEPSEEK_MODEL,
        "base_url": DEEPSEEK_BASE_URL,
        "api_key_env": DEEPSEEK_API_KEY_ENV,
        "temperature": 0.3,
        "extra": _NO_THINK,
    },

    # "rewriter": {
    #     "provider": "openai",
    #     "model": TOKENVERSE_MODEL_PRO,
    #     "base_url": TOKENVERSE_BASE_URL,
    #     "api_key_env": TOKENVERSE_API_KEY_ENV,
    #     "temperature": 0.2,
    #     "extra": {},
    # },

    # 中科大模型网关（OpenAI 兼容）。实测 deepseek-flash 关思维链后 ~2.4s，
    # 本地 ollama 同样任务 ~150s（含嵌入），差距主要在生成侧。
    # 换成本地：把下面四项改成 provider="ollama" / model="qwen3:4b-..." /
    # base_url=OLLAMA_HOST / api_key_env="" / extra={"think": False}。
    "summary": {
        "provider": "openai",
        "model": "glm-4.6",
        "base_url": "https://open.bigmodel.cn/api/paas/v4/",
        "api_key_env": "ZHIPU_API_KEY",
        # 评测对比要求可复现：temperature=0 消除同一证据下答案的随机翻转
        # （实测 baseline 两次跑分别 10%/30%，噪声淹没方法差异）。
        "temperature": 0.0,
        # 关掉思维链。与 router/rewriter 的 {"think": False} 是同一个意图，
        # 只是远端网关用 `extra_body.thinking` 表达（`think` 是 ollama 私有
        # 字段，会被 llm_client 的黑名单剔除，对远端无效）。
        "extra": {"extra_body": {"thinking": {"type": "disabled"}}},
    },
}

# ---------- 可选：切回远端网关（需要 API Key）----------
# 取消注释并把上面的 "summary" 整段注释掉即可：
#
#     "summary": {
#         "provider": "openai",
#         "model": TOKENVERSE_MODEL_PRO,
#         "base_url": TOKENVERSE_BASE_URL,
#         "api_key_env": TOKENVERSE_API_KEY_ENV,
#         "temperature": 0.7,
#         "extra": {"extra_body": {"thinking": {"type": "disabled"}}},
#     },
#
# DeepSeek 官方（需 export DEEPSEEK_API_KEY=sk-xxx）：
#     "provider": "openai", "model": "deepseek-flash",
#     "base_url": "https://api.deepseek.com/v1", "api_key_env": "DEEPSEEK_API_KEY",
#     "temperature": 0.7, "extra": _NO_THINK


# ---------- 工具函数 ----------
def get_stage_config(stage: str) -> dict[str, Any]:
    """读取某个 stage 的配置；缺失则报错。"""
    if stage not in STAGES:
        raise KeyError(
            f"未配置的 stage: {stage}。可选: {list(STAGES.keys())}。"
            f"请在 configs.models_config.STAGES 中新增。"
        )
    # 返回浅拷贝，避免外部误改全局配置
    return dict(STAGES[stage])


def override_stage(stage: str, **kwargs: Any) -> None:
    """运行期临时覆盖某个 stage 的字段（一般用于调试/单测）。

    ⚠️ `extra` 做**深合并**，不能整体替换。这是实测踩出来的坑，
    症状极具欺骗性：

        override_stage("summary", extra={"max_tokens": 600})   # 评测想限长
        → 浅 update 把整个 extra 换掉，配置里的
          {"extra_body": {"thinking": {"type": "disabled"}}} 被静默抹除
        → 推理模式恢复 → 600 token 全被思维链吃光
        → finish_reason="length"、推理 600 tok、**正文 0 字**

    实测复现（3902 字 prompt，6 段证据 + BCZ 长题干）：
        max_tokens=600 保留推理    finish=length  推理600  正文  0字 ❌
        max_tokens=600 + 关推理    finish=stop    推理  0  正文510字 ✅
    后果是整轮评测 59/60 空答案、准确率 0%，而日志里既无异常也无超时 ——
    看起来就像"模型答不出来"，极易被误读成模型能力问题。

    深合并只针对 `extra`：其余字段（model/temperature/provider…）都是
    标量，整体替换才是调用方想要的语义。
    """
    if stage not in STAGES:
        STAGES[stage] = {}
    kw = dict(kwargs)
    if "extra" in kw:
        merged = dict(STAGES[stage].get("extra") or {})
        merged.update(kw.pop("extra") or {})
        STAGES[stage]["extra"] = merged
    STAGES[stage].update(kw)


def list_stages() -> list[str]:
    return list(STAGES.keys())


def local_stages() -> list[str]:
    """列出跑在**本地 ollama** 上的 stage（即需要预热的那些）。

    远端服务的模型常驻由服务方保证，客户端预热只会白花一次 token。
    """
    return [s for s, cfg in STAGES.items() if cfg.get("provider") == "ollama"]
