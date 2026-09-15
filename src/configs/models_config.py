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
#
# 实测 summary 阶段曾单次卡 444s（长题干 + 6 段网页证据）。此前两个
# provider 都没传 timeout，而 openai SDK 默认 600s、ollama 不限 —— 交互式
# 问答的可接受上限是十几秒量级，10 分钟才失败的请求在用户放弃前根本不会
# 触发，等于没有超时。
#
# 定值依据：LLM 延迟由**输出**长度主导，与输入长度几乎无关
#     prompt≈200 字 → 3.8s ｜ ≈2000 字 → 1.9s ｜ ≈6000 字 → 1.7s
# 正常回答 3~30s、联网证据多时可到 60s，取 90s 留约 3 倍余量。
# 流式逐 token 返回、首字很快且卡死风险低，故另设更宽的上限。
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
# 同一网关、同一把 key 并发实测：
#     deepseek-v4-pro          0/5 成功  ← 502 no available maas nodes
#     deepseek-v4-flash        404      ← Model not found or offline
#     deepseek-v4-pro-0813     5/5 成功  avg 1.5s
#     deepseek-v4-flash-0731   5/5 成功  avg 1.1s
# 不带日期的别名要么不存在（404），要么没挂后端节点（502）。502 特别阴：
# 看着像临时故障，实为恒久（连打 5 次全挂），误用会表现为“rewriter 总是
# 静默回退到规则改写”这种难查的降级。
TOKENVERSE_MODEL_PRO: str = os.getenv("TOKENVERSE_MODEL_PRO", "deepseek-v4-pro-0813")
TOKENVERSE_MODEL_FLASH: str = os.getenv("TOKENVERSE_MODEL_FLASH", "deepseek-v4-flash-0731")


# key = stage 名称：router（工具路由）/ rewriter（Query 改写）/ summary（最终回答）。
# 新增阶段直接加 key，业务里用 get_stage_config("xxx") 读取。
#
# router 刻意留在本地 ollama，不跟着切网关：它只做一次极短的分类判断，
# 而远端推理模型再短的任务也要走一遍思维链。实测中位延迟：
#     ollama qwen3:4b       663ms
#     tokenverse v4-pro    6023ms   ← 慢 9 倍
STAGES: dict[str, dict[str, Any]] = {
    "router": {
        "provider": "ollama",
        "model": "qwen3:4b-instruct-2507-q8_0",
        "base_url": OLLAMA_HOST,
        "api_key_env": "",
        "temperature": 0.0,           # 路由要确定性
        "extra": {"think": False},
    },

    "rewriter": {
        "provider": "ollama",
        "model": "qwen3:4b-instruct-2507-q8_0",
        "base_url": OLLAMA_HOST,
        "api_key_env": "",
        "temperature": 0.3,           # 路由要确定性
        "extra": {"think": False},
    },

    # "rewriter": {
    #     "provider": "openai",
    #     "model": TOKENVERSE_MODEL_PRO,
    #     "base_url": TOKENVERSE_BASE_URL,
    #     "api_key_env": TOKENVERSE_API_KEY_ENV,
    #     "temperature": 0.2,
    #     "extra": {},
    # },

    "summary": {
        "provider": "openai",
        "model": TOKENVERSE_MODEL_PRO,
        "base_url": TOKENVERSE_BASE_URL,
        "api_key_env": TOKENVERSE_API_KEY_ENV,
        "temperature": 0.7,
        # 关掉思维链。与 router/rewriter 的 {"think": False} 是同一个意图，
        # 只是远端网关用 `extra_body.thinking` 表达（`think` 是 ollama 私有
        # 字段，会被 llm_client 的黑名单剔除，对远端无效）。
        #
        # 为什么该关：deepseek-v4-pro 是推理模型，**推理 token 占输出的
        # 89~91%**（实测 76tok 里 69 是推理），而用户可见答案只有 7~15tok。
        # summary 干的是"从证据里摘出答案"，不是解数学题，这段思维链几乎
        # 是纯开销 —— 它全部落在 TTFT 里，而 TTFT 占 answer 的 86~93%。
        #
        # 标定数据（40 次调用 × 2 组，20 题含多跳/算术/冲突辨析/拒答）：
        #     基线              正确 40/40  中位 3.11s  p90 9.90s  推理tok 70
        #     thinking=disabled 正确 40/40  中位 1.68s  p90 3.34s  推理tok  0
        # 中位快 1.85 倍、p90 快 2.96 倍，**正确率零损失**。
        #
        # 为什么关掉推理却不掉分：模型把推导写进了可见答案
        # （"1911 − 1867 = 44"、"360 ÷ 90 = 4"）。思维链没有消失，只是从
        # 隐藏 token 变成用户能看到的步骤 —— 对 RAG 场景反而更可核查。
        #
        # 另测过的两个档位（同 20 题全对，但提速有限，故不采用）：
        #     reasoning_effort=minimal  中位 1.91s  推理tok 40
        #     reasoning_effort=low      中位 2.34s  推理tok 31
        #
        # 关于换成 TOKENVERSE_MODEL_FLASH：**测过，不换**。
        # 60 题 BCZ 配对 A/B（两臂都关推理，只换模型）：
        #     pro    10/60 = 16.7%   中位 9449ms  p90 13515ms
        #     flash   8/60 = 13.3%   中位 8898ms  p90 12055ms
        #     不一致对仅 2 个，且**方向全部不利于 flash**（pro 独对 2、
        #     flash 独对 0）；McNemar p=0.50 —— 这是"样本量不足以检验"，
        #     不是"已证明等价"。
        # 收益也小：中位只快 838ms（9.4%），远低于纯 LLM 探针上的 17~25%
        # （管线里 answer 只占一部分，模型提速被摊薄了）。
        # 差异的性质比数字更清楚 —— 看 pro 独对的两题（证据都不足，
        # cov 0.30/0.35）：
        #     BCZ-085 pro 用参数知识补出"伍佰=吴俊霖"，flash 直接弃答
        #     BCZ-148 pro 答对"稻城亚丁"，flash 答错到日本
        # 即 pro 的优势在**证据不足时的参数知识兜底**，而这恰是本数据集
        # 最常见的情形（cov 中位仅 ~0.2）。弃答率 pro 55% > flash 47%，
        # 也印证 flash 更敢答、但敢答的那部分答错了。
        # 结论：省 0.8s 换"证据不足时更容易答错"，不划算。
        "extra": {"extra_body": {"thinking": {"type": "disabled"}}},
    },
}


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
