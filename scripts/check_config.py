# -*- coding: utf-8 -*-
"""配置自检：读取本地密钥文件后，打印哪些已就绪、哪些还缺。"""
import os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

secret_file = os.path.join(ROOT, "本地密钥.cmd")
if os.path.exists(secret_file):
    for line in open(secret_file, encoding="utf-8", errors="ignore"):
        m = re.match(r"\s*set\s+([A-Z_]+)=(\S+)", line, re.I)
        if m and not os.environ.get(m.group(1)):
            os.environ[m.group(1)] = m.group(2)

from src.configs import config as C
from src.configs import models_config as M

def status(v):
    return "✅ 已配置" if v else "⚠️  未配置"

s = M.STAGES["summary"]
rows = [
    ("Tavily（L4 联网）", status(C.TAVILY_API_KEY), "免费额度 1000 次/月"),
    ("Serper（备选）", status(C.SERPER_API_KEY), "可不配"),
    ("IQS（备选）", status(C.IQS_API_KEY), "快手内部，不用"),
    ("GitHub Token", status(C.GITHUB_TOKEN), "可选"),
    ("summary 网关", s["provider"], s.get("base_url", "")),
    ("summary 模型", s["model"], "可用 deepseek-flash / deepseek-v4-pro"),
    ("DEEPSEEK Key", status(os.getenv("DEEPSEEK_API_KEY")), "三个 stage 共用"),
    ("router/rewriter", M.STAGES["router"]["provider"] + " / " + M.STAGES["router"]["model"], "同一 Key"),
    ("QA 缓存后端", C.QA_CACHE_BACKEND, "diskcache 已安装"),
    ("RAG 数据", os.environ.get("RAG_DATA_DIR") or "data/rag_data", "14GB 索引"),
    ("嵌入模型", os.environ.get("RAG_EMBED_MODEL") or "BAAI/bge-m3", "本地 2.2GB"),
]
w = max(len(r[0]) for r in rows)
for name, val, note in rows:
    print(f"{name.ljust(w)}  {str(val):<42} {note}")
