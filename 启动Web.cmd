@echo off
chcp 65001 >nul
cd /d %~dp0
if exist "本地密钥.cmd" call "本地密钥.cmd"
rem Ollama 没起就拉起来（模型跑在 GPU 上，冷启动约 10s）
curl -s --max-time 2 http://127.0.0.1:11434/api/tags >nul 2>&1 || start "" /min "E:\ollama\ollama.exe" serve
set PYTHONPATH=%~dp0
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set RAG_EMBED_MODEL=E:\USTC-Engineering-practice\models\bge-m3
set LLM_TIMEOUT_SEC=600
set LLM_STREAM_TIMEOUT_SEC=900
.venv\Scripts\python.exe main_web.py --port 8080
pause
