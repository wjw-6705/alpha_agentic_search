# docs —— 项目文档与交付物

本目录收录课程项目（面向复杂问题求解的多跳 Web 搜索智能体）的全部非代码交付物，
与代码同仓管理，便于评审与追溯。

## 目录结构

| 目录 | 内容 |
|---|---|
| design/ | 总体设计文档、多跳检索内核实现说明 |
| evaluation/ | 基线复现与三臂对照测评、与组内周报的口径对比 |
| prototype/ | 三栏静态稿 index.html、trace 回放页 replay.html、演示数据 demo_trace.json |
| reports/ | 周报 11.10 / 11.22 / 12.07（docx + pdf） |
| proposal/ | 开题报告（docx + pdf）与开题报告-代码对照 |

## 快速入口

1. **看效果**：浏览器打开 prototype/replay.html（单文件、零依赖），可播放每一跳；
   也可把任意 trace JSON 拖入页面替换数据。
2. **看设计**：design/总体设计文档.md（分层架构、trace 契约、前端信息架构）。
3. **看数据**：evaluation/基线复现与三臂对照测评.md（232 题、双判分口径）。
4. **看进展**：reports/ 下最新一期周报。

## 复现

        python scripts/export_trace.py "问题" -o 前端原型/demo_trace.json
        python scripts/multihop_demo.py "问题" --max-hops 3
        python -m evals.run_multihop_eval --dataset both --limit 116 --arms baseline,multihop

评测明细写入 evals/out/（体积较大，已在 .gitignore 中忽略）。

## 约定

- 文档用 Markdown；周报与开题报告保留 docx 与 pdf 双份；
- 前端原型不依赖后端，保证评审环境零安装；
- 密钥一律只放本地 本地密钥.cmd，绝不入库。
