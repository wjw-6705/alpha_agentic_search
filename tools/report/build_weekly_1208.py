# -*- coding: utf-8 -*-
"""周报 12.08 版：基于 232 题（GAIA 全量 + BCZ 116）严格口径结果重写。"""
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

OUT = Path(r"E:\USTC-Engineering-practice\多跳Web搜索智能体系统-周报12.08.docx")

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.top_margin = Cm(2.5); sec.bottom_margin = Cm(2.3)
sec.left_margin = Cm(2.6); sec.right_margin = Cm(2.4)


def set_font(run, name="宋体", size=12, bold=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def para(text, *, size=12, bold=False, name="宋体", align=None,
         first_indent=True, space_before=0, space_after=6, line=22):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = Pt(line)
    if first_indent:
        pf.first_line_indent = Pt(size * 2)
    set_font(p.add_run(text), name, size, bold)
    return p


def h1(text):
    return para(text, size=14, bold=True, name="黑体", first_indent=False,
                space_before=10, space_after=6)


def h2(text):
    return para(text, size=12, bold=True, name="黑体", first_indent=False,
                space_before=6, space_after=4)


def caption(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    set_font(p.add_run(text), "宋体", 10.5, True)


def table(headers, rows, widths, size=9.5):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(p.add_run(h), "宋体", size, True)
    trPr = t.rows[0]._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader"); el.set(qn("w:val"), "true"); trPr.append(el)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            set_font(p.add_run(str(v)), "宋体", size, False)
    for r_ in t.rows:
        for i, w in enumerate(widths):
            r_.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def figure(path, width_cm, cap):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(cap)


def footer_page_number():
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r"); t = OxmlElement("w:t"); t.text = "1"
    r.append(t); fld.append(r); p._p.append(fld)


footer_page_number()

# ---------------- 标题 ----------------
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(2)
set_font(p.add_run("面向复杂问题求解的多跳 Web 搜索智能体系统"), "黑体", 18, True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(2)
set_font(p.add_run("设计与实现"), "黑体", 18, True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(12)
set_font(p.add_run("吴佳炜 SA26225347　蔡伟 SA26225036　武少飞 SA26225357"), "宋体", 10.5, False)

# ---------------- 一 ----------------
h1("一、本期在进度计划中的位置")
para("本期（第 15—16 周）按开题报告表 3 的安排，2026.11—2026.12 的工作阶段是“总体设计；前端线框与 trace "
     "回放数据源”，2026.12—2027.01 进入“问题分解与循环控制器实现”。上期（11.22）把这两项"
     "都只推进到方案与线框层面：trace 契约还在“字段设计中”，循环控制只有停止判据的设计意图，"
     "没有代码。")
para("本期把这两项全部落地为可运行的东西：设计文档、trace 回放页、多跳内核三份交付物均已"
     "跑通，并对多跳内核做了 232 题（GAIA 全量 116 题 + BrowseComp-ZH 116 题）的严格口径对照"
     "测评。")
para("与上期的关系需要说明。上期的结论是“增益与难度负相关，需要在停止判据与实体锚定上做"
     "改造”。本期按这个方向实现之后，232 题上没有观察到显著收益；但也不是上期担心的“净损失”。"
     "准确定位是：准确率中性，成本显著更高。相关数据见第四节。")

# ---------------- 二 ----------------
h1("二、总体设计与前端落地")
h2("2.1 改动边界")
para("在基线之上，改动只落在编排层。检索与记忆层（L1—L5）、基础设施层完全未动；基线原有的"
     "三处短路——L1 缓存命中直接返回、专用工具路由直接作答、可答性判定后触发 L4 兜底——全部"
     "保留。多跳循环只在“确实需要多步检索”的问题上生效，且默认关闭。")
para("这条边界保证改造后的系统与 baseline 仍能在同一套脚本下逐题对比。一旦改动侵入检索层，"
     "逐题配对分析就不再成立——本期 232 题的配对结论正是建立在这一前提上。")

h2("2.2 trace 事件契约")
para("前端与后端约定单一数据源，直接复用基线 on_event 的四个字段，再扩三层信息（表 1）。"
     "扩展字段刻意保持扁平，使评测导出的逐题 JSON 可直接回放，不需要二次转换。")
caption("表 1　trace-v1 字段定义")
table(
    ["层级", "字段", "说明"],
    [
        ["meta", "question / model / provider / created_at", "题目与模型标识，判断可比性"],
        ["meta", "total_ms / confidence / low_evidence", "端到端耗时与证据信号"],
        ["steps", "stage / title / detail / elapsed_ms", "与 on_event 同构，渲染时间轴"],
        ["multihop", "stop_reason / llm_calls / sub_questions", "停止原因、调用次数、分解结果"],
        ["multihop.hops", "index / query / passages / new_passages / elapsed_ms", "每跳查询与新增证据数"],
        ["sources", "title / url / layer / score / cited", "来源列表，cited 用于高亮"],
    ],
    widths=[3.0, 6.4, 6.6],
)

h2("2.3 回放页与三栏线框")
para("界面采用三栏结构：左侧步骤时间轴回答“系统走了哪几步”，中间检索过程回答“每一跳查了"
     "什么、新增了什么”，右侧证据面板回答“依据是什么”。中间栏在播放结束后才显示最终答案，"
     "模拟真实检索节奏。")
para("页面为单文件、零依赖、零后端：双击即可打开，演示环境不需要安装任何东西；支持拖入任意 "
     "trace JSON 替换数据，URL 加 #end 可直接看终态。三项交互（跳次展开、引用与来源联动、"
     "证据高亮）均已实现（图 1）。回放数据由 scripts/export_trace.py 从真实运行导出，"
     "不需要手工构造。")

IMG = Path(r"E:\USTC-Engineering-practice\_build\replay_final.png")
if IMG.exists():
    pic_p = doc.add_paragraph()
    pic_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic_p.paragraph_format.space_before = Pt(8)
    pic_p.paragraph_format.space_after = Pt(2)
    pic_p.add_run().add_picture(str(IMG), width=Cm(15.2))
    caption("图 1　trace 回放页（真实运行数据：2 跳、11 条来源、35.2 秒；绿框为被答案引用的来源）")

# ---------------- 三 ----------------
h1("三、问题分解与循环控制器实现")
h2("3.1 分解器")
para("分解器一次 LLM 调用，把复杂问题拆成 2~4 个有先后依赖的子问题；判为单跳则返回空列表。"
     "解析失败一律返回空列表而不是抛异常——多跳是增强功能，不能因为它挂掉而拖垮主链路。")

h2("3.2 停止判据：从“原问题覆盖”改为“子问题覆盖”")
para("第一版直接复用仓库现成的可答性判定，对原问题做关键词覆盖率检查。实测当场失败：")
para("问题：2026 年诺贝尔物理学奖得主所在大学的所在城市人口是多少。分解得到 4 个子问题，"
     "但首跳结束后就被判定为“证据充分”，4 个子问题一个都没有执行。原因是原问题里的“大学”"
     "“人口”等词在首跳网页里偶然出现，覆盖率越过阈值。整体覆盖率无法表达“哪一步还没查到”。")
para("改为逐个检查子问题的覆盖率：第一个未被覆盖的子问题作为下一跳查询，全部覆盖才停止。"
     "同一道题随即变成 2 跳、证据从 6 段增加到 12 段。全部停止原因见表 2。")
caption("表 2　停止判据与触发场景")
table(
    ["stop_reason", "含义", "设计意图"],
    [
        ["subs_covered", "所有子问题均已被证据覆盖", "正常收敛"],
        ["sufficient", "无子问题时原问题覆盖率达标", "简单题不误触发"],
        ["no_new_evidence", "某一跳新增段落为 0", "防 planner 原地打转"],
        ["duplicate_query", "下一跳查询与已执行重复", "防无效循环"],
        ["max_hops / budget", "跳数或时间预算用尽", "硬上限，非软提示"],
        ["retrieve_error / no_query", "检索异常或无可用查询", "降级为已有证据作答"],
    ],
    widths=[3.6, 7.0, 5.4],
)

figure(Path(r"E:\USTC-Engineering-practice\_build\fig_flow.png"), 15.4,
       "图 2　多跳检索内核流程（分解 → 首跳 → 循环判定 → 合并 → 作答）")

h2("3.3 预算、降级与可观测")
para("循环控制同时受跳数（默认 3，含首跳）、整轮时间预算（默认 120 秒）与 LLM 调用预算约束，"
     "任一超限立即收手。分解失败、planner 失败、某一跳检索异常，全部退化为“用已有证据作答”。"
     "每跳记录查询、命中段数、新增段数、耗时与停止原因，直接构成 trace 的 multihop 节点。")

h2("3.4 可运行性验证")
para("简单题（量子计算是什么）分解返回空，1 跳 2.1 秒结束，零额外 LLM 调用，证明不会误触发；"
     "复杂题（诺奖得主所在城市人口）2 跳 20 秒、证据 6 段增至 12 段；困难题（非遗绘画形式）"
     "2 跳 35 秒、11 条来源，答案正确。232 题批量运行中 0 次超时、0 次崩溃。")

# ---------------- 四 ----------------
h1("四、严格判分协议与 232 题对照测评")
h2("4.1 为什么必须统一口径")
para("仓库原有判分是“全文包含匹配”：标准答案出现在答案任意位置即算对。它的作者在注释里写明"
     "这是有意为之，因为 summary 输出的是带引用标注的自然语言段落，没有短答案字段可判。但这套"
     "口径对多跳存在系统性偏袒：多跳合并更多证据、回答更长，更容易在推理正文里“顺带提到”正确"
     "答案。上期数据已经显示，宽松口径给 suggest3 带来的虚高（3 题）多于 baseline（2 题）。")
para("本期按组内协议实现了 FINAL_ANSWER 严格判分（实现于 evals/scoring.py），只作用于评测侧：在 summary 系统提示词后追加"
     "一行格式要求，判分只读该行；缺失则回退末 200 字并记为格式失败；拒答一律判错。生产提示词"
     "未改动，前端与引用解析不受影响。")

h2("4.2 232 题结果")
para("GAIA 取全量文本题 116 题，BrowseComp-ZH 随机抽 116 题，baseline 与 multihop 逐题配对，"
     "0 次超时。格式有效率为 baseline 220/232（94.8%）、multihop 208/232（89.7%），未达标的"
     "多为 max_tokens 截断。逐题明细与两条臂的完整记录见 evals/out/strict_232.json。")
caption("表 3　232 题双口径对照")
table(
    ["判分口径", "baseline", "multihop", "差值", "逐题变化"],
    [
        ["legacy 宽松", "65/232，28.0%", "69/232，29.7%", "+1.7pp", "修 11，坏 7"],
        ["FINAL_ANSWER 严格", "44/232，19.0%", "48/232，20.7%", "+1.7pp", "修 12，坏 8"],
    ],
    widths=[4.2, 3.6, 3.6, 2.2, 2.4],
)
para("两种口径这次给出了同一个方向：multihop 略高 1.7 个百分点、净修复 4 题。这与 50 题那轮的"
     "“严格口径 −1 题”方向相反，说明 50 题的结果本身不稳定，不能作为结论依据。")
figure(Path(r"E:\USTC-Engineering-practice\_build\fig_bars.png"), 12.4,
       "图 3　宽松与严格口径下的准确率对比（232 题，配对测评）")

caption("表 4　分数据集与分难度（严格口径）")
table(
    ["切分", "baseline", "multihop", "差值"],
    [
        ["总体", "44/232，19.0%", "48/232，20.7%", "+1.7pp"],
        ["GAIA", "30/116，25.9%", "33/116，28.4%", "+2.6pp"],
        ["BrowseComp-ZH", "14/116，12.1%", "15/116，12.9%", "+0.9pp"],
        ["GAIA L1", "15/39，38%", "17/39，44%", "+5pp"],
        ["GAIA L2", "25/60，42%", "23/60，38%", "−3pp"],
        ["GAIA L3", "4/17，24%", "4/17，24%", "0"],
    ],
    widths=[4.6, 4.2, 4.2, 3.0],
)

h2("4.3 差异是否显著")
para("严格口径下 232 题的 95% 置信区间分别为 baseline 14.4%—24.5%、multihop 16.0%—26.4%，"
     "半宽约 ±5 个百分点，两者大面积重叠。逐题配对的分歧是 12 对 8，McNemar 精确检验 p = 0.50。"
     "也就是说：观测到的 4 题差异完全可能是随机波动，既不能证明多跳更好，也不能证明它更差。")
para("要在这个量级上得到显著结论，代价极高：以当前 19% 的基线水平，检出 3 个百分点的差异"
     "需要约 2800 题/臂，检出 2 个百分点需要约 6300 题/臂。按每题 13~19 秒计算，后者的机器"
     "时间在 20 小时以上。这是本期不再盲目扩样的直接原因。")

h2("4.4 成本结构")
caption("表 5　耗时与调用成本（232 题）")
table(
    ["指标", "baseline", "multihop", "变化"],
    [
        ["中位耗时", "12.5 s", "16.5 s", "+33%"],
        ["平均耗时", "12.7 s", "19.3 s", "+52%"],
        ["P90 耗时", "16.0 s", "35.9 s", "+125%"],
        ["最差耗时", "21.2 s", "48.7 s", "+130%"],
        ["LLM 调用/题", "1.00", "1.95", "+95%"],
        ["检索跳数/题", "1.00", "1.86", "+86%"],
    ],
    widths=[4.2, 3.8, 3.8, 4.2],
)
para("准确率是统计上不可分辨的 +1.7pp，成本却是精确可测的：P90 翻倍还多，最差耗时逼近 49 秒，"
     "距开题报告提出的“复杂问题不超过 60 秒”只剩 11 秒余量。按组内两条决策判据——修好数与"
     "弄坏数接近（12 对 8）、看 P90 而非中位数——结论是：不满足“默认开启”的门槛。")

h2("4.5 结论")
para("（1）准确率维度：中性。232 题上 +1.7pp、p = 0.50，不能主张收益，也不能主张损失。"
     "此前两个“多跳更差”的说法（50 题 −1 题、10 题 +20 个百分点）均已被更大样本推翻。")
para("（2）成本维度：明确更高。P90 +125%、最差 +130%、LLM 调用翻倍，这是精确测量，不受样本"
     "量限制，足以支撑“不设为默认”的决策。")
para("（3）与组内结论的关系：组员在 GAIA 116 题与严格 30 题上得到“loop 无收益”，本期在 232 "
     "题上得到“loop 无显著收益、但成本更高”。三者方向一致，区别只在样本量带来的措辞强度。")
para("（4）机制层面仍有改进空间：12 修复对 8 退化说明多跳确实改变了部分题的结果，只是净效应"
     "被成本与噪声掩盖。方向应是提高每一跳的“信噪比”，而不是增加跳数。")

# ---------------- 五 ----------------
h1("五、改进点清单")
para("阶段成果要求的“改进点清单”整理如表 6。“本期状态”如实标注：两项已完成，其余为下期计划。")
caption("表 6　改进点清单")
table(
    ["编号", "改进点", "依据", "本期状态", "计划"],
    [
        ["I-1", "跳间证据筛选：每跳先过相关性阈值再合并", "4.5（4）修 12 坏 8", "未实现", "2027.01"],
        ["I-2", "分解结果实体校验：子问题须含原问题实体", "3.2 分解偏差", "未实现", "2027.01"],
        ["I-3", "FINAL_ANSWER 纳入常规评测流程", "4.1 口径偏袒", "已实现", "已完成"],
        ["I-4", "trace 契约与回放页", "2.2、2.3", "已实现", "已完成"],
        ["I-5", "退化个案归因：8 例退化逐题定位", "4.5（4）", "方案", "2027.01"],
        ["I-6", "评测策略调整：分层抽样替代盲目扩样", "4.3 需 2800 题", "方案", "2027.01"],
    ],
    widths=[1.4, 5.6, 3.8, 2.6, 2.6],
)

# ---------------- 六 ----------------
h1("六、下期计划（12.09—12.22）")
para("（1）逐题定位 8 例退化。重点看它们是否属于“12 段证据稀释了 6 段里的关键信息”，还是"
     "“子问题把检索带偏”。前者对应 I-1，后者对应 I-2，修法完全不同，必须先分清。")
para("（2）实现证据筛选（I-1）。每跳结果先按与子问题的相关性过滤，只合并超过阈值的片段，"
     "把合并后的证据总量控制在 8 段以内。")
para("（3）实现分解校验（I-2）。用规则检查子问题是否包含原问题的关键实体与限定词，不满足则"
     "退回单跳，减少无效跳。")
para("（4）评测策略调整（I-6）。放弃“盲目扩到上千题”的路线，改为分层抽样：在 GAIA L2/L3 与 "
     "BrowseComp-ZH 上各抽高强度子集，用配对修复率而非总体准确率作为主指标。")
para("（5）前端接入实时事件流。当前回放页读导出 JSON，下期改为订阅 SSE，演示可边跑边看。")

# ---------------- 七 ----------------
h1("七、存在问题与风险")
para("（1）准确率结论的强度受限于样本与数据本身。232 题把置信区间压到约 ±5 个百分点，但仍"
     "不足以分辨 2 个百分点的差异；要分辨则需数千题，成本不现实。本期因此把决策依据放在成本"
     "维度，而非继续堆样本。")
para("（2）格式有效率存在差距。multihop 89.7% 低于 baseline 94.8%，原因是多跳答得更长、更容易"
     "被 max_tokens 截断。这会让严格口径轻微不利于多跳，下期需给多跳单独放宽输出上限或加截断"
     "重试。")
para("（3）延迟余量收窄。多跳最差耗时 48.7 秒，距“复杂问题不超过 60 秒”只剩 11 秒；若放宽跳数"
     "或证据量，很容易越界，预算必须维持硬上限。")
para("（4）分解质量是上限瓶颈。分解器只做一次调用、没有结果校验，一旦子问题拆偏，后续所有跳"
     "都会围绕错误方向检索，且系统无法自知。这是下期 I-2 要解决的核心问题。")
para("（5）判分口径切换使历史数据不可直接比。上期的 116 题与 30 题结果使用 legacy 与早期严格"
     "口径，与本期的 FINAL_ANSWER 严格口径不同，只能看方向。后续统一以本期口径为准，并在报告"
     "中同时保留 legacy 一列供追溯。")

# ---------------- 八、附录 ----------------
h1("八、附录：本期交付物与复现方式")
para("本期新增或改动的文件汇总如表 7。“作用”一栏同时说明了它在链路中的位置，便于评审对照"
     "进度表的阶段成果逐项核验。")
caption("表 7　本期交付物清单")
table(
    ["编号", "文件", "作用"],
    [
        ["D-1", "总体设计文档.md", "分层架构、trace 契约、前端信息架构"],
        ["D-2", "前端原型/replay.html", "可交互回放页（单文件、零依赖）"],
        ["D-3", "前端原型/demo_trace.json", "演示数据：2 跳、11 条来源的真实轨迹"],
        ["D-4", "scripts/export_trace.py", "把一次问答导出为 trace-v1 JSON"],
        ["D-5", "src/pipeline/decomposer.py", "问题分解器（2~4 个依赖子问题）"],
        ["D-6", "src/pipeline/multihop.py", "循环控制器（跳数/预算/停止判据）"],
        ["D-7", "evals/scoring.py", "FINAL_ANSWER 严格判分（仅评测侧）"],
        ["D-8", "evals/out/strict_232.json", "232 题 × 2 臂的逐题明细"],
        ["D-9", "scripts/multihop_demo.py", "单题多跳演示（打印每跳）"],
    ],
    widths=[1.6, 6.0, 8.4],
)
para("三条复现命令如下（Windows，环境变量见本地密钥文件）：")
para("导出一题轨迹：python scripts/export_trace.py \"问题\" -o 前端原型/demo_trace.json",
     size=10.5, first_indent=False, line=18)
para("单跑多跳链路：python scripts/multihop_demo.py \"问题\" --max-hops 3",
     size=10.5, first_indent=False, line=18)
para("重跑对照测评：python -m evals.run_multihop_eval --dataset both --limit 116 --arms "
     "baseline,multihop --max-tokens 450 --llm-timeout 150",
     size=10.5, first_indent=False, line=18)
para("需要说明的是，回放页与评测脚本读的都是同一种 trace 结构：前者用于人工检查单题过程，"
     "后者用于批量统计。同一份契约支撑两种用途，避免了展示与统计各维护一套数据的问题。")

doc.save(str(OUT))
print("saved", OUT.name, OUT.stat().st_size)
