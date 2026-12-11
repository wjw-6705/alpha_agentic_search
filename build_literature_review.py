from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


OUTPUT = "/Users/caiwei/work/alpha_agentic_search/Agentic_Search_Literature_Review.docx"


def set_run_font(run, size=11, bold=False, italic=False):
    run.font.name = "Hiragino Sans GB"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), "Hiragino Sans GB")
    rfonts.set(qn("w:hAnsi"), "Hiragino Sans GB")
    rfonts.set(qn("w:eastAsia"), "Hiragino Sans GB")


def add_paragraph(doc, text, style="Body", first_line_indent=True):
    word_style = "Normal" if style in {"Body", "Reference", "Caption"} else style
    p = doc.add_paragraph(style=word_style)
    run = p.add_run(text)
    if style in {"Body", "Reference"}:
        set_run_font(run, 10.5)
    elif style == "Heading 1":
        set_run_font(run, 14, bold=True)
    elif style == "Heading 2":
        set_run_font(run, 12, bold=True)
    elif style == "Title":
        set_run_font(run, 18, bold=True)
    else:
        set_run_font(run, 10.5)

    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if style == "Body" else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0 if style == "Body" else 8)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.25
    if style == "Body" and first_line_indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    if style == "Reference":
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.1
    return p


def set_cell_text(cell, text, bold=False, size=9, align=WD_ALIGN_PARAGRAPH.LEFT):
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.1
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold)


def shade_cell(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def set_table_borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:color"), "D9D9D9")
        borders.append(element)
    tblPr.append(borders)


def configure_doc(doc):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.95)
    section.right_margin = Inches(0.95)

    normal = doc.styles["Normal"]
    normal.font.name = "Hiragino Sans GB"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Hiragino Sans GB")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Hiragino Sans GB")
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Hiragino Sans GB")
    normal.font.size = Pt(10.5)


def build():
    doc = Document()
    configure_doc(doc)

    title = add_paragraph(doc, "Agentic Search 文献综述", style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(6)
    subtitle = add_paragraph(doc, "从自适应检索增强生成到多跳推理、规划与经验复用", style="Subtitle")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(16)

    add_paragraph(doc, "摘要", style="Heading 1")
    add_paragraph(
        doc,
        "Agentic search 指语言模型或大型推理模型在完成复杂问题的过程中，自主判断何时需要外部知识、生成或改写检索请求、选择检索与阅读策略、整合多源证据，并依据反馈继续规划的搜索范式。本文围绕 16 篇论文构建文献脉络，将相关研究划分为自适应检索、多跳证据链检索、查询澄清与生成校准、规划型多智能体架构，以及推理链中的搜索与经验记忆五条主线。综述表明，该领域的研究重心已经从静态的 retrieve-then-read 转向“推理、检索、证据评估与行动”的闭环控制：早期工作主要解决何时检索与如何过滤证据，后续工作进一步处理多跳依赖、查询改写、链级监督和规划执行；最新工作则将搜索嵌入大型推理模型的长推理过程，并尝试把历史成功轨迹抽象为可复用 workflow。文章最后从鲁棒性、证据效用、评价体系、成本与泛化五个角度讨论开放问题，认为 agentic search 的关键不再是简单接入搜索工具，而是建立可验证、可复盘和可迁移的知识行动机制。",
    )
    add_paragraph(doc, "关键词：agentic search；检索增强生成；多跳问答；自适应检索；大型推理模型；智能体记忆", style="Body", first_line_indent=False)

    add_paragraph(doc, "1 引言", style="Heading 1")
    add_paragraph(
        doc,
        "检索增强生成（Retrieval-Augmented Generation, RAG）通过外部语料缓解语言模型知识过期、参数知识不足与幻觉问题，但传统 RAG 通常在生成前执行一次检索，检索时机、查询形式和证据数量都由固定流水线决定。对于长文本生成、模糊问题、比较型问题和多跳事实推理，用户原始查询往往不能直接暴露全部信息需求；第一跳检索结果也可能改变第二跳应查什么。检索不仅是补充上下文的动作，而成为推理过程中的状态转移操作。因此，agentic search 的核心问题可以概括为：模型如何在外部知识行动与内部推理之间进行可控、可验证和可复用的调度。",
    )
    add_paragraph(
        doc,
        "本文不按论文最初列举顺序逐篇罗列，而是按照技术逻辑重构文献顺序。第 2 节给出分析框架；第 3 节讨论自适应 RAG 中的检索触发与证据价值评估；第 4 节聚焦多跳检索的证据链建模；第 5 节分析查询澄清、生成校准与算子路由；第 6 节讨论 Search-o1 与 Agent Workflow Memory 所代表的 agentic 推理与经验复用方向；第 7 节进行比较与总结；第 8 节指出未来研究问题。",
    )

    add_paragraph(doc, "2 分析框架与文献范围", style="Heading 1")
    add_paragraph(
        doc,
        "综合所选文献，agentic search 可分解为五个相互耦合的决策环节。第一是检索触发，即判断当前参数知识是否充分、是否需要外部证据。第二是查询构造，包括主动生成前瞻查询、分解子问题、澄清歧义和改写缺失实体。第三是证据组织，即在多跳场景中维护候选链、压缩文档、重排信息增益并处理冲突证据。第四是推理与行动编排，即选择单步检索、迭代检索、思维链、辩论、规划器-执行器或强化学习策略。第五是经验复用与记忆，即将历史成功搜索轨迹抽象为 workflow，用于降低后续任务中的探索成本。",
    )
    add_paragraph(
        doc,
        "这些环节也对应了文献的时间演化。2019 年前后的多跳段落检索已经意识到第二跳查询依赖第一跳证据；2023 至 2024 年的自适应 RAG 重点学习何时检索与如何反思；2024 至 2025 年的多跳工作把查询分解、证据压缩、链级监督和 lost-in-retrieval 问题推到核心；2025 年以后，Search-o1、OPERA 和 Agent Workflow Memory 进一步把搜索视为推理模型的行动空间，并引入专门的文档推理模块、角色化强化学习或长期 workflow 记忆。",
    )

    add_paragraph(doc, "3 自适应检索：从触发信号到证据效用", style="Heading 1")
    add_paragraph(doc, "3.1 生成过程中的主动检索", style="Heading 2")
    add_paragraph(
        doc,
        "Active Retrieval Augmented Generation 提出 FLARE，将一次性 retrieve-and-generate 扩展为生成过程中的多次检索 [1]。模型先生成或预测即将出现的句子；若 token 置信度较低，则把临时句子作为查询，检索相关文档并重新生成该句。该方法的贡献在于引入“前瞻式”检索：查询不再只来自用户输入，而可以来自模型对未来生成内容的预判。这使长文本知识密集任务中的检索能够跟随局部知识缺口动态发生，但也依赖置信度与真实正确性之间的相关性，低置信并不总等价于需要外部证据。",
    )
    add_paragraph(doc, "3.2 自反思与复杂度路由", style="Heading 2")
    add_paragraph(
        doc,
        "Self-RAG 将检索决策和证据评价内化为语言模型的自我反思能力 [2]。模型通过特殊 reflection token 判断是否检索、段落是否相关、答案是否被证据支持以及生成是否有用；推理阶段可用树搜索或束搜索比较不同检索与生成分支。相比 FLARE 的表层置信度信号，Self-RAG 使检索、阅读和批评在同一模型中形成显式控制信号，因而在开放域问答、事实核查和长文生成中提高了事实性与引用准确性。",
    )
    add_paragraph(
        doc,
        "Adaptive-RAG 进一步从问题复杂度出发进行策略路由 [3]。其复杂度标签由模型实际预测结果和数据集归纳偏置自动构造，小型分类器据此把请求分为不检索、单步检索和迭代多步检索三类。该工作强调效率与准确率的折中：简单问题避免不必要的检索开销，复杂问题才分配迭代搜索成本。SeaKR 则把路由信号从外部分类器转向模型内部状态 [4]，利用多次伪生成对应激活的 Gram determinant 度量自感知不确定性；当不确定性高时触发检索，并按候选知识降低不确定性的能力进行重排。相比问题复杂度标签，SeaKR 更直接地刻画模型“知道自己不知道”的状态，但仍需处理内部不确定性与证据质量之间的偏差。",
    )
    add_paragraph(doc, "3.3 文档信息增益与后检索过滤", style="Heading 2")
    add_paragraph(
        doc,
        "InfoGain-RAG 关注检索后的证据效用问题 [5]。其 Document Information Gain 指标比较有文档与无文档时模型生成正确答案的置信度差值，并训练约 335M 参数的专用 reranker 对多检索器结果统一打分，过滤无增益或误导性文档。该工作把“文档是否相关”推进为“文档是否改善生成”，与 SeaKR 的不确定性下降思想形成互补：前者直接以答案生成效用训练轻量排序器，后者把模型内部状态作为检索与融合控制信号。其局限在于 DIG 依赖参考答案或正确答案概率，泛化到开放研究型任务时仍需要更可靠的奖励或校准机制。",
    )

    add_paragraph(doc, "4 多跳证据链：状态依赖检索与链级优化", style="Heading 1")
    add_paragraph(doc, "4.1 迭代多跳段落检索", style="Heading 2")
    add_paragraph(
        doc,
        "多跳问答的 foundational 困难是：第二跳证据只有在读到第一跳证据后才可识别。Multi-Hop Paragraph Retrieval 提出 MUPPET，用共享编码器将问题、已检索段落和候选段落映射到同一向量空间，在线阶段先以原问题检索，再将问题与已检索段落联合编码为新的搜索向量，相当于在段落空间中执行宽度受限的 beam search [6]。该工作明确了多跳检索的状态依赖性，但其迭代表示主要在检索器内部演化，尚未充分利用语言模型的显式推理能力。",
    )
    add_paragraph(doc, "4.2 链级假设与端到端训练", style="Heading 2")
    add_paragraph(
        doc,
        "End-to-End Beam Retrieval 将部分证据序列形式化为 beam hypothesis，并对每一跳的段落选择分数和整条假设分数进行联合监督 [7]。模型在每跳保留多条候选链，从而缓解早期检索错误导致的路径不可恢复问题；累计各跳损失使编码器和两个分类头端到端学习完整链式依赖。相比按跳独立训练或两跳定制检索器，Beam Retrieval 更适合 MuSiQue 等可变跳数和强干扰设置。其代价是对 gold evidence chain 的依赖较强，开放 web 中候选链的空间和噪声会明显增加。",
    )
    add_paragraph(
        doc,
        "ReSCORE 试图降低多跳检索器的标注成本 [9]。在迭代 RAG 中，若模型输出 unknown，则由中间 thought 改写下一跳查询；同时利用 LLM 为候选文档生成兼顾当前问题相关性与最终答案一致性的软标签分布，并通过 KL 散度训练 dense retriever。ReSCORE 的意义在于把监督信号从人工 query-document 标注转向 relevance-consistency 联合评价，使检索器学习的是适合迭代生成流程的证据分布。不过，这种 teacher 信号仍受 LLM 偏好影响，可能把生成器偏差内化到检索器中。",
    )
    add_paragraph(doc, "4.3 查询分解、压缩与实体回填", style="Heading 2")
    add_paragraph(
        doc,
        "DeCoR 针对 LLM 查询扩展容易引入幻觉和无关内容的问题，提出“分解-压缩”的结构化扩展 [8]。模型先将复杂查询拆成可检索子查询，再对检索到的候选文档做 query-aware compression，仅保留与子查询相关的关键信息，用压缩后的表示支持后续检索或最终排序。DeCoR 说明多跳查询扩展的价值不在于生成更多文本，而在于结构化精炼信息需求；但分解和压缩质量直接依赖 LLM，错误子查询会在后续跳中被放大。",
    )
    add_paragraph(
        doc,
        "ChainRAG 将类似问题诊断为 lost-in-retrieval [10]：子问题分解常把上一跳答案替换成 this author、the city 等含糊指代，导致关键实体从下一跳查询中消失。ChainRAG 离线构建以句子为节点、共同命名实体为边的 sentence graph；在线阶段逐个子问题检索句子并生成子答案，再将缺失实体回填到下一子问题中改写查询，最终整合所有句子和子答案。该方法突出了实体连续性在多跳链中的地位，与 DeCoR 的文档压缩互补：前者保持推理链的状态变量不丢失，后者降低每跳输入噪声。",
    )

    add_paragraph(doc, "5 查询澄清、生成校准与算子编排", style="Heading 1")
    add_paragraph(doc, "5.1 歧义问题的澄清树", style="Heading 2")
    add_paragraph(
        doc,
        "Tree of Clarifications 处理的是与事实分解不同的歧义问题 [11]。给定开放域模糊查询，Retrieval-Augmented Clarification 先结合检索段落生成多个 disambiguated questions，再递归扩展澄清树，并对重复、无帮助或离题节点剪枝，最后聚合保留节点生成长答案。ToC 的贡献在于把搜索空间从“证据链”扩展为“解释空间”，适合一个问题存在多维度答案的情形；挑战是树扩展需要有效剪枝，否则会带来检索与生成成本的双重增长。",
    )
    add_paragraph(doc, "5.2 先生成再校准", style="Heading 2")
    add_paragraph(
        doc,
        "Generate-then-Ground 提出 GenGround，将传统 retrieve-then-read 改为参数知识生成与外部证据校准交替进行 [12]。模型先把多跳问题化为较简单的单跳子问题并直接生成候选答案，再检索文档对子问题-答案对进行 grounding，修正错误后继续下一跳。该路线利用 LLM 参数知识提供初始假设，同时用检索证据约束幻觉，避免了完全依赖检索器召回。其风险在于初始错误假设若未被证据发现，仍可能沿推理链传播。",
    )
    add_paragraph(doc, "5.3 类型感知的算子选择与规划执行", style="Heading 2")
    add_paragraph(
        doc,
        "BELLE 通过对多跳数据集的类型分析指出，推理、比较、组合和桥接比较问题对不同方法的敏感度不同 [13]。因此其双层多智能体辩论框架先在第一层判断问题类型和应组合的算子，如 CoT、单步检索、迭代检索或子问题分解；第二层再辩论具体执行序列，并通过 fast debater降低规划开销。BELLE 的核心不是增加智能体数量，而是把搜索流程本身作为可选算子进行类型感知路由。",
    )
    add_paragraph(
        doc,
        "OPERA 进一步把规划、执行和改写显式分离 [14]。Goal Planning Module 生成带占位符依赖的 sub-goals；Reason-Execute Module 中的 Analysis-Answer Agent 检索后判断信息是否充分并抽取答案，Rewrite Agent 在失败时改写查询重新检索，Trajectory Memory Component 记录中间实体、答案和理由。训练侧的 MAPGRPO 按规划、分析回答和重写三个阶段使用角色特定奖励。相比 BELLE 的推理时辩论，OPERA 更强调通过强化学习学习稳定的角色分工和失败恢复策略；其代价是训练管线复杂，且角色间奖励对齐仍较困难。",
    )

    add_paragraph(doc, "6 从搜索工具到智能体经验", style="Heading 1")
    add_paragraph(
        doc,
        "Search-o1 代表将 agentic RAG 嵌入大型推理模型长推理链的方向 [15]。当 LRM 在推理中遇到知识不足时，系统生成搜索 query 并可在一轮推理中多次调用外部检索；Reason-in-Documents 模块独立于主推理链，对当前 query、历史推理和检索文档进行降噪、压缩与结构化总结，再将结果注回主链。该设计处理了两个关键冲突：一是长推理需要连续性，而原始网页或文档噪声会打断推理；二是搜索需要频繁触发，但检索内容不能无差别塞入上下文。Search-o1 因此将 agentic search 从“外挂工具调用”推进为推理状态机中的知识动作。",
    )
    add_paragraph(
        doc,
        "Agent Workflow Memory 则关注跨任务经验 [16]。AWM 从历史 web 任务轨迹中归纳由目标、前提、动作和效果组成的 workflow，支持离线标注轨迹学习和在线自生成轨迹学习；后续任务可检索相关 workflow 作为提示指导行动。实验显示其在 WebArena 与 Mind2Web 上显著提升成功率，并在跨任务、跨网站和跨领域设置中保持泛化。与存储事实或文档的 RAG 记忆不同，AWM 存储的是可复用的操作程序，为 agentic search 提供了程序性记忆层。其限制在于 workflow 抽取依赖成功轨迹与评估器，错误 workflow 若被频繁检索，可能形成固化偏差。",
    )

    add_paragraph(doc, "7 比较与综合", style="Heading 1")
    add_paragraph(
        doc,
        "表 1 按技术路线总结 16 篇文献。可以看出，agentic search 的演化并非单线替代关系：自适应 RAG 提供局部控制信号，多跳检索提供证据链状态表示，查询改写解决信息需求表达，规划型智能体提供流程编排，Search-o1 与 AWM 分别把搜索融入长推理和长期经验。一个较完整的 agentic search 系统往往需要同时具备这些能力，而不是只选择其中一种机制。",
    )

    table = doc.add_table(rows=7, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    headers = ["技术路线", "代表工作", "核心机制", "主要代价与风险"]
    widths = [Cm(2.5), Cm(4.2), Cm(4.8), Cm(3.8)]
    for i, cell in enumerate(table.rows[0].cells):
        cell.width = widths[i]
        set_cell_text(cell, headers[i], bold=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
        shade_cell(cell, "4F4F4F")
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.font.color.rgb = RGBColor(255, 255, 255)

    rows = [
        ("主动检索", "FLARE [1]", "低置信前瞻句子触发检索，并重新生成当前句", "置信度未必可靠反映知识缺口"),
        ("自反思与路由", "Self-RAG [2]; Adaptive-RAG [3]; SeaKR [4]; InfoGain-RAG [5]", "reflection token、复杂度分类器、内部状态不确定性、文档信息增益", "控制信号训练和校准困难，证据效用依赖答案监督"),
        ("迭代证据链检索", "MUPPET [6]; Beam Retrieval [7]; ReSCORE [9]", "联合编码已检索段落、链级 beam 假设、relevance-consistency 软监督", "候选链空间大，伪标签可能继承 LLM 偏好"),
        ("查询重构与压缩", "DeCoR [8]; ChainRAG [10]; ToC [11]", "子查询分解、文档压缩、实体回填、递归澄清树", "错误分解或过度扩展会放大搜索成本"),
        ("生成校准与规划", "GenGround [12]; BELLE [13]; OPERA [14]", "先生成后验证、类型感知算子辩论、planner-executor 强化学习", "规划器与执行器对齐复杂，错误假设可能传播"),
        ("长推理与经验复用", "Search-o1 [15]; AWM [16]", "推理链内触发搜索并独立精炼文档；抽取可复用 workflow", "文档精炼和 workflow 抽取质量决定系统上限"),
    ]
    for r, values in enumerate(rows, start=1):
        for c, value in enumerate(values):
            cell = table.rows[r].cells[c]
            cell.width = widths[c]
            set_cell_text(cell, value, size=8.8)
            if r % 2 == 0:
                shade_cell(cell, "F3F4F6")

    caption = add_paragraph(doc, "表 1  Agentic search 相关方法谱系", style="Caption")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_before = Pt(6)
    caption.paragraph_format.space_after = Pt(10)

    add_paragraph(
        doc,
        "从系统结构看，这些方法可以在四个层次上统一。感知层判断模型不确定性与问题复杂度；行动层决定是否检索、如何分解、是否改写和是否继续；知识层负责文档重排、压缩、链维护与信息增益评估；记忆层保存实体状态、推理轨迹和 workflow。早期研究主要优化其中一层，而 Search-o1、OPERA 和 AWM 的趋势是跨层联合优化。这也解释了为什么单纯提升检索器召回率不足以解决复杂 agentic search：错误可能来自触发时机、查询表达、中间实体丢失、证据价值误判、规划顺序或经验复用偏差。",
    )

    add_paragraph(doc, "8 开放问题与未来方向", style="Heading 1")
    add_paragraph(doc, "8.1 可靠的检索触发与证据效用估计", style="Heading 2")
    add_paragraph(
        doc,
        "FLARE、Self-RAG、Adaptive-RAG、SeaKR 和 InfoGain-RAG 分别使用 token 置信度、反思标签、复杂度分类、内部状态不确定性和答案置信增益作为触发或过滤信号。未来需要研究这些信号在分布外问题、开放研究任务和多源冲突证据下的一致性，特别是避免模型对错误答案过度自信、对可回答问题过度检索，或把生成器偏好误当成文档质量。",
    )
    add_paragraph(doc, "8.2 多跳状态表示与错误恢复", style="Heading 2")
    add_paragraph(
        doc,
        "MUPPET、Beam Retrieval、ReSCORE 和 ChainRAG 表明，多跳搜索的关键状态不仅包括已有文档，还包括中间实体、子目标、假设链和当前证据缺口。未来系统应显式维护可验证的搜索状态，并在检索失败时区分查询表达错误、证据缺失、文档噪声和推理错误，进而选择重写、回溯、分支扩展或终止。这与 OPERA 的 rewrite agent 和轨迹记忆方向一致。",
    )
    add_paragraph(doc, "8.3 规划、执行与记忆的联合学习", style="Heading 2")
    add_paragraph(
        doc,
        "BELLE 与 OPERA 说明不同问题需要不同算子组合，AWM 则说明复用历史 workflow 能降低探索成本。未来可以把算子选择、查询生成、文档精炼和失败恢复纳入统一的轨迹优化目标，并引入程序性记忆的写入、检索、更新与淘汰机制。关键问题是如何避免错误 workflow 被强化，以及如何让强化学习奖励反映证据质量而不只是最终答案正确性。",
    )
    add_paragraph(doc, "8.4 面向 agentic search 的评价体系", style="Heading 2")
    add_paragraph(
        doc,
        "当前多数论文仍以 QA EM/F1、检索 Hits@k 或任务成功率评价，但这些指标难以区分“答案正确但证据链错误”和“证据链正确但合成失败”。agentic search 需要同时评价检索时机、查询质量、证据链完整性、文档信息增益、引用可验证性、搜索成本和长视野稳定性。尤其对于 Search-o1 式长推理，评价还应覆盖推理链中的知识动作是否必要、是否可复盘以及失败后是否可恢复。",
    )
    add_paragraph(doc, "8.5 成本、安全与在线环境泛化", style="Heading 2")
    add_paragraph(
        doc,
        "多智能体辩论、递归澄清、beam 检索和长推理内搜索都会显著增加 token、检索调用和延迟成本。未来需要在预算受限条件下学习策略选择，并研究动态网页、噪声源、偏见源和对抗内容下的鲁棒性。对开放 web 环境而言，来源可信度、引用责任和隐私安全也应成为 agentic search 设计的一等约束，而不是后处理环节。",
    )

    add_paragraph(doc, "9 结论", style="Heading 1")
    add_paragraph(
        doc,
        "本文将 16 篇论文组织为从自适应 RAG 到 agentic search 的技术谱系。综述显示，领域重心经历了三次扩展：从固定一次检索转向生成过程中的主动检索；从单次证据选择转向多跳状态依赖的证据链；从检索器或生成器的局部优化转向规划、执行、改写、文档精炼和经验记忆的整体编排。Agentic search 的本质因此不是让 LLM 调用搜索 API，而是让外部知识行动成为可学习、可评价、可恢复和可复用的推理组件。后续研究若能在可靠不确定性估计、链级证据验证、流程联合优化和过程评价指标上取得突破，将更有可能构建可长期运行的复杂研究型搜索智能体。",
    )

    add_paragraph(doc, "参考文献", style="Heading 1")
    refs = [
        "Jiang, Z., Xu, F. F., Gao, L., Sun, Z., Liu, Q., Dwivedi-Yu, J., Yang, Y., Callan, J., & Neubig, G. (2023). Active retrieval augmented generation. Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, 7969-7992.",
        "Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). Self-RAG: Learning to retrieve, generate, and critique through self-reflection. International Conference on Learning Representations.",
        "Jeong, S., Baek, J., Cho, S., Hwang, S. J., & Park, J. C. (2024). Adaptive-RAG: Learning to adapt retrieval-augmented large language models through question complexity. Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics, 157-174.",
        "Yao, Z., Qi, W., Pan, L., Cao, S., Hu, L., Liu, W., Hou, L., & Li, J. (2025). SeaKR: Self-aware knowledge retrieval for adaptive retrieval augmented generation. Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics.",
        "Wang, Z., Liang, Z., Shao, Z., Ma, Y., Dai, H., Chen, B., Mao, L., Lei, C., Ding, Y., & Li, H. (2025). InfoGain-RAG: Boosting retrieval-augmented generation via document information gain-based reranking and filtering. Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing.",
        "Feldman, Y., & El-Yaniv, R. (2019). Multi-hop paragraph retrieval for open-domain question answering. Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, 2196-2209.",
        "Zhang, J., Zhang, H., Zhang, D., Liu, Y., & Huang, S. (2024). End-to-end beam retrieval for multi-hop question answering. Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics, 8335-8349.",
        "Yun, J., & Kim, Y. (2025). Query, decompose, compress: Structured query expansion for efficient multi-hop retrieval. Proceedings of the 31st ACM International Conference on Information and Knowledge Management.",
        "Lee, D., Oh, W., Kim, B., Kim, M., Park, J., & Seo, P. H. (2025). ReSCORE: Label-free iterative retriever training for multi-hop question answering with relevance-consistency supervision. Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics.",
        "Zhu, R., Liu, X., Sun, Z., Wang, Y., & Hu, W. (2025). Mitigating lost-in-retrieval problems in retrieval augmented multi-hop question answering. Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics.",
        "Kim, G., Kim, S., Jeon, B., Park, J., & Kang, J. (2023). Tree of clarifications: Answering ambiguous questions with retrieval-augmented large language models. Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, 921-939.",
        "Shi, Z., Sun, W., Gao, S., Ren, P., Chen, Z., & Ren, Z. (2024). Generate-then-ground in retrieval-augmented generation for multi-hop question answering. Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics, 7494-7511.",
        "Zhang, T., Li, D., Chen, Q., Wang, C., & He, X. (2025). BELLE: A bi-level multi-agent reasoning framework for multi-hop question answering. Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics.",
        "Liu, Y., Liu, Y., Yuan, F., Cao, C., Sun, Y., Peng, K., Chen, W., Li, J., & Ma, Z. (2026). OPERA: A reinforcement learning-enhanced orchestrated planner-executor architecture for reasoning-oriented multi-hop retrieval. Proceedings of the AAAI Conference on Artificial Intelligence.",
        "Li, X., Dong, G., Jin, J., Zhang, Y., Zhou, Y., Zhu, Y., Zhang, P., & Dou, Z. (2025). Search-o1: Agentic search-enhanced large reasoning models. Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing.",
        "Wang, Z. Z., Mao, J., Fried, D., & Neubig, G. (2025). Agent workflow memory. Proceedings of the 42nd International Conference on Machine Learning.",
    ]
    for i, ref in enumerate(refs, 1):
        add_paragraph(doc, f"[{i}] {ref}", style="Reference")

    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
