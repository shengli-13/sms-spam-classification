"""Build the Word experiment report from real results and generated figures."""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
RESULTS = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
ENSEMBLE = json.loads(
    (ROOT / "artifacts" / "metrics" / "ensemble_results.json").read_text(encoding="utf-8")
)
BASELINES = json.loads(
    (ROOT / "artifacts" / "metrics" / "baselines_results.json").read_text(encoding="utf-8")
)
MODELS = {m["name"]: m for m in RESULTS["models"]}
DATASET = RESULTS["dataset"]
REPO_URL = "https://github.com/shengli-13/sms-spam-classification"

FIGURES = ROOT / "artifacts" / "figures"
DOCX_PATH = REPORT_DIR / "学号_姓名_垃圾短信识别.docx"

HEADER_FILL = "1F4E79"
ALT_FILL = "F2F5F9"
BLUE = "1F4E79"
GRAY = "595959"


def set_run_font(
    run,
    size: float = 10.5,
    bold: bool = False,
    italic: bool = False,
    color: str | None = None,
    cn_font: str = "宋体",
    latin_font: str = "Times New Roman",
) -> None:
    run.font.name = latin_font
    run._element.get_or_add_rPr()
    rpr = run._element.rPr
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin_font)
    rfonts.set(qn("w:hAnsi"), latin_font)
    rfonts.set(qn("w:eastAsia"), cn_font)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    run._element.get_or_add_rPr()


def set_style(style, size: float, bold: bool = False, color: str | None = None, cn_font: str = "宋体"):
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.bold = bold
    style.element.get_or_add_rPr()
    rpr = style.element.rPr
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), cn_font)
    if color:
        style.font.color.rgb = RGBColor.from_string(color)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def add_hyperlink(paragraph, url: str, text: str, size: float = 10.5) -> None:
    part = paragraph.part
    r_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), "宋体")
    rpr.append(rfonts)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    rpr.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rpr.append(underline)
    size_el = OxmlElement("w:sz")
    size_el.set(qn("w:val"), str(int(size * 2)))
    rpr.append(size_el)
    new_run.append(rpr)
    text_el = OxmlElement("w:t")
    text_el.text = text
    new_run.append(text_el)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def add_page_number_footer(section) -> None:
    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("第 ")
    set_run_font(run, size=9, color=GRAY)
    field_begin = OxmlElement("w:fldChar")
    field_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    field_end = OxmlElement("w:fldChar")
    field_end.set(qn("w:fldCharType"), "end")
    number_run = paragraph.add_run()
    number_run._r.append(field_begin)
    number_run._r.append(instr)
    number_run._r.append(field_end)
    set_run_font(number_run, size=9, color=GRAY)
    run2 = paragraph.add_run(" 页")
    set_run_font(run2, size=9, color=GRAY)


class Report:
    def __init__(self) -> None:
        self.doc = Document()
        self._setup_page()
        self._setup_styles()

    def _setup_page(self) -> None:
        section = self.doc.sections[0]
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.4)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.3)
        section.right_margin = Cm(2.3)
        section.header_distance = Cm(1.2)
        section.footer_distance = Cm(1.1)
        section.different_first_page_header_footer = True
        header = section.header.paragraphs[0]
        header.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = header.add_run("《深度学习实践》大作业 · 垃圾短信识别")
        set_run_font(run, size=8.5, color=GRAY)
        add_page_number_footer(section)
        # The cover is page 0, so the first visible content page is page 1.
        pg_num_type = OxmlElement("w:pgNumType")
        pg_num_type.set(qn("w:start"), "0")
        section._sectPr.append(pg_num_type)

    def _setup_styles(self) -> None:
        normal = self.doc.styles["Normal"]
        set_style(normal, 10.5)
        normal.paragraph_format.line_spacing = 1.5
        normal.paragraph_format.space_after = Pt(3)
        for name, size, color in [
            ("Heading 1", 16, BLUE),
            ("Heading 2", 13, BLUE),
            ("Heading 3", 11.5, "000000"),
            ("Title", 26, "000000"),
        ]:
            style = self.doc.styles[name]
            set_style(style, size, bold=True, color=color, cn_font="黑体")
        self.doc.styles["Heading 1"].paragraph_format.space_before = Pt(10)
        self.doc.styles["Heading 1"].paragraph_format.space_after = Pt(8)
        self.doc.styles["Heading 2"].paragraph_format.space_before = Pt(8)
        self.doc.styles["Heading 2"].paragraph_format.space_after = Pt(4)

    def p(
        self,
        text: str = "",
        *,
        size: float = 10.5,
        bold: bool = False,
        color: str | None = None,
        align=None,
        indent: bool = True,
        space_before: float | None = None,
        space_after: float | None = None,
        italic: bool = False,
    ):
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(21) if indent else Pt(0)
        paragraph.paragraph_format.line_spacing = 1.5
        if space_before is not None:
            paragraph.paragraph_format.space_before = Pt(space_before)
        if space_after is not None:
            paragraph.paragraph_format.space_after = Pt(space_after)
        if align is not None:
            paragraph.alignment = align
        run = paragraph.add_run(text)
        set_run_font(run, size=size, bold=bold, italic=italic, color=color)
        return paragraph

    def heading(self, text: str, level: int = 1):
        paragraph = self.doc.add_heading(text, level=level)
        return paragraph

    def bullet(self, text: str, prefix: str = "• "):
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Pt(21)
        paragraph.paragraph_format.first_line_indent = Pt(-10.5)
        paragraph.paragraph_format.line_spacing = 1.5
        paragraph.paragraph_format.space_after = Pt(2)
        run = paragraph.add_run(prefix + text)
        set_run_font(run, size=10.5)
        return paragraph

    def caption(self, text: str, above: bool = False):
        paragraph = self.doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(3)
        paragraph.paragraph_format.space_after = Pt(4)
        if above:
            paragraph.paragraph_format.keep_with_next = True
        run = paragraph.add_run(text)
        set_run_font(run, size=9, bold=True, color="333333")
        return paragraph

    def figure(self, filename: str, caption: str, width_cm: float = 15.5):
        paragraph = self.doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.keep_with_next = True
        run = paragraph.add_run()
        run.add_picture(str(FIGURES / filename), width=Cm(width_cm))
        self.caption(caption)

    def table(self, headers, rows, caption: str, widths_cm=None, font_size: float = 8.5,
              first_col_left: bool = True):
        self.caption(caption, above=True)
        table = self.doc.add_table(rows=1, cols=len(headers))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        header_cells = table.rows[0].cells
        for idx, text in enumerate(headers):
            cell = header_cells[idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(cell, HEADER_FILL)
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(0)
            run = paragraph.add_run(text)
            set_run_font(run, size=font_size, bold=True, color="FFFFFF")
        tr_pr = table.rows[0]._tr.get_or_add_trPr()
        tbl_header = OxmlElement("w:tblHeader")
        tbl_header.set(qn("w:val"), "true")
        tr_pr.append(tbl_header)
        for row_idx, row in enumerate(rows):
            cells = table.add_row().cells
            for col_idx, text in enumerate(row):
                cell = cells[col_idx]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                if row_idx % 2 == 1:
                    set_cell_shading(cell, ALT_FILL)
                paragraph = cell.paragraphs[0]
                paragraph.alignment = (
                    WD_ALIGN_PARAGRAPH.LEFT if col_idx == 0 and first_col_left else WD_ALIGN_PARAGRAPH.CENTER
                )
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.0
                run = paragraph.add_run(str(text))
                set_run_font(run, size=font_size)
        if widths_cm:
            for row in table.rows:
                for idx, width in enumerate(widths_cm):
                    row.cells[idx].width = Cm(width)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return table

    def code(self, lines: list[str]):
        for line in lines:
            paragraph = self.doc.add_paragraph()
            paragraph.paragraph_format.first_line_indent = Pt(0)
            paragraph.paragraph_format.left_indent = Pt(10)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.0
            run = paragraph.add_run(line if line else " ")
            set_run_font(run, size=9, cn_font="宋体", latin_font="Consolas")

    def page_break(self):
        self.doc.add_page_break()


def cover(report: Report) -> None:
    doc = report.doc
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("《深度学习实践》课程大作业")
    set_run_font(run, size=16, bold=True, color="333333")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(35)
    run = p.add_run("垃圾短信识别")
    set_run_font(run, size=30, bold=True, color="000000", cn_font="黑体")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    run = p.add_run("——基于字符 n-gram 特征与预训练 Transformer 的融合方法")
    set_run_font(run, size=14, color="333333", cn_font="黑体")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(55)
    run = p.add_run("基础题 2")
    set_run_font(run, size=13, bold=True, color=BLUE)
    for _ in range(2):
        doc.add_paragraph()
    info = [
        ("学    号", "________________"),
        ("姓    名", "________________"),
        ("选题题目", "垃圾短信识别"),
        ("代码仓库", REPO_URL),
        ("完成日期", "2026 年 12 月 19 日"),
    ]
    for label, value in info:
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(6)
        run = paragraph.add_run(f"{label}：")
        set_run_font(run, size=12, bold=True, color="222222", cn_font="黑体")
        if value.startswith("http"):
            add_hyperlink(paragraph, value, value, size=11)
        else:
            run = paragraph.add_run(value)
            set_run_font(run, size=12)
    report.page_break()


def abstract(report: Report) -> None:
    report.heading("摘  要", level=1)
    report.p(
        "垃圾短信会干扰用户、诱导消费并带来诈骗风险，自动识别短信文本是文本分类的典型应用。"
        "本文基于 UCI SMS Spam Collection v.1 构建了一套可复现的垃圾短信识别流程：原始语料实际包含 "
        "5,572 条英文短信（数据集 README 标注 5,574 条），经 Unicode 规范化、空白合并和大小写无关去重后保留 "
        "5,157 条，再按 70%/15%/15% 进行分层划分，得到训练集 3,609 条、验证集 774 条、测试集 774 条。"
        "在模型方面，本文实现了多项式朴素贝叶斯、逻辑回归、线性支持向量机等 TF-IDF 基线，以及 TextCNN、"
        "BiGRU-Attention 和 TextCNN-BiGRU-Attention 混合网络，并微调了 66.96M 参数的 DistilBERT。"
        "所有超参数、判定阈值和融合权重均由验证集选择，测试集只用于最终评估。最终模型将字符 TF-IDF "
        "LinearSVC 与 DistilBERT 的概率进行加权融合，使用 Platt 校准和验证集阈值：验证集 F1 为 0.9735；"
        "测试集准确率 0.9974、精确率 1.0000、召回率 0.9792、F1 0.9895，测试集 F1 的 bootstrap 95% 置信区间为 "
        "[0.9724, 1.0000]。结果表明，字符 n-gram 在短英文短信上判别力很强，DistilBERT 提供了互补的语义表示；"
        "剩余 2 条漏报均为语义边界样本，测试集上的提升已接近上限。代码、数据、日志、图表和实验结果均公开在 "
        "GitHub 仓库中："
    )
    paragraph = report.doc.add_paragraph()
    paragraph.paragraph_format.first_line_indent = Pt(0)
    add_hyperlink(paragraph, REPO_URL, REPO_URL, size=10.5)
    report.p(
        "关键词：垃圾短信识别；文本分类；字符 n-gram；TextCNN；BiGRU-Attention；DistilBERT；模型融合",
        bold=True,
        indent=False,
        space_before=12,
    )
    report.page_break()


def section_background(report: Report) -> None:
    report.heading("1  选题背景与意义", level=1)
    report.heading("1.1  研究背景", level=2)
    report.p(
        "短信具有触达直接、阅读率高、成本低等特点，也因此被广告营销、博彩、色情和诈骗等垃圾信息大量利用。"
        "垃圾短信不仅占用用户时间，还可能通过钓鱼链接、恶意计费号码和高额回复费造成财产损失。"
        "规则过滤和关键词黑名单曾长期用于短信过滤，但攻击者可以通过插入符号、拆写单词、使用近义词和变换网址等方式绕过规则；"
        "因此，基于数据驱动的文本分类方法成为更可持续的选择。"
    )
    report.p(
        "SMS 文本通常很短、非正式拼写多、包含网址、电话号码、金额和特殊符号，且类别分布明显不均衡。"
        "这些特点使得特征工程、类别不平衡处理、阈值选择和小样本泛化成为该任务的关键问题。"
        "本文选择公开的 UCI SMS Spam Collection 作为数据集，一方面规模适中、便于在单张 8 GB 笔记本 GPU 上完成多组对照实验，"
        "另一方面该数据集已广泛用于垃圾短信研究，结果具有一定的可比性。"
    )
    report.heading("1.2  任务定义", level=2)
    report.p(
        "给定一条短信文本 x，预测其类别 y ∈ {ham, spam}，其中 ham 表示正常短信，spam 表示广告、诈骗等垃圾短信。"
        "由于垃圾短信只占全部短信的约 12%，本文不把总体准确率作为唯一指标，而是同时报告精确率、召回率、F1、"
        "ROC-AUC 和 PR-AUC，并在验证集上选择分类阈值。"
    )
    report.heading("1.3  本文工作", level=2)
    report.bullet("构建了从原始语料下载、去重、分层划分、文本规范化到模型训练与评估的完整可复现流程，并保存了每一步的数据与日志。")
    report.bullet("实现了 TF-IDF 线性基线和三种自建神经网络，并对注意力池化、类别加权、特征表示和随机种子进行了对照实验。")
    report.bullet("微调了 DistilBERT，并将字符 TF-IDF LinearSVC 与 DistilBERT 进行概率融合；融合权重、校准参数和阈值均在验证集上确定。")
    report.bullet("采用 bootstrap 置信区间、McNemar 检验、阈值曲线和错误样本分析等方法，对小样本测试集上的结果进行审慎解释。")
    report.p(
        "本文的代码、训练脚本、超参数、图表和结果均可复现；代码仓库地址为："
        + REPO_URL
        + "。"
    )


def section_dataset(report: Report) -> None:
    report.heading("2  数据集说明", level=1)
    report.heading("2.1  数据来源", level=2)
    report.p(
        "实验使用公开的 SMS Spam Collection v.1 数据集[1,2]。该数据集由 Almeida 等人整理，包含从 Grumbletext、"
        "NUS SMS Corpus、Caroline Tag 博士论文以及网络来源收集的英文短信，标签为 ham 或 spam。"
        "UCI 提供的压缩包中 README 声明语料包含 5,574 条短信，但下载得到的 SMSSpamCollection 文件实际有 5,572 条带标签记录。"
        "本文以本地文件的实际行数为准，并在 data/processed/dataset_stats.json 中记录了 SHA-256 校验值、标签分布和下载日期。"
    )
    report.p(
        "原始文件路径为 data/raw/SMSSpamCollection，字段为制表符分隔的 label 和 text。"
        "原始数据共有 ham 4,825 条、spam 747 条，垃圾短信比例为 13.4%。"
    )
    report.heading("2.2  数据统计与去重", level=2)
    report.p(
        "数据集中存在大量重复短信。如果直接随机划分，同一条短信可能同时出现在训练集和测试集，造成信息泄漏并高估泛化性能。"
        "本文在划分前先做 Unicode NFKC 规范化、空白合并和大小写无关的精确去重；重复组中未发现标签冲突。"
        "原始 5,572 条中有 415 条被去除，剩余 5,157 条，其中 ham 4,515 条、spam 642 条。"
    )
    report.table(
        ["数据阶段", "总样本", "ham", "spam"],
        [
            ["原始语料", "5,572", "4,825（86.6%）", "747（13.4%）"],
            ["去重后", "5,157", "4,515（87.6%）", "642（12.4%）"],
        ],
        "表 2-1  数据集规模与类别分布",
        widths_cm=[3.2, 3.2, 5.0, 5.0],
    )
    report.p(
        "对 token 长度（按本文自定义分词器）的统计显示，spam 明显比 ham 更长：spam 平均 31.91 个 token，ham 平均 17.92 个 token；"
        "spam 的分布更集中，ham 则包含一些很长的多句闲聊。总体 99% 分位数为 66.44 个 token，因此神经模型的最大长度取 80，"
        "覆盖 99.48% 的样本（训练集中 27 条被截断，均为 ham）。"
    )
    report.table(
        ["统计量", "全部", "ham", "spam"],
        [
            ["平均 token 数", "19.66", "17.92", "31.91"],
            ["中位数", "15", "14", "33"],
            ["P95", "42", "41", "44"],
            ["P99", "66.44", "70.86", "49"],
            ["最大值", "222", "222", "56"],
        ],
        "表 2-2  token 长度统计",
        widths_cm=[4.0, 3.8, 3.8, 3.8],
    )
    report.heading("2.3  预处理方式", level=2)
    report.p(
        "预处理分为文本规范化、领域符号替换和不同模型的分词三个层次。首先对文本进行 NFKC 规范化，统一全角/兼容字符和空白；"
        "随后将 http(s) 网址、www 域名替换为 <url>，将邮箱替换为 <email>，将长度不少于 4 位的连续数字替换为 <num>。"
        "与直接删除数字、网址和标点不同，这种处理保留了“是否包含联系方式/金额/回复号码”这一强信号，同时避免模型死记具体号码。"
        "标点符号（如 !、£、%、&）保留为独立 token，因为它们本身常是促销或诱导类短信的线索。"
    )
    report.p(
        "TF-IDF 基线使用两类特征：词级 (1,2)-gram 和字符级 char_wb (3,5)-gram。词级特征由自定义分词器生成，"
        "字符级特征在规范化后的文本上提取，min_df=2，sublinear_tf=True，分别最多保留 30,000 和 50,000 个特征。"
        "神经模型使用训练集构建的词表（min_freq=2），共 3,103 个 token；DistilBERT 使用其 WordPiece 分词器，最大长度 160。"
    )
    report.heading("2.4  划分策略与防泄漏", level=2)
    report.p(
        "去重后的 5,157 条数据按 70%/15%/15% 分层划分为训练集、验证集和测试集，随机种子固定为 42。"
        "划分后的三个子集都保持约 12.4% 的 spam 比例，具体数量见表 2-3。"
        "TF-IDF 向量器、神经模型词表、DistilBERT 微调参数均在训练集上拟合；模型选择、阈值选择、Platt 校准和融合权重均仅使用验证集；"
        "测试集不参与任何超参数或融合参数选择，仅在最终模型确定后评估一次。"
    )
    report.table(
        ["子集", "样本数", "ham", "spam", "spam 比例"],
        [
            ["训练集 (train)", "3,609", "3,160", "449", "12.44%"],
            ["验证集 (val)", "774", "677", "97", "12.53%"],
            ["测试集 (test)", "774", "678", "96", "12.40%"],
        ],
        "表 2-3  分层划分结果",
        widths_cm=[4.0, 2.8, 2.8, 2.8, 3.0],
    )
    report.figure("fig01_dataset_overview.png", "图 2-1  数据集类别分布、长度分布与指示性 token", width_cm=15.2)
    report.p(
        "图 2-1 中，spam 的长度分布明显右移；(c)(d) 展示了在去除停用词和标点、且总频次不低于 20 的条件下，"
        "按平滑 log-odds 排序的最具类别指示性的 token。spam 侧包括 claim、prize、won、<num>、<url>、tone、guaranteed 等，"
        "ham 侧包括 lor、i'll、later、ask 等口语化表达。这些特征说明该数据集上的垃圾短信有很强的词汇与格式规律，"
        "也预示字符 n-gram 和高维线性模型会有很好的表现。"
    )


def section_models(report: Report) -> None:
    report.heading("3  模型方法", level=1)
    report.heading("3.1  总体技术路线", level=2)
    report.p(
        "本文构建了从传统线性模型、自建神经网络、预训练 Transformer 到概率融合的多层次模型体系。"
        "传统模型用于建立强基线并分析特征表示；自建神经网络用于验证卷积、循环网络和注意力机制在小样本短信任务中的表现；"
        "DistilBERT 用于引入通用英语语义表示；最终模型将字符 n-gram 的局部模式识别能力与 DistilBERT 的语义表示能力结合。"
    )
    report.heading("3.2  TF-IDF 线性基线", level=2)
    report.p(
        "基线的输入是 TF-IDF 特征。对词级特征，使用自定义分词器保留标点和特殊占位符，并提取 (1,2)-gram；"
        "对字符级特征，使用 char_wb 分析器提取 (3,5)-gram，以捕获词形变化、拼写变体和号码模式。"
        "多项式朴素贝叶斯、逻辑回归和线性支持向量机均在该特征空间上训练[3,8]。"
        "线性支持向量机使用平方合页损失和 L2 正则，输出决策分数后再用验证集选择阈值。"
    )
    report.heading("3.3  自建神经网络", level=2)
    report.p(
        "自建模型均使用 128 维词嵌入，输入为长度 80 的 token 序列。TextCNN 使用大小为 2、3、4、5 的四个一维卷积核，"
        "每个核 128 个通道，经 ReLU 和全局最大池化后拼接为 512 维向量，再经 128 维全连接层输出二分类 logits[4]。"
        "BiGRU-Attention 使用双向 GRU（单向隐藏维 128，输出 256 维），通过加性注意力对序列位置加权池化[5,6]。"
        "HybridSpamNet 将 TextCNN 的 512 维局部特征与 BiGRU-Attention 的 256 维上下文特征拼接为 768 维，"
        "再经 256 维融合层、ReLU、dropout 和二分类层输出 logits。三个模型的参数量分别约为 69.3 万、66.2 万和 105.6 万。"
    )
    report.p(
        "为分析注意力池化的作用，本文还训练了去掉注意力的 Hybrid 变体：它用带掩码的平均池化代替注意力池化，参数量为 102.3 万。"
        "该变体与含注意力模型的结构差异主要是池化方式，因此可以作为注意力机制的消融对照。"
    )
    report.heading("3.4  预训练 DistilBERT", level=2)
    report.p(
        "DistilBERT 是 BERT 的蒸馏版本，保留 6 层 Transformer 编码器、768 维隐藏状态和 12 个注意力头，"
        "参数量约 66.96M，推理更快、显存占用更低，适合本任务的 8 GB 笔记本 GPU[7]。"
        "本文在其顶部接二分类头（预分类层 + 线性层），使用 WordPiece 分词，最大长度 160，在训练集上全参数微调。"
    )
    report.heading("3.5  最终概率融合模型", level=2)
    report.p(
        "最终模型由两个互补分支组成。字符 n-gram 分支使用 TF-IDF char_wb (3,5)-gram 和 LinearSVC，"
        "该分支在验证集上具有最高的单模型 F1；其决策分数先通过在一维验证集上拟合的 Platt 缩放[11]转换为概率。"
        "DistilBERT 分支直接输出 softmax 后的 spam 概率。融合概率定义为 p = w·p_SVC + (1−w)·p_BERT，"
        "其中权重 w 和最终判定阈值在验证集上搜索，目标依次为 F1、PR-AUC 和阈值接近 0.5。"
    )
    report.p(
        "需要强调的是，测试集不参与阈值、权重或融合参数的选择；融合模型的测试集结果只用于最终报告。"
        "最终选定 w=0.65，即 65% 字符线性分支、35% DistilBERT 分支，验证集阈值为 0.480。"
        "候选权重在 [0,1] 上以 0.05 为步长搜索，阈值从 0.05 到 0.95 以 0.005 为步长搜索。"
        "融合模型的理论结构、两个分支和训练/验证/测试用途如图 3-2 所示。"
    )
    report.p(
        "图 3-1 展示了自建 HybridSpamNet 的网络结构。需要说明的是，TextCNN 的卷积层使用 padding=k//2，"
        "对于偶数卷积核会多产生一个时间步，但随后的自适应最大池化仍能正确聚合；这一细节不影响模型语义。"
        "图 3-2 展示了最终融合模型，其中左侧为字符 n-gram 与线性分类分支，右侧为 DistilBERT 分支，"
        "概率校准与融合均在验证集完成。"
    )
    report.figure("fig09_hybrid_architecture.png", "图 3-1  TextCNN-BiGRU-Attention 混合模型结构示意图", width_cm=15.5)
    report.figure("fig08_final_architecture.png", "图 3-2  字符 TF-IDF–LinearSVC + DistilBERT 概率融合模型结构示意图", width_cm=15.5)


def section_experiment(report: Report) -> None:
    report.heading("4  实验设置", level=1)
    report.heading("4.1  硬件与软件环境", level=2)
    report.p(
        "所有实验均在本机完成，未使用任何在线推理 API。硬件与主要软件版本如表 4-1 所示。"
        "由于本机环境的 MKL 默认线程层在 Python 直接调用时出现数值库加载错误，实验脚本通过设置 MKL_THREADING_LAYER=SEQUENTIAL "
        "并将环境内 Library/bin 加入 PATH 来解决；该处理由 src/env_setup.py 自动完成，不改变模型算法。"
    )
    report.table(
        ["项目", "配置"],
        [
            ["CPU", "Intel Core i9-13900HX（24 核 / 32 线程）"],
            ["GPU", "NVIDIA GeForce RTX 4060 Laptop，8 GB 显存"],
            ["内存", "15.7 GB"],
            ["操作系统", "Windows 11"],
            ["Python", "3.11.17"],
            ["深度学习框架", "PyTorch 2.13.0（CUDA 13.0），cuDNN 9.27.0"],
            ["Transformers", "Hugging Face transformers 5.27.1"],
            ["传统机器学习", "scikit-learn 1.9.1，SciPy 1.17.1"],
            ["数据处理与可视化", "NumPy 2.4.6，pandas 3.1.0，Matplotlib 3.11.2"],
        ],
        "表 4-1  实验环境",
        widths_cm=[4.3, 11.7],
    )
    report.heading("4.2  评价指标", level=2)
    report.p(
        "以 spam 为正类，记真正例为 TP、假正例为 FP、假反例为 FN、真反例为 TN。"
        "精确率为 P = TP/(TP+FP)，召回率为 R = TP/(TP+FN)，F1 为 2PR/(P+R)，准确率为 (TP+TN)/N，"
        "特异度为 TN/(TN+FP)。ROC-AUC 衡量排序能力，PR-AUC（平均精度）对正类较少时的精确率-召回率权衡更敏感。"
        "本文还报告测试集 F1 的 2000 次 bootstrap 95% 置信区间[12]，并使用精确 McNemar 检验[13]比较成对模型在测试集上的错误差异。"
    )
    report.heading("4.3  超参数设置", level=2)
    report.p(
        "基线模型在训练集上拟合、在验证集上选择；神经网络使用 AdamW、梯度裁剪和早停；DistilBERT 使用热身加余弦退火。"
        "主要超参数见表 4-2。所有随机种子默认固定在 42；另外对自建混合模型和 DistilBERT 分别运行了 3 个种子以估计方差。"
    )
    report.table(
        ["模型/组件", "主要设置"],
        [
            [
                "TF-IDF",
                "词级 (1,2)-gram 与 char_wb (3,5)-gram；min_df=2；sublinear_tf=True；最多 30k/50k 维",
            ],
            [
                "NB / LR / LinearSVC",
                "NB: α∈{0.05,0.1,0.3,1.0}，fit_prior∈{True,False}；LR: C∈{1,2,4,8,16}，class_weight∈{None,balanced}；LinearSVC: C∈{0.25,0.5,1,2,4}，class_weight∈{None,balanced}；特征表示∈{word,char,word+char}，共 69 组候选",
            ],
            [
                "神经模型公共设置",
                "Embedding 128；dropout 0.5；AdamW；lr=1e-3；weight_decay=1e-4；batch=64；max_len=80；最多 25 epoch；早停 patience=6；梯度裁剪 1.0",
            ],
            [
                "TextCNN / BiGRU / Hybrid",
                "TextCNN: 卷积核 2,3,4,5，每核 128 通道；BiGRU: 单向 hidden=128，双向输出 256；Hybrid: 融合层 256；类别加权可选",
            ],
            [
                "DistilBERT",
                "66.96M 参数；lr=2e-5；weight_decay=0.01；batch=32；max_len=160；最多 4 epoch；warmup 比例 0.1 + 余弦退火；早停 patience=2",
            ],
            [
                "概率融合",
                "Platt 校准在验证集拟合；权重步长 0.05；阈值步长 0.005；按验证 F1、PR-AUC、阈值接近 0.5 依次选择",
            ],
        ],
        "表 4-2  主要超参数与训练设置",
        widths_cm=[3.5, 12.5],
        font_size=8.2,
    )
    report.heading("4.4  可复现性", level=2)
    report.p(
        "固定随机种子、分层划分、训练/验证/测试隔离和验证集选阈值是本文实验协议的核心。"
        "src/prepare_data.py 生成可复现的数据划分；src/train_baselines.py、src/train_neural.py 和 src/train_transformer.py "
        "保存每轮训练指标、最佳检查点和预测结果；src/evaluate_ensemble.py 只使用验证集选择校准、权重和阈值；"
        "src/compile_results.py 汇总 results.json。所有重要产物都带有可追溯的 JSON/CSV 文件。"
    )


def section_optimization(report: Report) -> None:
    report.heading("5  优化过程", level=1)
    report.heading("5.1  数据层面的优化", level=2)
    report.p(
        "数据层面做了四项处理：第一，去重，避免同一条短信跨集合泄漏；第二，分层划分，保持训练、验证、测试的类别比例接近；"
        "第三，领域符号替换，将网址、邮箱和长数字替换为特殊 token，在保留垃圾短信格式线索的同时减少对具体号码的记忆；"
        "第四，根据长度分布把最大序列长度设为 80，在覆盖率和计算开销之间取得平衡。"
        "这些处理使得后续模型比较在更干净的实验条件下进行。"
    )
    report.heading("5.2  基线网格搜索与特征消融", level=2)
    report.p(
        "在训练集上共拟合 69 组基线候选，覆盖 MultinomialNB、LogisticRegression 和 LinearSVC 的多种正则化强度、"
        "类别权重和特征表示。每组候选都先在验证集上选择阈值并计算 F1，再按验证 F1 选出每个家族的最佳配置；"
        "测试集只用于最终评估。最终表现最好的基线是字符级 TF-IDF + LinearSVC（C=0.5，class_weight=balanced），"
        "验证集 F1 为 0.9684，测试集 F1 为 0.9895。"
    )
    report.p(
        "表 5-1 给出了 LinearSVC 在不同特征表示下的验证集结果。仅使用字符 n-gram 时验证 F1 最高（0.9684），"
        "优于词级（0.9626）和词+字拼接（0.9630）。这说明在该小规模英文短信语料上，字符级模式（如“txt”“win”“150p”和电话号码格式）"
        "比独立词 token 更稳定；词+字拼接带来更高的维度，但在验证集上没有带来增益。"
    )
    feature = RESULTS["ablations"]["feature_representation_linear_svm_val"]
    report.table(
        ["特征表示", "验证 F1", "验证精确率", "验证召回率", "最佳参数"],
        [
            [
                "word (1,2)-gram",
                f"{feature['word']['val_f1']:.4f}",
                f"{feature['word']['precision']:.4f}",
                f"{feature['word']['recall']:.4f}",
                f"C={feature['word']['hyperparameters']['C']}，class_weight={feature['word']['hyperparameters']['class_weight']}",
            ],
            [
                "char_wb (3,5)-gram",
                f"{feature['char']['val_f1']:.4f}",
                f"{feature['char']['precision']:.4f}",
                f"{feature['char']['recall']:.4f}",
                f"C={feature['char']['hyperparameters']['C']}，class_weight={feature['char']['hyperparameters']['class_weight']}",
            ],
            [
                "word + char",
                f"{feature['word+char']['val_f1']:.4f}",
                f"{feature['word+char']['precision']:.4f}",
                f"{feature['word+char']['recall']:.4f}",
                f"C={feature['word+char']['hyperparameters']['C']}，class_weight={feature['word+char']['hyperparameters']['class_weight']}",
            ],
        ],
        "表 5-1  LinearSVC 的特征表示消融（验证集）",
        widths_cm=[3.8, 2.4, 2.6, 2.6, 4.8],
        font_size=8.5,
    )
    report.heading("5.3  神经模型的训练策略", level=2)
    report.p(
        "自建神经模型使用 AdamW，学习率 1e-3，权重衰减 1e-4，batch size 64，dropout 0.5，并采用验证集 F1 早停。"
        "训练集类别不平衡通过加权交叉熵和阈值选择两种方式处理。"
        "在完全相同的 HybridSpamNet 结构和 seed=42 下，类别加权使测试集 F1 从 0.9405 提升到 0.9574，"
        "验证集 F1 从 0.9462 提升到 0.9519；这说明在召回率偏低时，对 spam 损失加权是有益的。"
        "不过，加权后模型概率偏高，阈值也随之上移，因此仍需在验证集上重新选择阈值，而不是直接使用 0.5。"
    )
    report.p(
        "表 5-2 汇总了自建混合模型的注意力消融和类别加权结果。含注意力池化的 3 个种子平均测试 F1 为 0.9385±0.0167，"
        "去掉注意力后（按掩码平均池化）为 0.9239；在验证集上，含注意力模型也更高。因此后续自建模型保留了注意力机制。"
        "但从绝对水平看，自建混合模型并未超过字符级线性基线，说明在小样本下结构复杂度并不自动带来泛化收益。"
    )
    att = RESULTS["ablations"]["attention_ablation"]
    cw = RESULTS["ablations"]["class_weight_ablation"]
    report.table(
        ["对照实验", "设置", "结果（测试 F1）", "说明"],
        [
            [
                "注意力池化",
                "HybridSpamNet 有/无注意力",
                f"有：{att['with_attention']['test_f1_mean']:.4f}±{att['with_attention']['test_f1_std']:.4f}；"
                f"无：{att['without_attention']['test_f1_mean']:.4f}",
                "有注意力为 3 种子均值；无注意力为 seed=42 单次",
            ],
            [
                "类别加权",
                "HybridSpamNet seed=42",
                f"无加权：{cw['unweighted_test_f1']:.4f}；加权：{cw['weighted_test_f1']:.4f}",
                f"验证 F1：无加权 {cw['unweighted_val_f1']:.4f}，加权 {cw['weighted_val_f1']:.4f}",
            ],
        ],
        "表 5-2  自建模型的消融实验",
        widths_cm=[2.8, 4.2, 5.6, 4.8],
        font_size=8.4,
    )
    report.heading("5.4  DistilBERT 微调", level=2)
    report.p(
        "DistilBERT 在训练集上全参数微调，采用 AdamW、热身与余弦退火、梯度裁剪和验证 F1 早停。"
        "每个 epoch 都在验证集上重新选择阈值并记录 F1。3 个种子中，seed=42 的验证 F1 为 0.9579，"
        "测试 F1 为 0.9789；seed=43 为 0.9570/0.9570；seed=44 为 0.9519/0.9735。"
        "三种子的平均测试 F1 为 0.9698±0.0093。结果说明预训练模型在该数据集上表现稳定、接近上限，但优势没有超过字符 n-gram 线性模型。"
    )
    report.heading("5.5  阈值、校准与融合优化", level=2)
    report.p(
        "由于垃圾短信只占约 12%，直接使用 0.5 作为概率阈值通常不是 F1 最优。本文在验证集上对每个模型搜索阈值，"
        "并在最终融合中对 SVC 决策分数做 Platt 校准。字符 LinearSVC 的决策分数范围与概率尺度不同，"
        "如果直接把其原始分数与 DistilBERT 的输出概率平均，会严重扭曲权重；因此先校准再融合。"
        "校准后，验证集权重搜索选择了 0.65 的 SVC 权重和 0.35 的 DistilBERT 权重，阈值为 0.480。"
        "在验证集上，融合把 F1 从 SVC 单模型的 0.9684 提升到 0.9735，精确率保持在 1.0000。"
    )
    report.p(
        "需要说明的是，融合权重和阈值均在验证集上选择，测试集不参与任何选择。测试集上融合模型的预测与 SVC 单模型完全一致，"
        "McNemar 检验 p=1.0；因此本文不能声称融合在测试集上显著优于强单模型，但可以认为融合在保持测试性能的同时改善了验证集表现，"
        "并让系统同时具备字符模式与语义表示两种视角。"
    )
    report.heading("5.6  优化曲线", level=2)
    report.p(
        "图 5-1 给出了 HybridSpamNet 和 DistilBERT 的训练/验证损失与验证 F1 曲线。"
        "HybridSpamNet 的训练损失持续下降而验证损失在后期回升，说明小样本下存在过拟合，早停是必要的；"
        "DistilBERT 在第 2 个 epoch 达到最佳验证 F1，之后训练损失继续下降但验证损失基本不变，因此选择早停。"
        "虚线标出了最佳 epoch。"
    )
    report.figure("fig03_training_curves.png", "图 5-1  HybridSpamNet 与 DistilBERT 的训练与验证曲线", width_cm=15.5)


def section_results(report: Report) -> None:
    report.heading("6  结果分析", level=1)
    report.heading("6.1  总体比较", level=2)
    report.p(
        "表 6-1 给出了所有模型在验证集和测试集上的主要指标。只预测 ham 的多数类基线虽然准确率有 0.8760，"
        "但召回率和 F1 都为 0，说明在不平衡数据上只看准确率会产生误导。"
        "所有训练好的模型都取得了很高的 F1；其中字符级 LinearSVC 和字符级 LogisticRegression 的测试 F1 均为 0.9895，"
        "自建模型中 TextCNN 的测试 F1 最高（0.9738），DistilBERT 三种子平均为 0.9698，最终融合模型为 0.9895。"
    )
    report.p(
        "值得注意的是，融合模型在测试集上与 SVC 单模型预测完全一致（McNemar p=1.0），说明它没有在测试集上进一步降低错误；"
        "但融合模型的验证集 F1 从 0.9684 提升到 0.9735，验证精确率从 0.9892 提升到 1.0000。"
        "对于一个只有 774 条、96 条 spam 的测试集而言，1～2 条样本即可造成 F1 约 0.005～0.010 的变化，"
        "因此不同模型之间的差异需要结合置信区间和配对检验谨慎解释。"
    )

    def metric_text(model, key: str, *, std: bool = False) -> str:
        entry = model["test"][key]
        text = f"{entry['mean']:.4f}"
        if std and entry["std"] > 1e-9:
            text += f"±{entry['std']:.4f}"
        return text

    table_rows = []
    table_labels = {
        "Majority class (ham)": "多数类基线",
        "MultinomialNB": "MultinomialNB",
        "LogisticRegression (char)": "LR (char)",
        "LinearSVC (char)": "LinearSVC (char)",
        "TextCNN": "TextCNN",
        "BiGRU-Attention": "BiGRU-Attn",
        "HybridSpamNet": "HybridSpamNet",
        "HybridSpamNet + class weights": "Hybrid + 类别加权",
        "HybridSpamNet without attention": "Hybrid - 注意力",
        "DistilBERT": "DistilBERT",
        "Ensemble (LinearSVC + DistilBERT)": "Ensemble（最终）",
    }
    for name, short_name in table_labels.items():
        model = MODELS[name]
        table_rows.append(
            [
                short_name,
                f"{model['val_f1']['mean']:.4f}",
                metric_text(model, "accuracy"),
                metric_text(model, "precision"),
                metric_text(model, "recall"),
                metric_text(model, "f1", std=True),
                metric_text(model, "pr_auc", std=True),
            ]
        )
    report.table(
        ["模型", "验证 F1", "测试 Acc", "测试 P", "测试 R", "测试 F1", "测试 PR-AUC"],
        table_rows,
        "表 6-1  模型在验证集与测试集上的量化结果",
        widths_cm=[4.9, 1.9, 1.9, 1.8, 1.7, 2.3, 2.0],
        font_size=7.8,
    )
    report.p(
        "注：HybridSpamNet 和 DistilBERT 为 3 个随机种子的均值±标准差，其余为单次运行；验证集 F1 为阈值调优后的值。"
        "LR 为 LogisticRegression；Hybrid + 类别加权 / Hybrid - 注意力为消融变体；Ensemble 为最终融合模型。",
        size=8.5,
        indent=False,
        color=GRAY,
    )
    report.figure("fig02_model_comparison.png", "图 6-1  不同模型测试集 F1 与 PR-AUC 对比", width_cm=15.5)
    report.p(
        "图 6-1 直观地显示了“强线性基线 + 强预训练模型”的格局：字符 n-gram 线性模型已经非常强，"
        "DistilBERT 的均值略低但 PR-AUC 很高，自建网络的方差更大、整体落后。"
        "这说明在 5k 级别的小规模文本分类中，高维稀疏特征与线性分类器往往是难以击败的强基线；"
        "神经网络的优势需要更多数据、预训练表示或更精细的正则化来释放。"
    )

    report.heading("6.2  最终融合模型的混淆矩阵", level=2)
    report.p(
        "表 6-1 中最终融合模型的详细测试指标为：准确率 0.9974、精确率 1.0000、召回率 0.9792、特异度 1.0000、"
        "F1 0.9895、ROC-AUC 1.0000、PR-AUC 0.9998。"
        "测试集共有 774 条样本（678 条 ham、96 条 spam），模型将 678 条 ham 全部判为 ham，将 96 条 spam 中的 94 条判为 spam，"
        "产生 0 个假正例和 2 个假反例，具体混淆矩阵如图 6-2 所示。"
    )
    report.figure("fig05_confusion_matrix.png", "图 6-2  最终融合模型的测试集混淆矩阵", width_cm=11.8)
    report.p(
        "测试集 F1 的 2000 次 bootstrap 95% 置信区间为 [0.9724, 1.0000]，bootstrap 均值为 0.9894。"
        "置信区间较宽，主要原因是阳性样本只有 96 条，且 2 条漏报已构成 2.08% 的召回率损失。"
    )

    report.heading("6.3  ROC/PR 曲线与阈值", level=2)
    report.p(
        "图 6-3 给出了字符 LinearSVC、DistilBERT、最终融合模型和 TextCNN 在测试集上的 ROC 与 Precision-Recall 曲线。"
        "四个模型的 ROC-AUC 都在 0.9987 以上，融合模型达到 1.0000；PR 曲线在低召回率区域差异更明显，"
        "字符 LinearSVC 和融合模型的 PR-AUC 分别达到 0.9999 和 0.9998。"
        "这再次说明该测试集上的排序能力已接近完美，剩余错误主要集中在极少数语义边界样本上。"
    )
    report.figure("fig04_roc_pr.png", "图 6-3  测试集 ROC 与 Precision-Recall 曲线", width_cm=15.5)
    report.p(
        "图 6-4 展示了融合模型在验证集上的阈值曲线。随着阈值升高，精确率上升而召回率下降；"
        "在阈值 0.480 附近 F1 达到最大（0.9735），验证精确率为 1.0000、召回率为 0.9485。"
        "该阈值由验证集选定，之后直接用于测试集，未在测试集上调整。"
    )
    report.figure("fig06_threshold_curve.png", "图 6-4  融合模型在验证集上的阈值曲线", width_cm=14.2)

    report.heading("6.4  错误样本分析", level=2)
    report.p(
        "最终融合模型在测试集上只有 2 条假反例，均为真实标签 spam 的短信，且 SVC、DistilBERT 和融合模型都未能正确召回。"
        "这两条短信的文本如表 6-2 所示。它们的共同特点是“看起来像正常内容、但带有推广目的”："
        "第一条是在个人网页上引流，第二条是俱乐部圣诞/跨年门票促销。短信中没有典型的“中奖”“免费”“回复号码”等强线索，"
        "模型给出的 spam 概率仅略高于 0.27/0.32，低于 0.48 的阈值。"
    )
    report.p(
        "进一步观察 DistilBERT 的错误可以发现，它还额外漏掉了带 “FREE” 和 “download” 的 TheMob 短信，"
        "而融合模型通过字符分支成功召回了这条样本。这说明两个分支确实具有互补性：DistilBERT 更依赖语义，"
        "字符分支对特定格式和关键词更敏感。另一方面，DistilBERT 把 “Total video converter free download...” 误判为 spam，"
        "而该短信实际是用户之间的正常讨论，这也说明“免费下载”类词汇存在天然的类别歧义。"
    )
    report.table(
        ["序号", "真实标签", "p(spam)", "短信文本（截断）", "分析"],
        [
            [
                "1",
                "spam",
                "0.2737",
                "Guess who am I?This is the first time I created a web page WWW.ASJESUS.COM read all I wrote...",
                "个人网页引流，缺少典型垃圾词，语义边界模糊",
            ],
            [
                "2",
                "spam",
                "0.3200",
                "Xmas & New Years Eve tickets are now on sale from the club... They're selling fast!",
                "线下活动售票促销，正常用语与广告意图混合",
            ],
        ],
        "表 6-2  最终模型的两个测试集漏报样本",
        widths_cm=[1.0, 1.5, 1.6, 8.0, 4.3],
        font_size=8.0,
    )
    report.p(
        "这两个例子提示，测试集上剩余的误差可能部分来自标注的主观性，而非模型没有学到规律。"
        "在没有更大规模标注数据或人工复核的情况下，继续在小测试集上调参数以追求 100% 准确率并不可取，"
        "这会带来过拟合风险。"
    )

    report.heading("6.5  可解释性分析", level=2)
    report.p(
        "图 6-5 展示了字符级 LinearSVC 的系数绝对值最大的字符 n-gram（把 char_wb 中带首尾空格的重复特征聚合后、去除了 <num>/<url> 占位符）。"
        "对垃圾短信贡献最大的片段包括 txt、win、won、top、text、150p、tone、your、std、mob、num、cha；"
        "这些片段对应“回复 TXT 参与”“WIN”“150p/min”收费标准、铃声下载等促销模板。"
        "对正常短信贡献最大的片段包括 my、me、but、way、no.、i'm、am、hi、can、got 等，反映日常对话的口语风格。"
    )
    report.figure("fig07_char_ngram_weights.png", "图 6-5  字符 TF-IDF–LinearSVC 的高权重字符 n-gram", width_cm=14.0)
    report.p(
        "从可解释性角度看，字符 n-gram 的优点是能捕获拼写变体、号码格式和组合符号；代价是特征本身可读性较差，"
        "需要像本图这样聚合后才能看清语义。DistilBERT 的注意力权重也能提供 token 级的解释，但本文的重点是两种范式的互补，"
        "因此没有在最终融合模型中额外引入注意力可视化。"
    )

    report.heading("6.6  统计检验与讨论", level=2)
    report.p(
        "测试集上，融合模型与字符 LinearSVC 的预测完全相同（McNemar p=1.0），因此二者的 F1 差异为 0；"
        "DistilBERT(seed=42) 与 LinearSVC 的 McNemar p=0.5，TextCNN 与 LinearSVC 的 p=0.375，均不显著（α=0.05）。"
        "这说明在 774 条测试样本上，现有模型之间的差异无法在统计上可靠区分。"
        "因此，本文的结论不是“融合模型显著优于所有基线”，而是：在严格隔离测试集的协议下，"
        "字符 n-gram LinearSVC 是一个极强的小数据基线；DistilBERT 提供了互补表示；"
        "验证集上的融合权重和阈值选择可以带来验证集收益，但测试集上的收益受样本量和标注噪声限制。"
    )
    report.p(
        "另一个值得讨论的现象是“复杂模型不一定在小数据上更好”。自建 HybridSpamNet 有 1.06M 参数，"
        "但测试 F1 的种子波动较大（均值 0.9385，标准差 0.0167），低于参数量更小的 TextCNN 和强线性模型。"
        "这符合小样本学习的经验：模型容量增大后，更容易拟合训练集噪声；而字符 n-gram 作为高维稀疏表示，"
        "在 3.6k 训练样本上反而提供了更稳定的归纳偏置。"
    )


def section_innovation(report: Report) -> None:
    report.heading("7  创新点与不足", level=1)
    report.heading("7.1  主要工作与创新点", level=2)
    report.bullet("面向短信场景的预处理：用 <url>、<email>、<num> 保留联系方式、金额和回复号码的格式信号，而不是简单删除。")
    report.bullet("多模型对比与概率融合：同时实现线性基线、TextCNN、BiGRU-Attention、混合网络和 DistilBERT，并用 Platt 校准 + 验证集权重搜索融合字符 n-gram 与预训练语义表示。")
    report.bullet("严格的实验协议：去重后再划分，所有超参数、阈值、校准和融合权重均只使用验证集，测试集只用于最终评估；同时报告 bootstrap 置信区间和 McNemar 检验。")
    report.bullet("工程化与可复现：保存数据集统计、训练曲线、检查点、预测、图表和 JSON 结果；提供数据下载、训练、融合、结果汇总、绘图和一键运行脚本。")
    report.bullet("针对小样本的分析：通过种子方差、注意力消融、类别加权和错误样本分析，解释为何强线性基线难以被超越，以及剩余错误与标注歧义的关系。")
    report.heading("7.2  不足与改进方向", level=2)
    report.bullet("数据规模与来源有限：仅使用 5,157 条英文短信，且来自公开语料，不能保证对中文短信、真实运营商流量或新出现的诈骗模板同样有效。")
    report.bullet("标签噪声与测试集大小：测试集只有 774 条、96 条 spam；剩余 2 条漏报可能是语义边界或标注主观性，置信区间仍然较宽。")
    report.bullet("模型体积与部署成本：DistilBERT 有 66.96M 参数，虽然可在 8 GB GPU 上运行，但若要部署到移动端或高并发场景，仍需蒸馏、量化或只保留线性分支。")
    report.bullet("融合提升有限：测试集上融合模型与 SVC 预测完全一致，验证集提升也可能是对有限验证集的过拟合；需要更大规模的验证集或交叉验证来估计融合权重。")
    report.bullet("特征与语种：字符 n-gram 依赖英文拼写；中文短信需要重新设计分词/字符粒度，并考虑表情、拼音缩写和变体字。")
    report.bullet("未覆盖概念漂移：垃圾短信模板会随时间变化，后续应加入时间划分、在线更新和阈值再校准机制。")
    report.p(
        "未来可以尝试：在更大规模、多语言短信上验证；使用轻量化的预训练模型或知识蒸馏；结合字符级 CNN 与子词表示；"
        "对预测概率进行温度缩放/等渗回归；以及在真实业务中引入人工复核和主动学习闭环。"
    )


def section_conclusion(report: Report) -> None:
    report.heading("8  结论", level=1)
    report.p(
        "本文围绕垃圾短信识别完成了从数据获取、清洗、划分、模型实现、训练调优到评估分析的完整实践。"
        "在去重后的 5,157 条 UCI 短信上，字符 TF-IDF + LinearSVC 是一个极强的小数据基线，测试 F1 为 0.9895；"
        "自建模型中 TextCNN 最好（测试 F1 0.9738），HybridSpamNet 的 3 种子均值为 0.9385，"
        "DistilBERT 的 3 种子均值为 0.9698。最终采用字符 LinearSVC 与 DistilBERT 的概率融合模型，"
        "验证集 F1 为 0.9735，测试集准确率 0.9974、精确率 1.0000、召回率 0.9792、F1 0.9895。"
    )
    report.p(
        "实验表明，在样本量有限、模板特征明显的英文短信任务上，字符 n-gram 特征的判别力非常强；"
        "预训练 Transformer 能提供不同的表示视角，但并不能自动超越强线性基线。"
        "所有实验均严格隔离测试集，报告了置信区间和统计检验；剩余 2 条测试错误具有明显的语义边界性。"
        "本文的代码、数据和实验产物可在公开仓库中复现，可作为后续中文短信过滤、鲁棒性评估和轻量化部署工作的基础。"
    )


def references(report: Report) -> None:
    report.heading("参考文献", level=1)
    refs = [
        "[1] Almeida T A, Hidalgo J M G, Yamakami A. Contributions to the Study of SMS Spam Filtering: New Collection and Results[C]//Proceedings of the 11th ACM Symposium on Document Engineering. 2011: 259-262.",
        "[2] UCI Machine Learning Repository. SMS Spam Collection Data Set[EB/OL]. https://archive.ics.uci.edu/dataset/228/sms+spam+collection, 2026-12-19.",
        "[3] Joachims T. Text Categorization with Support Vector Machines: Learning with Many Relevant Features[C]//Proceedings of the European Conference on Machine Learning. 1998: 137-142.",
        "[4] Kim Y. Convolutional Neural Networks for Sentence Classification[C]//Proceedings of EMNLP. 2014: 1746-1751.",
        "[5] Cho K, van Merriënboer B, Gulcehre C, et al. Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation[C]//Proceedings of EMNLP. 2014: 1724-1734.",
        "[6] Bahdanau D, Cho K, Bengio Y. Neural Machine Translation by Jointly Learning to Align and Translate[C]//International Conference on Learning Representations. 2015.",
        "[7] Sanh V, Debut L, Chaumond J, Wolf T. DistilBERT, a Distilled Version of BERT: Smaller, Faster, Cheaper and Lighter[J]. arXiv preprint arXiv:1910.01108, 2019.",
        "[8] Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine Learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825-2830.",
        "[9] Paszke A, Gross S, Massa F, et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library[C]//Advances in Neural Information Processing Systems. 2019.",
        "[10] Wolf T, Debut L, Sanh V, et al. Transformers: State-of-the-Art Natural Language Processing[C]//Proceedings of EMNLP: System Demonstrations. 2020: 38-45.",
        "[11] Platt J. Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods[M]//Advances in Large Margin Classifiers. MIT Press, 1999.",
        "[12] Efron B, Tibshirani R J. An Introduction to the Bootstrap[M]. New York: Chapman & Hall, 1993.",
        "[13] Dietterich T G. Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms[J]. Neural Computation, 1998, 10(7): 1895-1923.",
    ]
    for ref in refs:
        paragraph = report.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.left_indent = Pt(18)
        paragraph.paragraph_format.first_line_indent = Pt(-18)
        paragraph.paragraph_format.line_spacing = 1.25
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(ref)
        set_run_font(run, size=9.2)


def appendix(report: Report) -> None:
    report.heading("附录 A  代码仓库与复现说明", level=1)
    report.p(
        "代码仓库：",
        indent=False,
    )
    paragraph = report.doc.add_paragraph()
    paragraph.paragraph_format.first_line_indent = Pt(0)
    add_hyperlink(paragraph, REPO_URL, REPO_URL, size=10.5)
    report.p(
        "仓库包含原始数据与处理后的数据划分、数据统计、训练脚本、模型定义、预测脚本、实验日志、图表和 results.json。"
        "主要目录如下："
    )
    report.code(
        [
            "sms-spam-classification/",
            "├─ data/raw/                 # UCI 原始数据与 README",
            "├─ data/processed/           # 去重、划分后的 CSV、词表、统计 JSON",
            "├─ src/",
            "│  ├─ prepare_data.py        # 去重、分层划分、词表构建",
            "│  ├─ train_baselines.py     # 69 组 TF-IDF 基线",
            "│  ├─ train_neural.py        # TextCNN / BiGRU / Hybrid",
            "│  ├─ train_transformer.py   # DistilBERT 微调",
            "│  ├─ evaluate_ensemble.py   # 验证集融合与测试评估",
            "│  ├─ predict.py             # 推理 Demo",
            "│  ├─ compile_results.py     # 汇总 results.json",
            "│  ├─ make_figures.py        # 生成图表",
            "│  ├─ make_demo_video.py     # 生成演示视频",
            "├─ artifacts/",
            "│  ├─ checkpoints/           # 基线、神经模型和 DistilBERT 检查点",
            "│  ├─ metrics/               # 每次实验的 JSON 指标",
            "│  ├─ predictions/           # 验证/测试预测明细",
            "│  ├─ figures/               # 报告图表",
            "│  └─ logs/                  # 训练日志",
            "├─ report/                   # Word / PDF 报告",
            "├─ demo/                     # 22 秒演示视频与说明",
            "├─ scripts/                  # 下载、报告生成、演示视频等脚本",
            "├─ results.json              # 汇总结果",
            "├─ requirements.txt",
            "└─ README.md",
        ]
    )
    report.p("主要复现命令（PowerShell）：", indent=False, bold=True)
    report.code(
        [
            "python scripts/download_data.py",
            "python src/prepare_data.py",
            "python src/train_baselines.py",
            "python src/train_neural.py --model textcnn --tag textcnn --seed 42 --class-weight none",
            "python src/train_neural.py --model bigru_attention --tag bigru_attention --seed 42 --class-weight none",
            "python src/train_neural.py --model hybrid_noattn --tag hybrid_noattn --seed 42 --class-weight none",
            "python src/train_neural.py --model hybrid --tag hybrid_nw --seed 42 --class-weight none",
            "python src/train_neural.py --model hybrid --tag hybrid_nw --seed 43 --class-weight none",
            "python src/train_neural.py --model hybrid --tag hybrid_nw --seed 44 --class-weight none",
            "python src/train_neural.py --model hybrid --tag hybrid_cw --seed 42 --class-weight balanced",
            "python scripts/download_distilbert.py",
            "python src/train_transformer.py --seed 42 --tag distilbert --epochs 4 --patience 2 --save-checkpoint",
            "python src/train_transformer.py --seed 43 --tag distilbert --epochs 4 --patience 2",
            "python src/train_transformer.py --seed 44 --tag distilbert --epochs 4 --patience 2",
            "python src/evaluate_ensemble.py",
            "python src/compile_results.py",
            "python src/make_figures.py",
            "python scripts/build_report.py",
        ]
    )
    report.p(
        "说明：预训练基座和微调权重体积较大，Git 仓库保存代码、数据、结果、图表与基线模型；"
        "运行 scripts/download_distilbert.py 可下载 DistilBERT 基座，微调权重 distilbert_seed42.pt 发布在 "
        "GitHub Release v1.0-model 中，可用 scripts/download_checkpoint.py 下载；所有指标均可由同一脚本重新训练得到。"
    )
    paragraph = report.doc.add_paragraph()
    paragraph.paragraph_format.first_line_indent = Pt(0)
    run = paragraph.add_run("模型权重：")
    set_run_font(run, size=10)
    add_hyperlink(
        paragraph,
        "https://github.com/shengli-13/sms-spam-classification/releases/tag/v1.0-model",
        "https://github.com/shengli-13/sms-spam-classification/releases/tag/v1.0-model",
        size=10,
    )
    report.heading("附录 B  推理示例", level=1)
    report.p(
        "使用 src/predict.py 对以下真实模型可复现的示例进行推理，结果如表 B-1 所示："
    )
    report.table(
        ["短信", "预测", "p(spam)", "p_SVC", "p_DistilBERT"],
        [
            ["FREE entry! Call 09061701461 now to claim your £1000 prize.", "垃圾短信", "0.9982", "1.0000", "0.9950"],
            ["Can you pick me up at 6? I'll be outside the station.", "正常短信", "0.0053", "0.0053", "0.0053"],
            ["Congratulations, you have won a holiday. Reply WIN to 80086.", "垃圾短信", "0.9931", "0.9945", "0.9905"],
            ["I'll be home late tonight, don't wait for me.", "正常短信", "0.0031", "0.0033", "0.0027"],
        ],
        "表 B-1  最终融合模型的推理示例",
        widths_cm=[9.0, 2.0, 1.7, 1.7, 2.3],
        font_size=8.2,
    )
    report.p(
        "上述脚本的输出格式为：[类别] p(spam)=... (SVC=..., DistilBERT=...)，并支持 --json 输出，便于后续接入通知过滤或审核系统。"
    )
    report.heading("附录 C  说明", level=1)
    report.p(
        "本报告中的全部数值均来自本机真实训练与评估产物；所有模型均在本机训练，未使用在线 API 进行预测。"
        "PyTorch、scikit-learn 和 Hugging Face Transformers 为公开库，模型网络、数据处理、训练/评估/融合和报告代码为本项目自主实现；"
        "数据集来自 UCI SMS Spam Collection[1,2]。"
    )
    report.heading("附录 D  演示视频", level=1)
    report.p(
        "为便于展示，项目基于真实推理输出和测试集指标生成了一个 22 秒、1920×1080、H.264 的无声音演示视频："
        "demo/demo.mp4。视频依次展示题目与模型概览、两条真实短信的推理结果、最终融合模型的核心指标和仓库信息。"
        "基础题不强制要求视频，因此该视频作为可选补充材料；其生成脚本为 scripts/make_demo_video.py，可直接复现。"
    )
    poster = FIGURES / "fig10_demo_poster.png"
    if poster.exists():
        report.figure("fig10_demo_poster.png", "图 D-1  演示视频画面（最终模型指标）", width_cm=15.0)
    else:
        report.p("（演示视频画面未随本报告生成，可运行 scripts/make_demo_video.py 后重新生成。）", indent=False)
    report.p(
        "视频中的垃圾短信示例 p(spam)=0.9982，正常短信示例 p(spam)=0.0053，均为 src/predict.py 的真实输出；"
        "画面中的 F1、准确率、精确率和召回率来自测试集 774 条样本的一次最终评估。"
    )


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = Report()
    cover(report)
    abstract(report)
    section_background(report)
    section_dataset(report)
    section_models(report)
    section_experiment(report)
    section_optimization(report)
    section_results(report)
    section_innovation(report)
    section_conclusion(report)
    references(report)
    report.page_break()
    appendix(report)
    report.doc.save(DOCX_PATH)
    print(f"wrote {DOCX_PATH}")


if __name__ == "__main__":
    main()
