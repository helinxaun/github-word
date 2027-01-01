# -*- coding: utf-8 -*-
"""python-docx 排版辅助函数：字体、标题、段落、图片、三线表、代码块、公式图、页脚页码。"""
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BODY_ASCII = "Times New Roman"
BODY_EA = "宋体"
HEAD_EA = "宋体"
HEAD_EA_BOLD = "黑体"
CODE_ASCII = "Consolas"
ACCENT = "1B64BE"
TABLE_HEADER_BG = "DCE6F5"

ALIGN = {
    "left": WD_ALIGN_PARAGRAPH.LEFT,
    "center": WD_ALIGN_PARAGRAPH.CENTER,
    "right": WD_ALIGN_PARAGRAPH.RIGHT,
    "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
}


def set_run_font(run, size=12, bold=False, ascii_font=BODY_ASCII, ea_font=BODY_EA, color=None, italic=False):
    """设置单个 run 的中英文字体、字号、加粗、颜色。"""
    run.font.name = ascii_font
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), ea_font)
    rfonts.set(qn("w:cs"), ascii_font)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    return run


def add_rich_runs(p, text, size=12, ascii_font=BODY_ASCII, ea_font=BODY_EA, base_bold=False):
    """支持 **加粗** 标记的简单文本解析。"""
    parts = text.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        set_run_font(r, size, bold=(base_bold or i % 2 == 1), ascii_font=ascii_font, ea_font=ea_font)
    return p


def add_para(doc, text="", size=12, bold=False, align="justify", indent=True,
             space_before=0, space_after=3, line_spacing=1.38,
             ascii_font=BODY_ASCII, ea_font=BODY_EA, keep_with_next=False, color=None, left_indent=None):
    """正文段落：默认首行缩进 2 字符、两端对齐、1.38 倍行距；支持 **加粗** 标记。"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = ALIGN[align]
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    if indent:
        pf.first_line_indent = Pt(size * 2)
    if left_indent is not None:
        pf.left_indent = Pt(left_indent)
    if keep_with_next:
        pf.keep_with_next = True
    if text:
        if "**" in text and not bold:
            add_rich_runs(p, text, size=size, ascii_font=ascii_font, ea_font=ea_font)
        else:
            r = p.add_run(text)
            set_run_font(r, size, bold=bold, ascii_font=ascii_font, ea_font=ea_font, color=color)
    return p


def add_note(doc, text, size=9.5, align="left", space_after=8, space_before=0):
    """图表下方的注释/数据来源说明（小字号、灰色）。"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = ALIGN[align]
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.2
    if "**" in text:
        add_rich_runs(p, text, size=size)
    else:
        r = p.add_run(text)
        set_run_font(r, size, color="444444")
    return p


def _set_outline_level(p, level):
    """设置大纲级别，便于 Word 导航窗格识别标题层级。"""
    ppr = p._p.get_or_add_pPr()
    ol = OxmlElement("w:outlineLvl")
    ol.set(qn("w:val"), str(level))
    ppr.append(ol)


def _set_bottom_border(p, color="8EA9DB", sz=10):
    ppr = p._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(sz))
    bottom.set(qn("w:space"), "3")
    bottom.set(qn("w:color"), color)
    pbdr.append(bottom)
    ppr.append(pbdr)


def add_heading1(doc, text):
    """一级标题（章）：如 “一、 课程设计概述”。黑体 15 pt，带下边框。"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.space_before = Pt(16)
    pf.space_after = Pt(8)
    pf.line_spacing = 1.2
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, 15, bold=True, ea_font=HEAD_EA_BOLD, ascii_font="Times New Roman")
    _set_bottom_border(p)
    _set_outline_level(p, 0)
    return p


def add_heading2(doc, text):
    """二级标题（节）：如 “1.1 设计背景与意义”。黑体 12.5 pt。"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.space_before = Pt(10)
    pf.space_after = Pt(4)
    pf.line_spacing = 1.2
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, 12.5, bold=True, ea_font=HEAD_EA_BOLD, ascii_font="Times New Roman")
    _set_outline_level(p, 1)
    return p


def add_heading3(doc, text, space_before=6, space_after=2):
    """三级小标题（不进入目录）：如 “（1）数据划分”。"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.25
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, 12, bold=True)
    return p


def add_bullets(doc, items, size=11.5, prefix="", indent_left=24, align="left"):
    """项目列表：每条独立成段，悬挂缩进（含长命令/URL 的条目左对齐，避免两端对齐拉伸出大空隙）。"""
    for it in items:
        p = add_para(doc, f"{prefix}{it}" if prefix else it, size=size, indent=False, align=align)
        p.paragraph_format.left_indent = Pt(indent_left)
        p.paragraph_format.first_line_indent = Pt(-12)
    return doc


def add_caption(doc, text, before=2, after=8, keep_with_next=False, size=10.5):
    """图表题注。"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.15
    pf.keep_with_next = keep_with_next
    r = p.add_run(text)
    set_run_font(r, size, bold=False)
    return p


def add_figure(doc, img_path, caption, width_in=5.6, space_before=6):
    """居中插图 + 图题（图题在图下方）。"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(2)
    pf.line_spacing = 1.0
    pf.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))
    add_caption(doc, caption, before=2, after=8)
    return p


def add_formula(doc, img_path, width_in=1.6, space_before=2, space_after=4, number=None):
    """居中的公式图片（由 make_formula_assets.py 预先渲染）。"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.0
    run = p.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))
    if number:
        r = p.add_run(f"    ({number})")
        set_run_font(r, 10.5)
    return p


def _shade_cell(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def _set_cell_margins(table, top=40, bottom=40, left=70, right=70):
    tblpr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for k, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        e = OxmlElement(f"w:{k}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    tblpr.append(mar)


def add_table(doc, headers, rows, col_widths=None, font_size=10.5, header_bg=TABLE_HEADER_BG,
              col_align=None, first_col_left=False, header_font_size=None, space_after=8,
              bold_rows=None, row_fill=None):
    """插入网格表：表头浅蓝底、加粗、跨页重复；数据行禁止跨页拆行。

    col_widths 单位为英寸；col_align 为 'center' / 'left' 列表；bold_rows 为需要加粗的行号集合（0 起始）。
    """
    ncols = len(headers)
    table = doc.add_table(rows=1 + len(rows), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_cell_margins(table)
    bold_rows = set(bold_rows or [])

    if col_align is None:
        col_align = ["center"] * ncols
        if first_col_left:
            col_align[0] = "left"

    def fill_cell(cell, text, bold=False, align="center", size=font_size):
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        pf = p.paragraph_format
        pf.alignment = ALIGN[align]
        pf.space_before = Pt(0.5)
        pf.space_after = Pt(0.5)
        pf.line_spacing = 1.08
        lines = str(text).split("\n")
        for li, line in enumerate(lines):
            if li > 0:
                p = cell.add_paragraph()
                pf = p.paragraph_format
                pf.alignment = ALIGN[align]
                pf.space_before = Pt(0)
                pf.space_after = Pt(0)
                pf.line_spacing = 1.08
            if "**" in line:
                add_rich_runs(p, line, size=size, base_bold=bold)
            else:
                r = p.add_run(line)
                set_run_font(r, size, bold=bold)

    hsize = header_font_size or font_size
    for j, h in enumerate(headers):
        c = table.cell(0, j)
        fill_cell(c, h, bold=True, align="center", size=hsize)
        for hp in c.paragraphs:
            hp.paragraph_format.keep_with_next = True
        _shade_cell(c, header_bg)
    trpr = table.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trpr.append(th)

    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            fill_cell(table.cell(i, j), val, bold=(i - 1) in bold_rows, align=col_align[j], size=font_size)
            if row_fill and (i - 1) in row_fill:
                _shade_cell(table.cell(i, j), row_fill[i - 1])
        trpr_i = table.rows[i]._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        cant.set(qn("w:val"), "true")
        trpr_i.append(cant)

    # 行数较少的表格尽量整体保持在同页
    if len(rows) <= 7:
        for i in range(1, len(rows)):
            for c in table.rows[i].cells:
                for cp in c.paragraphs:
                    cp.paragraph_format.keep_with_next = True

    if col_widths:
        for j, w in enumerate(col_widths):
            for i in range(len(rows) + 1):
                table.cell(i, j).width = Inches(w)
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.0
    return table


def _shade_paragraph(p, fill="F5F6F8"):
    ppr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    ppr.append(shd)
    pbdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "18")
    left.set(qn("w:space"), "6")
    left.set(qn("w:color"), "8EA9DB")
    pbdr.append(left)
    ppr.append(pbdr)


def add_code_block(doc, code, font_size=8.3, space_after=8, max_keep_lines=32):
    """灰底左侧蓝条的代码块，每行一个段落；较短代码块整体不跨页。"""
    lines = code.strip("\n").split("\n")
    n = len(lines)
    for i, line in enumerate(lines):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        pf.line_spacing = Pt(font_size + 2.5)
        pf.left_indent = Pt(8)
        pf.right_indent = Pt(4)
        pf.keep_together = True
        if n <= max_keep_lines:
            pf.keep_with_next = i < n - 1
        _shade_paragraph(p)
        r = p.add_run(line if line else " ")
        set_run_font(r, font_size, ascii_font=CODE_ASCII, ea_font="宋体")
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.0


def add_page_number_footer(section, size=9):
    """在指定节的页脚居中写入 “— 第 X 页 —” 域。"""
    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in list(p.runs):
        r._element.getparent().remove(r._element)

    def add_text(t):
        run = p.add_run(t)
        set_run_font(run, size, color="666666")

    add_text("— 第 ")
    run = p.add_run()
    set_run_font(run, size, color="666666")
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(t)
    run._r.append(fld_end)
    add_text(" 页 —")
