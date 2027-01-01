# -*- coding: utf-8 -*-
"""课程设计报告模板处理工具：模板清理/结构重组、目录页码回填、Word 导出 PDF。"""
import copy
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_docx import set_run_font


def _find_par(doc, predicate):
    for p in doc.paragraphs:
        if predicate(p):
            return p
    return None


def reset_template(template_path):
    """打开学校模板并清理正文占位内容，返回 (doc, toc_paragraphs, saved_section1_sectPr)。

    处理内容：
      * 封面的日期改为报告完成日期；
      * 评分表三行学生信息填入姓名 / 班级 / 学号后两位；
      * 删除“（以下大纲仅供参考…）”之后的全部大纲占位段落，保留分节符；
      * 暂存评分表（最后一个 section）的全部元素，待正文写入后再追加回去。
    """
    doc = Document(str(template_path))
    body = doc.element.body
    children = list(body.iterchildren())

    # ---- 1. 封面日期 ----
    date_p = _find_par(doc, lambda p: p.text.strip() == "2026年12月28日")
    if date_p is not None and date_p.runs:
        date_p.runs[0].text = "2027年1月1日"
        for r in date_p.runs[1:]:
            r.text = ""

    # ---- 2. 评分表学生信息 ----
    info_lines = [
        "学生姓名　廖子洋　　专业班级 大数据2301　　学号后两位 04",
        "学生姓名　贺林轩　　专业班级 大数据2301　　学号后两位 08",
        "学生姓名　李佳俊　　专业班级 大数据2301　　学号后两位 25",
    ]
    k = 0
    for p in doc.paragraphs:
        if p.text.strip().startswith("学生姓名__________专业班级_大数据230x_"):
            if k < len(info_lines) and p.runs:
                p.runs[0].text = info_lines[k]
                for r in p.runs[1:]:
                    r.text = ""
            k += 1

    # ---- 3. 定位目录、大纲占位、评分表 ----
    paras = doc.paragraphs
    outline_start = None
    section1_holder = None
    for p in paras:
        if "以下大纲仅供参考" in p.text:
            outline_start = p._p
            break
    if outline_start is None:
        raise RuntimeError("模板中未找到大纲占位标记“（以下大纲仅供参考…）”")
    idx0 = children.index(outline_start)
    # 从大纲起点向后找到含 sectPr 的段落（它结束正文所在分节），其后的内容都是评分表
    for el in children[idx0:]:
        if el.tag == qn("w:p"):
            ppr = el.find(qn("w:pPr"))
            if ppr is not None and ppr.find(qn("w:sectPr")) is not None:
                section1_holder = el
                break
    if section1_holder is None:
        raise RuntimeError("模板中未找到正文分节的 sectPr")
    idx1 = children.index(section1_holder)
    sectPr1 = copy.deepcopy(section1_holder.find(qn("w:pPr")).find(qn("w:sectPr")))

    # 评分表 = 分节符段落之后、body 末尾 sectPr 之前的全部元素
    score_sheet_elements = [el for el in children[idx1 + 1:] if el.tag != qn("w:sectPr")]
    # 删除大纲占位段落（outline_start .. 分节符段落）
    for el in children[idx0:idx1 + 1]:
        body.remove(el)
    # 暂存并移除评分表元素（最后再追加）
    for el in score_sheet_elements:
        body.remove(el)

    # ---- 4. 目录条目（toc 1 / toc 3 样式段落）----
    toc_entries = []
    for p in doc.paragraphs:
        if p.style is not None and p.style.name in ("toc 1", "toc 3"):
            toc_entries.append(p)
    doc._saved_sectPr1 = sectPr1
    doc._score_sheet_elements = score_sheet_elements
    doc._toc_entries = toc_entries
    return doc


def finalize_template(doc):
    """正文写完后：追加正文分节符（含页脚 PAGE 域的分节属性），再把评分表原样接回。"""
    from docx.oxml import OxmlElement
    body = doc.element.body
    p = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    ppr.append(copy.deepcopy(doc._saved_sectPr1))
    p.append(ppr)
    body.insert(len(body) - 1, p)          # 插在 body 末尾 sectPr 之前
    for el in doc._score_sheet_elements:
        body.insert(len(body) - 1, el)


def toc_titles(doc):
    """返回目录条目对应的标题文本列表（按目录顺序）。"""
    out = []
    for p in doc._toc_entries:
        runs = p.runs
        # 结构：[标题][tab][页码]
        title = "".join(r.text for r in runs[:-1]).replace("\t", "").strip()
        out.append(title)
    return out


def set_toc_pages(doc, pages):
    """把目录条目最后的页码 run 改写为 pages 中给出的页码。"""
    for p, page in zip(doc._toc_entries, pages):
        runs = p.runs
        target = None
        for r in reversed(runs):
            if r.text.strip().isdigit():
                target = r
                break
        if target is None:
            target = p.add_run()
            set_run_font(target, 12, bold=True)
        target.text = str(page)


def docx_to_pdf(docx_path, pdf_path, retries=4, wait_sec=2.5):
    """用本机 Microsoft Word（COM 接口）把 docx 导出为 PDF。失败时抛出带说明的异常。

    Word COM 在连续快速开关文档时偶发“Word 未能引发事件”之类的瞬时错误，
    因此对打开失败做有限次重试，每次重试前等待片刻并重新创建 Word 实例。
    """
    import time
    import win32com.client
    docx_path = str(Path(docx_path).resolve())
    pdf_path = str(Path(pdf_path).resolve())
    last_err = None
    for attempt in range(retries):
        word = None
        try:
            word = win32com.client.DispatchEx("Word.Application")
            word.Visible = False
            word.DisplayAlerts = 0
            doc = word.Documents.Open(docx_path, ReadOnly=True)
            doc.ExportAsFixedFormat(pdf_path, 17)   # 17 = wdFormatPDF
            doc.Close(False)
            return pdf_path
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(wait_sec)
        finally:
            if word is not None:
                try:
                    word.Quit()
                except Exception:  # noqa: BLE001
                    pass
    raise RuntimeError(f"Microsoft Word 导出 PDF 失败（已重试 {retries} 次）：{last_err}") from last_err


def _norm(s):
    return re.sub(r"\s+", "", s or "")


def locate_heading_pages(pdf_path, titles):
    """在 PDF 中按字号定位每个标题所在页，返回 (正文页码列表, 正文起始绝对页索引)。

    标题字体：一级标题 15 pt、二级标题 12.5 pt（加粗）；正文 12 pt，因此只统计字号
    >= 12.3 pt 的文本行即可排除正文与目录页中的同名文字。正文页码从 1 起（与模板正文
    分节的页码设置一致）。正文起始页通过“第一个标题首次以标题字号出现的页面”确定。
    """
    import fitz
    doc = fitz.open(str(pdf_path))
    page_heads = []          # 每页的 (size, norm_text) 标题候选
    for page in doc:
        heads = []
        for blk in page.get_text("dict").get("blocks", []):
            for line in blk.get("lines", []):
                text = "".join(sp["text"] for sp in line["spans"])
                size = max((sp["size"] for sp in line["spans"]), default=0)
                if size >= 12.3 and _norm(text):
                    heads.append((size, _norm(text)))
        page_heads.append(heads)

    # 目录页：存在一条仅含“目录”的大字号标题
    toc_page = None
    for i, heads in enumerate(page_heads):
        if any(t == "目录" and s >= 15 for s, t in heads):
            toc_page = i
            break
    if toc_page is None:
        raise RuntimeError("未在导出的 PDF 中找到目录页")
    first_title = _norm(titles[0])

    def match(head_heads, nt):
        for s, t in head_heads:
            if nt and (t == nt or nt in t):
                return True
        return False

    body_start_abs = None
    for i in range(toc_page + 1, len(page_heads)):
        if any(s >= 14.5 and match([(s, t)], first_title) for s, t in page_heads[i]):
            body_start_abs = i
            break
    if body_start_abs is None:
        raise RuntimeError("未能在 PDF 中定位正文起始页")

    pages = []
    cursor = body_start_abs
    for t in titles:
        nt = _norm(t)
        found = None
        for pi in range(cursor, len(page_heads)):
            if match(page_heads[pi], nt):
                found = pi
                break
        if found is None:
            pages.append(pages[-1] if pages else 1)
        else:
            pages.append(found - body_start_abs + 1)      # 正文页码从 1 开始
            cursor = found
    doc.close()
    return pages, body_start_abs
