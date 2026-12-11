"""Helpers for editing the manuscript .docx in place with python-docx (formatting cloned from existing paragraphs)."""
import copy, re
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Pt, Inches, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.text.paragraph import Paragraph
from docx.table import Table


def text_of(el): return "".join(t.text or "" for t in el.iter(qn("w:t")))


def find_p(body, startswith):
    for el in body:
        if el.tag == qn("w:p") and text_of(el).strip().startswith(startswith): return el
    raise KeyError(startswith)


def _clear(p):
    for ch in list(p):
        if ch.tag != qn("w:pPr"): p.remove(ch)


def make_p(doc, template, parts, align=None, size=None, keep_next=False, space_after=None, space_before=None, indent_hanging=None):
    """New paragraph cloned from `template`. parts: str or list of (text, style) with style in '', 'b', 'i', 'bi', 'sup', 'sub'."""
    p = copy.deepcopy(template); rpr = None
    for r in template.iter(qn("w:r")):
        rpr = r.find(qn("w:rPr")); break
    _clear(p)
    for a in list(p.attrib):
        if "paraId" in a or "textId" in a: del p.attrib[a]
    par = Paragraph(p, None)
    if isinstance(parts, str): parts = [(parts, "")]
    for txt, st in parts:
        run = par.add_run(txt)
        if rpr is not None:
            new = copy.deepcopy(rpr); old = run._r.find(qn("w:rPr"))
            if old is not None: run._r.remove(old)
            run._r.insert(0, new)
        if "b" in st and st not in ("sub",): run.bold = True
        if "i" in st: run.italic = True
        if st == "sup": run.font.superscript = True
        if st == "sub": run.font.subscript = True
        if size: run.font.size = Pt(size)
    pf = par.paragraph_format
    if align == "center": pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if align == "left": pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if keep_next: pf.keep_with_next = True
    if space_after is not None: pf.space_after = Pt(space_after)
    if space_before is not None: pf.space_before = Pt(space_before)
    return p


def rich(s):
    """Parse light markup: **bold**, *italic* -> list of (text, style)."""
    out = []
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", s):
        if not tok: continue
        if tok.startswith("**"): out.append((tok[2:-2], "b"))
        elif tok.startswith("*"): out.append((tok[1:-1], "i"))
        else: out.append((tok, ""))
    return out


def _border(el, **kw):
    b = el.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); later = None
        for tag in ("shd", "noWrap", "tcMar", "textDirection", "tcFitText", "vAlign", "hideMark"):
            later = el.find(qn("w:" + tag))
            if later is not None: break
        if later is not None: later.addprevious(b)
        else: el.append(b)
    for edge, val in kw.items():
        e = b.find(qn("w:" + edge))
        if e is None: e = OxmlElement("w:" + edge); b.append(e)
        e.set(qn("w:val"), "single" if val else "nil"); e.set(qn("w:sz"), str(val or 0)); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
    order = ["top", "left", "bottom", "right", "insideH", "insideV"]
    kids = sorted(list(b), key=lambda c: order.index(c.tag.split("}")[1]))
    for c in kids: b.remove(c)
    for c in kids: b.append(c)


def make_table(doc, header, rows, widths, font=8.5, align_first="left", bold_rows=(), rule_rows=(), header_rows=1):
    """Three-line (booktabs-style) table. header: list or list of lists; rows: list of lists of str. widths in inches."""
    headers = header if isinstance(header[0], (list, tuple)) else [header]
    n, m = len(headers) + len(rows), len(widths)
    t = doc.add_table(rows=n, cols=m); t.autofit = False
    tbl = t._tbl; tblPr = tbl.tblPr
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed")
    jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "center")
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement("w:" + side); e.set(qn("w:w"), "50"); e.set(qn("w:type"), "dxa"); mar.append(e)
    for old_jc in tblPr.findall(qn("w:jc")): tblPr.remove(old_jc)
    tblW = tblPr.find(qn("w:tblW")); look = tblPr.find(qn("w:tblLook"))
    if tblW is not None: tblW.addnext(jc)
    else: tblPr.insert(0, jc)
    for old_lay in tblPr.findall(qn("w:tblLayout")): tblPr.remove(old_lay)
    if look is not None: look.addprevious(lay); look.addprevious(mar)
    else: tblPr.append(lay); tblPr.append(mar)
    allrows = [list(h) for h in headers] + [list(r) for r in rows]
    for i, row in enumerate(allrows):
        tr = t.rows[i]
        trPr = tr._tr.get_or_add_trPr(); trPr.append(OxmlElement("w:cantSplit"))
        if i < len(headers): trPr.append(OxmlElement("w:tblHeader"))
        for j in range(m):
            cell = tr.cells[j]; cell.width = Inches(widths[j]); val = row[j] if j < len(row) else ""
            par = cell.paragraphs[0]; pf = par.paragraph_format; pf.space_after = Pt(1); pf.space_before = Pt(1); pf.line_spacing = 1.0
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and align_first == "left") else WD_ALIGN_PARAGRAPH.CENTER
            for k, (txt, st) in enumerate(rich(str(val))):
                run = par.add_run(txt); run.font.size = Pt(font); run.font.name = "Times New Roman"
                run._r.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Times New Roman")
                run.bold = (i < len(headers)) or ("b" in st) or (i - len(headers) in bold_rows); run.italic = "i" in st
            tcPr = cell._tc.get_or_add_tcPr()
            va = OxmlElement("w:vAlign"); va.set(qn("w:val"), "center"); tcPr.append(va)
            kw = dict(left=0, right=0, insideV=0)
            if i == 0: kw["top"] = 12
            if i == len(headers) - 1: kw["bottom"] = 6
            if i == n - 1: kw["bottom"] = 12
            if (i - len(headers)) in rule_rows: kw["top"] = 4
            _border(tcPr, **kw)
    return tbl


def merge_header(tbl_el, row, c0, c1, underline=True):
    """Horizontally merge header cells c0..c1 (inclusive) in row index `row` and draw a spanner rule beneath."""
    t = Table(tbl_el, None); a = t.cell(row, c0); b = t.cell(row, c1); txt = a.text; bold_size = None
    m = a.merge(b)
    for p in m.paragraphs[1:]:
        if not p.text.strip(): p._p.getparent().remove(p._p)
    m.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if underline: _border(m._tc.get_or_add_tcPr(), bottom=4)


def picture_p(doc, template, path, width_in=6.5):
    p = copy.deepcopy(template); _clear(p)
    for a in list(p.attrib):
        if "paraId" in a or "textId" in a: del p.attrib[a]
    par = Paragraph(p, doc._body); par.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.keep_with_next = True; par.paragraph_format.space_after = Pt(4)
    par.add_run().add_picture(path, width=Inches(width_in))
    return p
