"""Step 8 - write the manuscript: edits a copy of the protocol .docx in place (abstract, implementation section,
results with tables and figures, discussion, conclusions) and saves it next to the figure files."""
import os, copy, pickle, shutil
import numpy as np
from PIL import Image
import docx
from docx.oxml.ns import qn
from docx.shared import Pt
from common import *
from docx_helpers import *
import tables_spec as TS
import prose

Image.MAX_IMAGE_PIXELS = None
SRC = os.environ.get("IDS_PROTOCOL_DOCX", os.path.join(OUT_DIR, "Protocol1.docx"))  # the protocol template; DST = os.path.join(OUT_DIR, "Protocol1_manuscript.docx")
RES = pickle.load(open(os.path.join(CACHE, "results.pkl"), "rb"))
doc = docx.Document(SRC); body = doc.element.body
H1 = find_p(body, "2. Materials and Methods"); H2 = find_p(body, "2.1 Study Design"); BODY = find_p(body, "This study will employ")
T = prose.build(RES)                      # dict of text blocks

def h1(t): return make_p(doc, H1, t)
def h2(t): return make_p(doc, H2, t)
def para(t): return make_p(doc, BODY, rich(t))
def caption(label, t): return make_p(doc, BODY, [(label + " ", "b")] + rich(t), size=10, keep_next=label.startswith("Table"), align="left", space_after=4)
def note(t): return make_p(doc, BODY, rich(t), size=9, align="left", space_before=2, space_after=10)

def table(spec, font=7.5, total=6.5, **kw):
    head, rows, widths = spec[:3]; sc = total / sum(widths)
    tbl = make_table(doc, head, rows, [w * sc for w in widths], font=font, rule_rows=spec[3] if len(spec) > 3 else (), **kw)
    tbl.getparent().remove(tbl); return tbl

def figure(fname, max_h=7.6):
    path = os.path.join(FIG_DIR, fname + ".png"); w, h = Image.open(path).size
    return picture_p(doc, BODY, path, width_in=min(6.5, max_h * w / h))

FIG = {1: "Figure_01_window_artifact_leakage", 2: "Figure_02_roc_pr", 3: "Figure_03_per_class_recall", 4: "Figure_04_reliability",
       5: "Figure_05_asr_vs_budget", 6: "Figure_06_psca_grid_family", 7: "Figure_07_transfer_direct", 8: "Figure_08_lofo",
       9: "Figure_09_risk_coverage", 10: "Figure_10_abstention_effect"}
TAB = {1: TS.table1, 2: TS.table2, 3: TS.table3, 4: TS.table4, 5: TS.table5, 6: TS.table6}

def block(items):
    """items: list of ('h1'|'h2'|'p'|'tab'|'fig', payload) -> list of XML elements."""
    out = []
    for kind, x in items:
        if kind == "h1": out.append(h1(x))
        elif kind == "h2": out.append(h2(x))
        elif kind == "p": out.append(para(x))
        elif kind == "tab":
            out.append(caption(f"Table {x}.", T["tabcap"][x])); out.append(table(TAB[x](RES), font=T["tabfont"].get(x, 7.5))); out.append(note(T["tabnote"][x]))
        elif kind == "fig":
            out.append(figure(FIG[x])); out.append(caption(f"Figure {x}.", T["figcap"][x]))
    return out

def insert_before(anchor, els):
    for e in els: anchor.addprevious(e)

# ---- remove empty body-level paragraphs (spacing placeholders in the protocol)
for el in list(body):
    if el.tag == qn("w:p") and not text_of(el).strip() and not el.findall(".//" + qn("w:drawing")) and el.find(".//" + qn("w:sectPr")) is None:
        body.remove(el)

# ---- abstract
a = find_p(body, "1. Abstract"); runs = a.findall(qn("w:r"))
runs[0].find(qn("w:t")).text = "Abstract"
for r in runs[1:]: a.remove(r)
intro = find_p(body, "1. Introduction")
insert_before(intro, [para(t) for t in T["abstract"]] + [make_p(doc, BODY, [("Keywords: ", "b"), (T["keywords"], "")])])

# ---- methods addendum, results, discussion
res_p = find_p(body, "Results:")
insert_before(res_p, block(T["methods_addendum"]) + block(T["results"]) + block(T["discussion"]))
body.remove(res_p)
con_p = find_p(body, "Conclusion:")
insert_before(con_p, block(T["conclusions"]) + block(T["declarations"]))
body.remove(con_p)
ref_p = find_p(body, "References:"); ref_p.addprevious(h1("References")); body.remove(ref_p)

doc.core_properties.title = "Protocol-Constrained Adversarial Robustness, Unseen-Attack Generalization, and Risk-Controlled Abstention for Lightweight IoT Intrusion Detection"
doc.save(DST); print("saved", DST, round(os.path.getsize(DST) / 2**20, 1), "MB")

# ---- export the manuscript tables as CSV for reuse
import csv
for k, fn in TAB.items():
    spec = fn(RES)
    with open(os.path.join(TAB_DIR, f"Table{k}.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(spec[0])
        for r in spec[1]: w.writerow([str(c).replace("**", "").replace("\n", " ") for c in r])
