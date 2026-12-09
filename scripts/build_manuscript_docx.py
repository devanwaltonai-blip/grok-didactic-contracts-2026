"""Compile `manuscript/manuscript.md` + `figures/pub/fig1..4.png` into an APA-7 Word `.docx`
matching the exact visual and typographic style of the exemplar manuscript
(`Times New Roman` 12pt double-spaced, 1-inch margins, right-aligned running head + page
numbers, clean APA 3-rule tables with `#F4F6F9` header shading, indented bolded-phrase
excerpts, embedded 300-DPI `figures4papers` PNGs, and hanging-indent references).
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "manuscript" / "manuscript.md"
FIG_DIR = ROOT / "figures" / "pub"
OUT_DOCX = ROOT / "manuscript" / "Four_Tines_Three_Handles_Manuscript.docx"

FIGURE_MAP = {
    1: FIG_DIR / "fig1_domain_and_anti_topaze.png",
    2: FIG_DIR / "fig2_breach_outcomes_agency.png",
    3: FIG_DIR / "fig3_ena_markov_trajectories.png",
    4: FIG_DIR / "fig4_longitudinal_and_multimodel.png",
}

FONT_NAME = "Times New Roman"
RUNNING_HEAD = "FOUR TINES, THREE HANDLES"


# ---------------------------------------------------------------------------
# Low-level XML helpers matching the exemplar docx down to the twip
# ---------------------------------------------------------------------------
def set_run_font(run, *, size_pt: float = 12.0, bold: bool = False, italic: bool = False, color_hex: str | None = None, superscript: bool = False) -> None:
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if superscript:
        run.font.superscript = True
    if color_hex:
        run.font.color.rgb = RGBColor.from_string(color_hex)
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), FONT_NAME)


def set_para_spacing(p, *, before_dxa: int = 0, after_dxa: int = 0, line_dxa: int = 480) -> None:
    pPr = p._p.get_or_add_pPr()
    spc = pPr.find(qn("w:spacing"))
    if spc is None:
        spc = OxmlElement("w:spacing")
        pPr.append(spc)
    if before_dxa:
        spc.set(qn("w:before"), str(before_dxa))
    spc.set(qn("w:after"), str(after_dxa))
    spc.set(qn("w:line"), str(line_dxa))
    spc.set(qn("w:lineRule"), "auto")


def set_para_indent(p, *, left_dxa: int = 0, first_line_dxa: int = 0, hanging_dxa: int = 0) -> None:
    pPr = p._p.get_or_add_pPr()
    ind = pPr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        pPr.append(ind)
    if left_dxa:
        ind.set(qn("w:left"), str(left_dxa))
    if first_line_dxa:
        ind.set(qn("w:firstLine"), str(first_line_dxa))
    if hanging_dxa:
        ind.set(qn("w:hanging"), str(hanging_dxa))


def set_keep_next(p) -> None:
    pPr = p._p.get_or_add_pPr()
    if pPr.find(qn("w:keepNext")) is None:
        pPr.append(OxmlElement("w:keepNext"))


def set_page_break_before(p) -> None:
    pPr = p._p.get_or_add_pPr()
    if pPr.find(qn("w:pageBreakBefore")) is None:
        pPr.append(OxmlElement("w:pageBreakBefore"))


def set_outline_level(p, lvl: int) -> None:
    pPr = p._p.get_or_add_pPr()
    ol = OxmlElement("w:outlineLvl")
    ol.set(qn("w:val"), str(lvl))
    pPr.append(ol)


def configure_header(section) -> None:
    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_para_spacing(p, before_dxa=0, after_dxa=0, line_dxa=240)

    r1 = p.add_run(f"{RUNNING_HEAD}     ")
    set_run_font(r1, size_pt=10.0, color_hex="555555")

    # Word PAGE field
    for tag_xml in [
        f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>',
        f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>',
        f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>',
    ]:
        r = p.add_run()
        set_run_font(r, size_pt=10.0, color_hex="555555")
        r._r.append(parse_xml(tag_xml))

    r_num = p.add_run("1")
    set_run_font(r_num, size_pt=10.0, color_hex="555555")

    r_end = p.add_run()
    set_run_font(r_end, size_pt=10.0, color_hex="555555")
    r_end._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))


# ---------------------------------------------------------------------------
# Inline Markdown + LaTeX-to-APA-7 rich run emitter
# ---------------------------------------------------------------------------
LATEX_REPL = [
    (r"\chi^2", "χ^2"),
    (r"\chi", "χ"),
    (r"\alpha", "α"),
    (r"\kappa", "κ"),
    (r"\rho", "ρ"),
    (r"\Delta", "Δ"),
    (r"\leftrightarrow", "↔"),
    (r"\times", "×"),
    (r"\ge", "≥"),
    (r"\le", "≤"),
    (r"\approx", "≈"),
    (r"\pm", "±"),
    (r"\%", "%"),
]

# Statistical symbols italicized in APA-7
STAT_ITALIC_RE = re.compile(r"\b(N|n|M|SD|SE|df|p|t|F|d|V|r|R)\b")


def emit_math_runs(p, expr: str, *, size_pt: float, base_bold: bool, base_italic: bool) -> None:
    """Render an inline LaTeX math span into clean APA-7 Unicode + italicized stat vars + superscripts."""
    s = expr.strip()
    for src, dst in LATEX_REPL:
        s = s.replace(src, dst)
    # Replace minus sign before digits with true Unicode minus
    s = re.sub(r"(?<![A-Za-z0-9])-(?=\d|\.)", "−", s)

    # Split on superscripts: ^{...} or ^2
    parts = re.split(r"(\^\{[^}]+\}|\^[0-9\-\*]+)", s)
    for part in parts:
        if not part:
            continue
        if part.startswith("^"):
            sup_txt = part[2:-1] if part.startswith("^{") else part[1:]
            sup_txt = sup_txt.replace("-", "−")
            r = p.add_run(sup_txt)
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=False, superscript=True)
            continue

        # Italicize APA statistical letters (p, t, d, V, N, n, M, SD, df)
        pos = 0
        for m in STAT_ITALIC_RE.finditer(part):
            if m.start() > pos:
                r = p.add_run(part[pos : m.start()])
                set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic)
            r = p.add_run(m.group(0))
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=True)
            pos = m.end()
        if pos < len(part):
            r = p.add_run(part[pos:])
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic)


INLINE_TOKEN_RE = re.compile(
    r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\$[^$]+\$)"
)


def add_formatted_runs(p, text: str, *, size_pt: float = 12.0, base_bold: bool = False, base_italic: bool = False) -> None:
    pos = 0
    for m in INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            add_formatted_runs(p, inner, size_pt=size_pt, base_bold=True, base_italic=base_italic)
        elif tok.startswith("*") and tok.endswith("*"):
            inner = tok[1:-1]
            add_formatted_runs(p, inner, size_pt=size_pt, base_bold=base_bold, base_italic=True)
        elif tok.startswith("`") and tok.endswith("`"):
            # Render handles/model IDs cleanly in Times New Roman (no Courier jump in APA-7)
            r = p.add_run(tok[1:-1])
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic)
        elif tok.startswith("$") and tok.endswith("$"):
            emit_math_runs(p, tok[1:-1], size_pt=size_pt, base_bold=base_bold, base_italic=base_italic)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic)


# ---------------------------------------------------------------------------
# APA Three-Rule Table builder matching exemplar XML exact specs
# ---------------------------------------------------------------------------
def add_apa_table(doc: Document, md_lines: list[str]) -> None:
    rows_raw = []
    aligns = []
    for idx, line in enumerate(md_lines):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if idx == 1 and all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            for c in cells:
                if c.startswith(":") and c.endswith(":"):
                    aligns.append(WD_ALIGN_PARAGRAPH.CENTER)
                elif c.endswith(":"):
                    aligns.append(WD_ALIGN_PARAGRAPH.RIGHT)
                else:
                    aligns.append(WD_ALIGN_PARAGRAPH.LEFT)
            continue
        rows_raw.append(cells)

    if not rows_raw:
        return

    ncols = len(rows_raw[0])
    if len(aligns) < ncols:
        aligns.extend([WD_ALIGN_PARAGRAPH.LEFT] * (ncols - len(aligns)))

    # Compute sensible column widths summing to 9360 dxa (6.5 in)
    total_w = 9360
    if ncols == 4:
        col_widths = [2500, 1400, 2100, 3360] if "Operational" in " ".join(rows_raw[0]) else [3560, 1930, 1935, 1935]
    elif ncols == 5:
        if "Google" in " ".join(rows_raw[0]):
            col_widths = [2760, 1850, 1580, 1585, 1585]
        else:
            col_widths = [3360, 1400, 1550, 1650, 1400]
    elif ncols == 6:
        col_widths = [2560, 1250, 1250, 1250, 1650, 1400]
    else:
        col_widths = [total_w // ncols] * ncols

    tbl = doc.add_table(rows=len(rows_raw), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Exact exemplar tblPr borders & cell margins
    tblPr = tbl._tbl.tblPr
    for old in list(tblPr):
        if old.tag in (qn("w:tblW"), qn("w:tblBorders"), qn("w:tblLayout"), qn("w:tblCellMar"), qn("w:tblInd")):
            tblPr.remove(old)

    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_w}" w:type="dxa"/>'))
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="12" w:space="0" w:color="1A1A1A"/>'
            f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1A1A1A"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
            f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            f"</w:tblBorders>"
        )
    )
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    tblPr.append(
        parse_xml(
            f'<w:tblCellMar {nsdecls("w")}>'
            f'<w:top w:w="58" w:type="dxa"/><w:left w:w="90" w:type="dxa"/>'
            f'<w:bottom w:w="58" w:type="dxa"/><w:right w:w="90" w:type="dxa"/>'
            f"</w:tblCellMar>"
        )
    )

    keep_whole = len(rows_raw) <= 10  # Keep compact tables (Tables 3, 5) whole on one page
    for r_idx, row_vals in enumerate(rows_raw):
        tr = tbl.rows[r_idx]._tr
        trPr = tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))

        # Detect subtle group subheader row (first cell italic, rest empty)
        is_subheader = r_idx > 0 and all(c == "" for c in row_vals[1:])
        for c_idx in range(ncols):
            val = row_vals[c_idx] if c_idx < len(row_vals) else ""
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            tcPr = cell._tc.get_or_add_tcPr()
            for old in list(tcPr):
                if old.tag in (qn("w:tcW"), qn("w:tcBorders"), qn("w:shd")):
                    tcPr.remove(old)
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{col_widths[c_idx]}" w:type="dxa"/>'))

            if r_idx == 0:
                tcPr.append(
                    parse_xml(
                        f'<w:tcBorders {nsdecls("w")}>'
                        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1A1A1A"/>'
                        f"</w:tcBorders>"
                    )
                )
                tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="F4F6F9"/>'))
            elif is_subheader:
                tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="FAFAFC"/>'))

            p = cell.paragraphs[0]
            p.alignment = aligns[c_idx] if r_idx > 0 else (WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else aligns[c_idx])
            set_para_spacing(p, before_dxa=0, after_dxa=0, line_dxa=250)
            # Glue subheader rows to following row, and keep compact tables + their Note together
            if is_subheader and r_idx > 2:
                set_page_break_before(p)
            if is_subheader or (keep_whole and r_idx < len(rows_raw) - 1) or r_idx == len(rows_raw) - 1:
                set_keep_next(p)
            add_formatted_runs(p, val, size_pt=9.5 if ncols >= 5 else 10.0, base_bold=(r_idx == 0))


# ---------------------------------------------------------------------------
# Main Markdown -> APA-7 Docx Builder
# ---------------------------------------------------------------------------
def build_docx() -> None:
    text = MD_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()

    doc = Document()
    # Configure Normal style defaults
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(12)

    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.header_distance = Inches(0.5)
    section.footer_distance = Inches(0.5)
    configure_header(section)

    title_text = ""
    in_references = False
    in_abstract = False
    started_body = False

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # 1. Title line (# ...)
        if stripped.startswith("# ") and not title_text:
            title_text = stripped[2:].strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_para_spacing(p, before_dxa=720, after_dxa=240, line_dxa=360)
            add_formatted_runs(p, title_text, size_pt=14.0, base_bold=True)
            i += 1
            continue

        # Title page metadata lines
        if stripped.startswith("[Author Name"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_para_spacing(p, before_dxa=0, after_dxa=120, line_dxa=360)
            add_formatted_runs(p, stripped, size_pt=12.0)
            i += 1
            continue

        if stripped.startswith("[Institutional Affiliation"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_para_spacing(p, before_dxa=0, after_dxa=360, line_dxa=360)
            add_formatted_runs(p, stripped, size_pt=12.0, base_italic=True)
            i += 1
            continue

        if stripped.startswith("**Running Head:**"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_para_spacing(p, before_dxa=0, after_dxa=240, line_dxa=360)
            add_formatted_runs(p, stripped.replace("**Running Head:**", "Running Head:"), size_pt=11.0, base_bold=True)
            i += 1
            continue

        # 2. Level-2 Markdown headings (## Abstract, ## 1. Introduction, ## References, etc.)
        if stripped.startswith("## "):
            heading = stripped[3:].strip()
            if heading == "Abstract":
                in_abstract = True
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                set_page_break_before(p)
                set_keep_next(p)
                set_outline_level(p, 0)
                set_para_spacing(p, before_dxa=0, after_dxa=0, line_dxa=480)
                add_formatted_runs(p, "Abstract", size_pt=12.0, base_bold=True)
                i += 1
                continue
            elif heading == "References":
                in_abstract = False
                in_references = True
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                set_page_break_before(p)
                set_keep_next(p)
                set_outline_level(p, 0)
                set_para_spacing(p, before_dxa=0, after_dxa=60, line_dxa=480)
                add_formatted_runs(p, "References", size_pt=12.0, base_bold=True)
                i += 1
                continue
            else:
                in_abstract = False
                in_references = False
                if not started_body:
                    # Repeat paper title centered at top of Page 3 (APA-7 & exemplar exact match)
                    pt = doc.add_paragraph()
                    pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    set_page_break_before(pt)
                    set_keep_next(pt)
                    set_para_spacing(pt, before_dxa=0, after_dxa=120, line_dxa=480)
                    add_formatted_runs(pt, title_text, size_pt=12.0, base_bold=True)
                    started_body = True

                p = doc.add_paragraph()
                set_keep_next(p)
                set_outline_level(p, 0)
                set_para_spacing(p, before_dxa=240, after_dxa=60, line_dxa=480)
                add_formatted_runs(p, heading, size_pt=12.0, base_bold=True)
                i += 1
                continue

        # 3. Level-3 Markdown headings (### 2.1 ...)
        if stripped.startswith("### "):
            heading = stripped[4:].strip()
            p = doc.add_paragraph()
            set_keep_next(p)
            set_outline_level(p, 1)
            set_para_spacing(p, before_dxa=180, after_dxa=40, line_dxa=480)
            add_formatted_runs(p, heading, size_pt=12.0, base_bold=True)
            i += 1
            continue

        # 4. Level-4 Markdown headings (#### ...)
        if stripped.startswith("#### "):
            heading = stripped[5:].strip()
            p = doc.add_paragraph()
            set_keep_next(p)
            set_outline_level(p, 2)
            set_para_spacing(p, before_dxa=140, after_dxa=40, line_dxa=480)
            add_formatted_runs(p, heading, size_pt=12.0, base_bold=True, base_italic=True)
            i += 1
            continue

        # 5. Keywords line on Abstract page
        if stripped.startswith("**Keywords:**"):
            p = doc.add_paragraph()
            set_para_spacing(p, before_dxa=120, after_dxa=0, line_dxa=480)
            set_para_indent(p, first_line_dxa=720)
            rest = stripped[len("**Keywords:**") :].strip()
            r_kw = p.add_run("Keywords: ")
            set_run_font(r_kw, size_pt=12.0, bold=False, italic=True)
            add_formatted_runs(p, rest, size_pt=12.0)
            i += 1
            continue

        # 6. APA Table / Figure Labels (**Table N** / **Figure N**)
        if re.fullmatch(r"\*\*(Table|Figure)\s+\d+\*\*", stripped):
            lbl = stripped.strip("*")
            p = doc.add_paragraph()
            set_keep_next(p)
            set_para_spacing(p, before_dxa=180, after_dxa=40, line_dxa=360)
            add_formatted_runs(p, lbl, size_pt=12.0, base_bold=True)
            # Check next non-empty line for italic caption title
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n and lines[j].strip().startswith("*") and lines[j].strip().endswith("*"):
                pt = doc.add_paragraph()
                set_keep_next(pt)
                set_para_spacing(pt, before_dxa=0, after_dxa=80, line_dxa=360)
                add_formatted_runs(pt, lines[j].strip()[1:-1], size_pt=12.0, base_italic=True)
                i = j + 1
                continue
            i += 1
            continue

        # 7. Figure insertion markers ([Insert Figure N about here])
        m_fig = re.fullmatch(r"\[Insert Figure (\d+) about here\]", stripped)
        if m_fig:
            fig_num = int(m_fig.group(1))
            fig_path = FIGURE_MAP[fig_num]
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_keep_next(p)
            set_para_spacing(p, before_dxa=100, after_dxa=100, line_dxa=240)
            run = p.add_run()
            run.add_picture(str(fig_path), width=Inches(6.45))
            i += 1
            continue

        # 8. Markdown Tables
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            add_apa_table(doc, tbl_lines)
            continue

        # 9. Table / Figure Note paragraphs (*Note.* ...)
        if stripped.startswith("*Note.*"):
            p = doc.add_paragraph()
            set_para_spacing(p, before_dxa=60, after_dxa=140, line_dxa=280)
            add_formatted_runs(p, stripped, size_pt=10.0)
            i += 1
            continue

        # 10. Blockquoted verbatim Excerpts (> ...) matching exemplar indented double-spaced style
        if stripped.startswith(">"):
            while i < n and lines[i].strip().startswith(">"):
                qtxt = lines[i].strip()[1:].strip()
                if qtxt:
                    p = doc.add_paragraph()
                    set_para_spacing(p, before_dxa=0, after_dxa=0, line_dxa=480)
                    set_para_indent(p, left_dxa=720)
                    if qtxt.startswith("**Excerpt"):
                        set_keep_next(p)
                    add_formatted_runs(p, qtxt, size_pt=12.0)
                i += 1
            continue

        # 11. Numbered Research Question list items (1. **RQ1...**)
        if re.match(r"^\d+\.\s+\*\*RQ\d+", stripped):
            p = doc.add_paragraph()
            set_para_spacing(p, before_dxa=0, after_dxa=0, line_dxa=480)
            set_para_indent(p, left_dxa=720, hanging_dxa=360)
            add_formatted_runs(p, stripped, size_pt=12.0)
            i += 1
            continue

        # 12. References entries (hanging indent 0.5 in, double-spaced, after=60)
        if in_references:
            p = doc.add_paragraph()
            set_para_spacing(p, before_dxa=0, after_dxa=60, line_dxa=480)
            set_para_indent(p, left_dxa=720, hanging_dxa=720)
            add_formatted_runs(p, stripped, size_pt=12.0)
            i += 1
            continue

        # 13. Abstract body paragraph (unindented, double-spaced)
        if in_abstract:
            p = doc.add_paragraph()
            set_para_spacing(p, before_dxa=0, after_dxa=0, line_dxa=480)
            add_formatted_runs(p, stripped, size_pt=12.0)
            i += 1
            continue

        # 14. Standard Body Paragraph (0.5 in first-line indent, double-spaced)
        p = doc.add_paragraph()
        set_para_spacing(p, before_dxa=0, after_dxa=0, line_dxa=480)
        set_para_indent(p, first_line_dxa=720)
        add_formatted_runs(p, stripped, size_pt=12.0)
        i += 1

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Built APA-7 manuscript successfully: {OUT_DOCX}")
    print(f"Paragraphs: {len(doc.paragraphs)}, Tables: {len(doc.tables)}")


if __name__ == "__main__":
    build_docx()
