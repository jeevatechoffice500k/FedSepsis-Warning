"""Build a journal-style .docx from Markdown with pandoc, then fix the layout.

- Equations: pandoc writes LaTeX display math as native Word (OMML) equations. Each display
  equation is turned into a centred equation with its number "(n)" right-aligned on the
  same line (tab stops), numbered 1, 2, 3, ... through the whole document.
- References: --citeproc with paper/numeric.csl gives [1], [2], ... in order of first citation.
- Tables: three-line style (top and bottom rules, rule under the header), 10 pt text.
- Page: A4, 2.54 cm margins, Times New Roman 12 pt.

Usage: python scripts/build_docx.py paper/manuscript.md paper/J1_manuscript.docx [--no-eqnum]
"""
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "paper"
REF = P / "reference.docx"
TEXT_W = 11906 - 2 * 1440            # A4 width minus margins, in twips
FONT = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman" w:cs="Times New Roman"/>'


def make_reference() -> None:
    tmp = P / "_ref_default.docx"
    subprocess.run(["pandoc", "-o", str(tmp), "--print-default-data-file", "reference.docx"], check=True)
    with zipfile.ZipFile(tmp) as zin, zipfile.ZipFile(REF, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                s = data.decode("utf8")
                s = re.sub(r'<w:rFonts [^>]*/>', FONT, s)
                s = re.sub(r'<w:color w:val="[0-9A-Fa-f]+"[^>]*/>', '<w:color w:val="000000"/>', s)
                # body 12 pt, 1.5 line spacing, justified
                s = s.replace('<w:docDefaults>', '<w:docDefaults>', 1)
                s = re.sub(r'(<w:rPrDefault><w:rPr>)', r'\1' + FONT, s, count=1)
                s = re.sub(r'<w:sz w:val="\d+"/>', lambda m: m.group(0), s)
                s = _style(s, "BodyText", ppr='<w:spacing w:before="0" w:after="120" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/>', rpr='<w:sz w:val="24"/><w:szCs w:val="24"/>')
                s = _style(s, "FirstParagraph", ppr='<w:spacing w:before="0" w:after="120" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/>', rpr='<w:sz w:val="24"/><w:szCs w:val="24"/>')
                s = _style(s, "Compact", ppr='<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="left"/>', rpr='<w:sz w:val="20"/><w:szCs w:val="20"/>')
                s = _style(s, "Title", ppr='<w:jc w:val="center"/>', rpr='<w:b/><w:sz w:val="32"/><w:szCs w:val="32"/>')
                for h, sz in (("Heading1", 26), ("Heading2", 24), ("Heading3", 24)):
                    s = _style(s, h, ppr='<w:keepNext/><w:spacing w:before="240" w:after="120"/>',
                               rpr=f'<w:b/>{"<w:i/>" if h == "Heading3" else ""}<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>')
                s = _style(s, "ImageCaption", ppr='<w:jc w:val="center"/><w:spacing w:before="60" w:after="200"/>', rpr='<w:i w:val="0"/><w:sz w:val="20"/><w:szCs w:val="20"/>')
                s = _style(s, "TableCaption", ppr='<w:keepNext/><w:jc w:val="left"/><w:spacing w:before="200" w:after="60"/>', rpr='<w:i w:val="0"/><w:sz w:val="20"/><w:szCs w:val="20"/>')
                s = _style(s, "Bibliography", ppr='<w:spacing w:before="0" w:after="60" w:line="240" w:lineRule="auto"/><w:ind w:left="480" w:hanging="480"/>', rpr='<w:sz w:val="20"/><w:szCs w:val="20"/>')
                data = s.encode("utf8")
            zout.writestr(item, data)
    tmp.unlink()


def _style(xml: str, sid: str, ppr: str = "", rpr: str = "") -> str:
    """Replace (or add) the pPr/rPr of one paragraph style."""
    m = re.search(rf'<w:style [^>]*w:styleId="{sid}"[^>]*>.*?</w:style>', xml, flags=re.S)
    if not m:
        return xml
    st = m.group(0)
    st = re.sub(r'<w:pPr>.*?</w:pPr>', '', st, flags=re.S)
    st = re.sub(r'<w:rPr>.*?</w:rPr>', '', st, flags=re.S)
    st = st.replace('</w:style>', f'<w:pPr>{ppr}</w:pPr><w:rPr>{FONT}{rpr}</w:rPr></w:style>')
    return xml[:m.start()] + st + xml[m.end():]


EQ_PARA = re.compile(r'<w:p>(?:<w:pPr>(?:(?!</w:pPr>).)*</w:pPr>)?<m:oMathPara>((?:(?!</m:oMathPara>).)*)</m:oMathPara></w:p>', re.S)


def number_equations(doc: str) -> tuple[str, int]:
    n = 0

    def rep(m):
        nonlocal n
        n += 1
        inner = re.sub(r'<m:oMathParaPr>.*?</m:oMathParaPr>', '', m.group(1), flags=re.S)
        tabs = (f'<w:tabs><w:tab w:val="center" w:pos="{TEXT_W // 2}"/>'
                f'<w:tab w:val="right" w:pos="{TEXT_W}"/></w:tabs>')
        return (f'<w:p><w:pPr><w:pStyle w:val="BodyText"/><w:keepLines/>{tabs}'
                f'<w:spacing w:before="120" w:after="120"/><w:jc w:val="left"/></w:pPr>'
                f'<w:r><w:tab/></w:r>{inner}<w:r><w:tab/><w:t>({n})</w:t></w:r></w:p>')

    return EQ_PARA.sub(rep, doc), n


def three_line_tables(doc: str) -> str:
    borders = ('<w:tblBorders><w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
               '<w:left w:val="nil"/><w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
               '<w:right w:val="nil"/><w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders>')
    doc = re.sub(r'<w:tblBorders>.*?</w:tblBorders>', '', doc, flags=re.S)
    doc = doc.replace('</w:tblPr>', borders + '</w:tblPr>')
    # rule under the header row: bottom border on every cell of the first row of each table
    def head(m):
        row = m.group(0)
        return re.sub(r'<w:tcPr>', '<w:tcPr><w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders>', row)
    doc = re.sub(r'(?<=</w:tblGrid>)<w:tr>.*?</w:tr>', head, doc, flags=re.S)
    # a small gap between a table and the text below it
    doc = doc.replace('</w:tbl>', '</w:tbl><w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr></w:p>')
    return doc


def page_setup(doc: str) -> str:
    sect = (f'<w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" '
            f'w:left="1440" w:header="708" w:footer="708" w:gutter="0"/>')
    doc = re.sub(r'<w:pgSz [^>]*/>', '', doc)
    doc = re.sub(r'<w:pgMar [^>]*/>', '', doc)
    return re.sub(r'(<w:sectPr[^>]*>)', r'\1' + sect, doc)


def build(md: Path, out: Path, eqnum: bool = True) -> None:
    if not REF.exists():
        make_reference()
    tmp = out.with_suffix(".tmp.docx")
    subprocess.run(["pandoc", str(md), "-o", str(tmp), "--from", "markdown+tex_math_dollars+pipe_tables",
                    "--citeproc", "--bibliography", str(P / "references.bib"), "--csl", str(P / "numeric.csl"),
                    "--reference-doc", str(REF), "--resource-path", str(P), "-M", "link-citations=false"],
                   check=True)
    n = 0
    with zipfile.ZipFile(tmp) as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename.endswith("/"):
                continue
            data = zin.read(item.filename)
            if item.filename == "word/document.xml":
                d = data.decode("utf8")
                if eqnum:
                    d, n = number_equations(d)
                d = page_setup(three_line_tables(d))
                data = d.encode("utf8")
            zout.writestr(item, data)
    tmp.unlink()
    print(f"{out} written; {n} numbered equations")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), eqnum="--no-eqnum" not in sys.argv)
