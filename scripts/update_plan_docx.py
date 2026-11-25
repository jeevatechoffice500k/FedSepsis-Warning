"""Add a 'Progress and results' section to a copy of the research plan (the original is kept).

Input : docs/Revised PhD Research Plan Federated Sepsis Warning and Tiered Inference.docx
Output: docs/Revised PhD Research Plan Federated Sepsis Warning and Tiered Inference (updated 2026-11-24).docx
The section replaces the empty Heading 2 paragraph at the end of the plan and uses the plan's own
styles (Heading2, ListParagraph bullets numId 3, TableGrid, Times New Roman 12 pt).
"""
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "Revised PhD Research Plan Federated Sepsis Warning and Tiered Inference.docx"
DST = ROOT / "docs" / "Revised PhD Research Plan Federated Sepsis Warning and Tiered Inference (updated 2026-11-24).docx"
RPR = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>{b}<w:sz w:val="24"/><w:szCs w:val="24"/>'


def run(text: str, bold: bool = False) -> str:
    return f'<w:r><w:rPr>{RPR.format(b="<w:b/><w:bCs/>" if bold else "")}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def para(*parts, style: str | None = None, bullet: bool = False) -> str:
    ppr = ""
    if style:
        ppr += f'<w:pStyle w:val="{style}"/>'
    if bullet:
        ppr += '<w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="3"/></w:numPr>'
    runs = "".join(run(t, b) for t, b in parts)
    return f'<w:p><w:pPr>{ppr}<w:rPr>{RPR.format(b="")}</w:rPr></w:pPr>{runs}</w:p>'


def table(rows: list[list[str]], widths: list[int]) -> str:
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    out = [f'<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="{sum(widths)}" w:type="dxa"/>'
           f'<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/>'
           f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid>']
    for i, r in enumerate(rows):
        cells = "".join(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/></w:tcPr>{para((c, i == 0))}</w:tc>'
                        for c, w in zip(r, widths))
        out.append(f"<w:tr>{cells}</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def section() -> str:
    x = []
    x.append(para(("Progress and results (updated 24 November 2026)", False), style="Heading2"))
    x.append(para(("J1 experiments on the CinC 2019 data are complete, with three seeds and 95% confidence intervals. "
                   "The full J1 manuscript (Introduction, Related Works, Proposed Methodology, Results and Discussion, "
                   "Conclusion) is drafted as a Word file, with a separate supplement of 9 tables and 12 figures "
                   "(paper/J1_manuscript.docx and paper/J1_supplement.docx). It is under review before submission. "
                   "J2 has not started.", False)))
    x.append(para(("What was built for J1", True)))
    for label, text in [
        ("Data: ", "CinC 2019 split into six federated sites (hospital A or B by ICU unit: MICU, SICU, unrecorded). "
                   "Patient-level 60/20/20 splits per hospital, normalisation from training patients only, and evaluation "
                   "on the first 72 h of stay to remove the stay-length shortcut."),
        ("Models: ", "FedAvg BiLSTM run with Flower, and federated XGBoost by tree bagging (tuned by a 60-setting search). "
                     "The deployed model averages the two. Patient-level DP-SGD at epsilon 1, 3 and 8."),
        ("Calibration: ", "Federated conformal thresholds computed from score histograms only. The proposed site-robust "
                          "threshold picks the level every source site survives when left out, then deploys the lowest "
                          "leave-one-source-out threshold. A few-shot rule adds the new site's first labelled patients."),
        ("Theory: ", "A proof that a new site meets the target sensitivity with probability at least 1 - 1/(m+1) for m "
                     "exchangeable source sites, confirmed by simulation."),
        ("Baselines: ", "Central, local-only, FedAvg, FedProx, federated XGBoost, FedWeight (published federated EHR model, "
                        "npj Digital Medicine 2025), and three hierarchical conformal methods (HCP, CDF pooling, repeated "
                        "subsampling), each checked against its paper."),
    ]:
        x.append(para((label, True), (text, False), bullet=True))
    x.append(para(("Key results (mean over three seeds)", True)))
    x.append(table([
        ["Question", "Result"],
        ["Does federation help?", "Local-only models drop to AUROC 0.684 and 0.659 at the other hospital. The federated "
                                  "ensemble reaches 0.810 (A) and 0.811 (B), against 0.801 and 0.785 for central training."],
        ["Cost of differential privacy", "AUROC 0.608 to 0.681 from epsilon 1 to 8; 0.724 (A) and 0.703 (B) with 24 rounds "
                                         "at epsilon 8, about 0.05 to 0.07 below FedAvg without noise."],
        ["Does the naive federated threshold hold at a new site?", "No. At an 80% sensitivity target it misses at the new "
                                                                    "site in 48% of evaluations; worst site 0.687."],
        ["Proposed threshold, new site", "Misses in 12% of evaluations at 80% (bound 16.7%) and 10% at 90%; 6% and 5% with "
                                         "10 labelled local patients. 67% of non-septic patients alarmed at 80%, against "
                                         "84% for HCP. At 90% HCP must alert every patient."],
        ["Published baseline (FedWeight)", "New-site AUROC 0.734 against 0.747 for FedAvg. With the naive threshold it "
                                           "still misses in 33% of evaluations; the proposed threshold brings this to 4.5%."],
        ["Subgroups", "The proposed threshold meets the 80% target in all 9 sex, age and ICU-unit groups; the naive "
                      "threshold misses 5 of 9 (women, ages 65 to 79 and others)."],
        ["Explainability", "Heart rate, temperature, FiO2, respiratory rate, white cells, urea and creatinine lead. "
                           "Time since last measurement carries 45% (BiLSTM) and 28% (XGBoost) of attribution. Time from "
                           "hospital to ICU admission is a likely shortcut."],
    ], [3000, 6360]))
    x.append(para(("Differences from the plan", True)))
    for text in [
        "Leave-one-hospital-out is done as leave-one-site-out over the six hospital-by-unit sites, because CinC 2019 has "
        "only two hospitals. eICU validation is still needed for a true multi-hospital test.",
        "A light Transformer was not tried. The BiLSTM was combined with federated XGBoost instead, which lowered alarms "
        "on non-septic patients.",
        "Of the recently published federated sepsis models, FedWeight was reimplemented. The two arXiv models in the gap "
        "table (federated attention-LSTM 2025; federated knowledge graph and temporal transformer 2026) were not reproduced.",
        "All training ran on the local laptop GPU; a cloud server was not used.",
        "Hours of early warning gained are computed (median lead time per model) but not yet reported in the manuscript.",
    ]:
        x.append(para((text, False), bullet=True))
    x.append(para(("Next steps", True)))
    for text in [
        "Finish the review of the J1 draft and submit, first choice Journal of Biomedical Informatics or IEEE JBHI.",
        "Apply for eICU access and rerun the pipeline as external validation with many hospitals.",
        "Report lead time, run a final literature check before submission, and choose the target journal.",
        "Start J2, reusing the frozen J1 model and its calibrated threshold for the bedside and cloud deferral policy.",
    ]:
        x.append(para((text, False), bullet=True))
    return "".join(x)


def main() -> None:
    with zipfile.ZipFile(SRC) as zin, zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/document.xml":
                d = data.decode("utf8")
                last = re.search(r'<w:p [^>]*><w:pPr><w:pStyle w:val="Heading2"/>(?:(?!</w:p>).)*</w:pPr></w:p>(?=<w:sectPr)', d, re.S)
                assert last, "empty closing heading not found"
                d = d[:last.start()] + section() + d[last.end():]
                data = d.encode("utf8")
            zout.writestr(item, data)
    print(f"written: {DST}")


if __name__ == "__main__":
    main()
