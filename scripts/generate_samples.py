"""Regenerate the four sample documents in data/sample_documents/.

Run:  python scripts/generate_samples.py      (needs reportlab: pip install -r requirements-dev.txt)

IMPORTANT: the samples are ILLUSTRATIVE test material. They were NOT checked
against the official FPSC / provincial commission websites by the author.
Verify everything against official notifications before relying on it, then
write your real verification date into the 'Access date' lines.
"""
from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "data" / "sample_documents"
OUT.mkdir(parents=True, exist_ok=True)

NOTICE = (
    "ILLUSTRATIVE SAMPLE - not independently verified. This text was prepared to test the "
    "CSS Mentor Nexus pipeline. Always confirm details against the current official notification "
    "and rules published by the relevant commission."
)
FPSC_SOURCE = "Federal Public Service Commission (FPSC), https://www.fpsc.gov.pk"
ACCESS = "Access date: NOT YET VERIFIED (add the date you check the official website)."


def make_pdf() -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(OUT / "sample_css_rules.pdf"), pagesize=A4, title="CSS Examination Overview (Illustrative Sample)")
    story = [
        Paragraph("CSS Examination Overview (Illustrative Sample)", styles["Title"]),
        Paragraph(NOTICE, styles["Italic"]),
        Spacer(1, 12),
        Paragraph("1. Overview", styles["Heading2"]),
        Paragraph(
            "The Central Superior Services (CSS) competitive examination is a federal examination "
            "conducted by the Federal Public Service Commission (FPSC) for recruitment to certain "
            "federal civil service groups and services. CSS is a federal examination. The Provincial "
            "Management Service (PMS) examinations are separate and are run by each provincial public "
            "service commission under its own rules.", styles["Normal"]),
        Spacer(1, 10),
        Paragraph("2. Eligibility", styles["Heading2"]),
        Paragraph(
            "In general, applicants are expected to hold a bachelor's degree from a recognized "
            "institution. Other conditions, such as the age limit, the number of permitted attempts, "
            "and quota or domicile rules, are set by the Government and published in the FPSC "
            "notification for each examination. This sample document does not state those figures; "
            "check the current FPSC notification for them.", styles["Normal"]),
        PageBreak(),
        Paragraph("3. Examination Structure", styles["Heading2"]),
        Paragraph(
            "The CSS process consists of a written examination, a psychological assessment, and an "
            "interview (viva voce). The written examination has compulsory subjects and optional "
            "subjects chosen by the candidate.", styles["Normal"]),
        Spacer(1, 8),
        Paragraph(
            "Compulsory subjects in the written examination are: English Essay; English (Precis and "
            "Composition); General Science and Ability; Current Affairs; Pakistan Affairs; and Islamic "
            "Studies (non-Muslim candidates take Comparative Study of Major Religions instead). Each "
            "compulsory paper carries 100 marks.", styles["Normal"]),
        Spacer(1, 8),
        Paragraph(
            "Optional subjects are selected from the groups listed in the official FPSC syllabus. "
            "Marks, group rules and syllabus details for optional subjects are not reproduced here.",
            styles["Normal"]),
        Spacer(1, 10),
        Paragraph("4. Source Attribution", styles["Heading2"]),
        Paragraph(f"Official source to verify against: {FPSC_SOURCE}.", styles["Normal"]),
        Paragraph(ACCESS, styles["Normal"]),
    ]
    doc.build(story)


def make_docx() -> None:
    d = Document()
    d.add_heading("PMS Preparation Guidelines (Illustrative Sample)", level=0)
    d.add_paragraph(NOTICE)
    d.add_heading("PMS Preparation Overview", level=1)
    d.add_paragraph(
        "The Provincial Management Service (PMS) is a provincial civil service. Recruitment is "
        "carried out by each province's own public service commission, so eligibility, syllabus, "
        "age limits and examination schemes can differ from province to province and from the "
        "federal CSS examination.")
    d.add_heading("Examination Stages", level=1)
    d.add_paragraph(
        "Provincial competitive examinations commonly include a written test and an interview, "
        "but the exact stages, marks and passing rules are decided by each commission and are "
        "published in its advertisement. This sample does not list province-specific marks.")
    d.add_heading("Provincial Commissions", level=1)
    table = d.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "Province"
    table.rows[0].cells[1].text = "Commission"
    for province, commission in [
        ("Punjab", "Punjab Public Service Commission (PPSC)"),
        ("Khyber Pakhtunkhwa", "Khyber Pakhtunkhwa Public Service Commission (KPPSC)"),
        ("Sindh", "Sindh Public Service Commission (SPSC)"),
        ("Balochistan", "Balochistan Public Service Commission (BPSC)"),
    ]:
        row = table.add_row().cells
        row[0].text, row[1].text = province, commission
    d.add_heading("General Preparation Information", level=1)
    d.add_paragraph(
        "Candidates should obtain the latest advertisement and syllabus from the website of the "
        "commission of their own province, because rules are revised from time to time.")
    d.add_heading("Source Attribution", level=1)
    d.add_paragraph("Official sources to verify against: the websites of PPSC, KPPSC, SPSC and BPSC.")
    d.add_paragraph(ACCESS)
    d.save(OUT / "sample_pms_guidelines.docx")


def make_txt() -> None:
    (OUT / "sample_study_notes.txt").write_text(
        f"""PAKISTAN AFFAIRS - STUDY NOTES (ILLUSTRATIVE SAMPLE)
{NOTICE}

1. Independence
Pakistan came into being on 14 August 1947 following the Indian Independence Act 1947.

2. Lahore Resolution
The Lahore Resolution was presented at the All-India Muslim League session in Lahore and is
dated 23 March 1940. It is widely regarded as the key political demand leading to Pakistan.

3. Objectives Resolution
The Objectives Resolution was passed by the first Constituent Assembly of Pakistan on 12 March 1949.
It later became a preamble to the constitutions and, in 1985, was made a substantive part of the 1973 Constitution.

4. Constitutional Development
Pakistan has had three constitutions: 1956, 1962 and 1973. The Constitution of 1973 was adopted
on 10 April 1973 and came into force on 14 August 1973.

5. Eighteenth Amendment
The Eighteenth Amendment to the 1973 Constitution was passed in April 2010. It increased
provincial autonomy by removing the Concurrent Legislative List.

SOURCES
- Constitution of Pakistan, text published by the National Assembly of Pakistan: https://na.gov.pk
- Standard Pakistan Studies textbooks (verify exact editions yourself).
{ACCESS}
""",
        encoding="utf-8",
    )


def make_csv() -> None:
    src = "FPSC CSS syllabus (https://www.fpsc.gov.pk) - illustrative, unverified"
    rows = [
        ("English Essay", "Compulsory", "Paper", "100", "Written paper on English essay writing", src),
        ("English (Precis and Composition)", "Compulsory", "Paper", "100", "Written paper on precis writing and composition", src),
        ("General Science and Ability", "Compulsory", "Paper", "100", "Written paper on general science and mental ability", src),
        ("Current Affairs", "Compulsory", "Paper", "100", "Written paper on national and international current affairs", src),
        ("Pakistan Affairs", "Compulsory", "Paper", "100", "Written paper on Pakistan's history, politics and constitution", src),
        ("Islamic Studies", "Compulsory", "Paper", "100", "Islamic Studies for Muslim candidates; non-Muslims take Comparative Study of Major Religions", src),
        ("Economics", "Optional", "Paper", "", "Optional subject; marks and group placement: see the official syllabus", src),
        ("Political Science", "Optional", "Paper", "", "Optional subject; marks and group placement: see the official syllabus", src),
        ("International Relations", "Optional", "Paper", "", "Optional subject; marks and group placement: see the official syllabus", src),
        ("Computer Science", "Optional", "Paper", "", "Optional subject; marks and group placement: see the official syllabus", src),
    ]
    import csv

    with open(OUT / "sample_subjects.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject_name", "category", "type", "marks", "description", "source"])
        writer.writerows(rows)


if __name__ == "__main__":
    make_pdf()
    make_docx()
    make_txt()
    make_csv()
    print("Sample documents written to", OUT)
