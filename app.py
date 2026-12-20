"""
AI-Powered Question Paper Generator

Works for any school, college or institute: the teacher enters the institute
name, address, phone, email and (optionally) uploads a logo, and the printed
question paper is generated with that letterhead.

One codebase, two interfaces:
  Colab / Gradio:  !python app.py --gradio
  Streamlit:       streamlit run app.py

Requires: see requirements.txt (pymupdf renders the on-screen PDF preview).

Configure GROQ_API_KEY (and optionally GROQ_MODEL) in your environment
or Streamlit secrets.
"""

import os
import sys
import base64
import json
import re
import tempfile
import time
import hmac
import io
import html
from pathlib import Path
from typing import Optional

import gradio as gr
import streamlit as st
from openai import OpenAI
from json_repair import repair_json
from pypdf import PdfReader
from docx import Document as DocxDocument
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether
)
from xml.sax.saxutils import escape


APP_TITLE = "AI-Powered Question Paper Generator"

# Pre-filled institute details for quick testing. Users can edit or clear them.
DEFAULT_INSTITUTE_NAME = "PakAngels Institute of Artificial Intelligence"
DEFAULT_ADDRESS = "F-6/4, Islamabad, Pakistan"
DEFAULT_PHONE = "051-1234567"
DEFAULT_EMAIL = "pakangels@gmail.com"
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def _credential(name: str, default: str) -> str:
    """Login credential: environment variable, then Streamlit secrets, else the default."""
    value = os.getenv(name, "").strip()
    if not value:
        try:
            value = str(st.secrets.get(name, "")).strip()
        except Exception:
            value = ""
    return value or default


# Default login is Admin / Admin. Override with APP_USERNAME / APP_PASSWORD
# (environment variables or Streamlit secrets) before putting the app online.
APP_USERNAME = _credential("APP_USERNAME", "Admin")
APP_PASSWORD = _credential("APP_PASSWORD", "Admin")


def check_credentials(username, password) -> bool:
    """Constant-time comparison so the check does not leak timing information."""
    ok_user = hmac.compare_digest(str(username or "").encode(), APP_USERNAME.encode())
    ok_pass = hmac.compare_digest(str(password or "").encode(), APP_PASSWORD.encode())
    return ok_user and ok_pass

# Embedded vector logo: a small neural-network / AI-inspired emblem.
LOGO_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" width="150" height="150" viewBox="0 0 150 150">
 <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
 <stop offset="0" stop-color="#18a6a6"/><stop offset="1" stop-color="#3156a6"/></linearGradient></defs>
 <circle cx="75" cy="75" r="68" fill="#eef7ff" stroke="url(#g)" stroke-width="7"/>
 <path d="M48 105V48l27-15 27 15v57M48 67h54M48 86h54" fill="none" stroke="url(#g)" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>
 <circle cx="48" cy="48" r="7" fill="#18a6a6"/><circle cx="102" cy="48" r="7" fill="#3156a6"/>
 <circle cx="48" cy="105" r="7" fill="#3156a6"/><circle cx="102" cy="105" r="7" fill="#18a6a6"/>
 <circle cx="75" cy="67" r="8" fill="#3156a6"/><circle cx="75" cy="86" r="8" fill="#18a6a6"/>
</svg>
"""


def clean_text(value, limit: int = 200) -> str:
    """Collapse whitespace and cap the length of free-text institute fields."""
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def institute_initials(name: str) -> str:
    """Up to three capital letters used for the fallback logo monogram."""
    words = [w for w in re.findall(r"[A-Za-z0-9]+", name or "")
             if w.lower() not in {"of", "the", "and", "for", "&"}]
    return "".join(w[0] for w in words[:3]).upper() or "QP"


def prepare_logo(src) -> Optional[bytes]:
    """Read an uploaded logo (path, file object or bytes) and return normalised PNG bytes."""
    if src is None or src == "":
        return None
    if isinstance(src, (bytes, bytearray)):
        data = bytes(src)
    elif hasattr(src, "getvalue"):
        data = src.getvalue()
    else:
        with open(getattr(src, "name", None) or str(src), "rb") as f:
            data = f.read()
    if not data:
        return None
    if len(data) > 5 * 1024 * 1024:
        raise ValueError("The logo file is too large. Please use an image under 5 MB.")
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(data))
        img.load()
        img.thumbnail((600, 600))
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA")
        out = io.BytesIO()
        img.save(out, format="PNG")
        return out.getvalue()
    except Exception:
        raise ValueError("The logo could not be read. Please upload a PNG, JPG or WEBP image.")


def institute_profile(name="", address="", phone="", email="", logo=None) -> dict:
    """Bundle the letterhead details used by the PDF, text copy and AI prompt."""
    return {
        "name": clean_text(name, 70),
        "address": clean_text(address, 140),
        "phone": clean_text(phone, 40),
        "email": clean_text(email, 80),
        "logo": prepare_logo(logo),
    }


def validate_institute(inst: dict) -> None:
    if not inst["name"]:
        raise ValueError("Please enter the institute name.")
    if inst["email"] and not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", inst["email"]):
        raise ValueError("Please enter a valid email address, or leave the email field blank.")


def contact_line(inst: dict) -> str:
    parts = []
    if inst.get("phone"):
        parts.append(f"Phone# {inst['phone']}")
    if inst.get("email"):
        parts.append(f"Email: {inst['email']}")
    return "   |   ".join(parts)


def file_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name or "").strip("_")[:40] or "Institute"


def clean_class_name(name) -> str:
    """Normalise user input so 'Class 8', 'class-8' and '8' all become '8'."""
    name = re.sub(r"\s+", " ", str(name or "").strip())
    return re.sub(r"^class\s*[:\-]?\s*", "", name, flags=re.I).strip()


def paper_total(cfg: dict) -> float:
    """Total marks count only the questions students are required to attempt."""
    return (cfg["mcq_attempt"] * cfg["mcq_marks"]
            + cfg["short_attempt"] * cfg["short_marks"]
            + cfg["long_attempt"] * cfg["long_marks"])


def attempt_note(attempt: int, total: int, marks: float, tail: str) -> str:
    who = ("Attempt all questions." if attempt >= total
           else f"Attempt any {attempt} questions out of {total}.")
    return f"{who} Each question carries {marks:g} mark(s); {tail}"


def passing_marks(total: float) -> int:
    """40% of total marks, rounded to the nearest whole mark (0.5 rounds up)."""
    return int(total * 0.4 + 0.5)


def paper_title(cfg: dict) -> str:
    c = cfg.get("class_name", "")
    return f"Question Paper for Class {c}" if c else "Question Paper"


def read_uploaded_file(file_obj) -> str:
    """Extract readable text from a PDF or DOCX upload."""
    if file_obj is None:
        raise ValueError("Please upload a PDF or Word (.docx) source file.")

    path = getattr(file_obj, "name", None) or str(file_obj)
    suffix = Path(path).suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(path)
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    elif suffix == ".docx":
        doc = DocxDocument(path)
        chunks = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                chunks.append(" | ".join(cell.text for cell in row.cells))
        text = "\n".join(chunks)
    elif suffix == ".doc":
        raise ValueError("Legacy .doc files are not supported. Please save the file as .docx or PDF.")
    else:
        raise ValueError("Unsupported file type. Upload a PDF or .docx file.")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < 80:
        raise ValueError("Very little text could be extracted. The PDF may be scanned/image-only; use a text-based PDF or OCR it first.")
    # Keep the request small enough for Groq on-demand token-per-minute limits.
    # Approx. 4,000–5,000 input tokens for typical English source text.
    max_chars = 16000
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[NOTE: Source text shortened to fit model request limits.]"
    return text


def get_api_key(user_key: str = "") -> str:
    key = (user_key or "").strip()
    if not key:
        key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        try:
            key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        except Exception:
            pass
    if not key:
        raise ValueError("API key not found. Enter your Groq API key, set GROQ_API_KEY, or add it to Streamlit secrets.")
    return key


def build_prompt(source_text: str, mcq_count: int, mcq_marks: float,
                 short_count: int, short_marks: float,
                 long_count: int, long_marks: float,
                 extra_instructions: str = "",
                 class_name: str = "", subject_name: str = "",
                 institute_name: str = "", address: str = "") -> str:
    return f"""
You are an experienced examination paper setter. Create a balanced, accurate question paper
using ONLY the supplied study material. Do not invent facts outside the material.

INSTITUTE: {institute_name or "Not specified"}
LOCATION: {address or "Not specified"}
CLASS: {class_name or "Not specified"}
SUBJECT: {subject_name or "Infer a suitable subject from the material"}
Make the language and difficulty appropriate for this class level.

REQUIRED STRUCTURE:
SECTION A — MULTIPLE CHOICE QUESTIONS
- Exactly {mcq_count} MCQs.
- Each MCQ carries {mcq_marks:g} mark(s).
- Each MCQ must have four options labelled A, B, C, D.
- Provide one correct answer per MCQ in a separate answer key at the very end.
- Avoid duplicate questions and avoid giving away answers in the question wording.

SECTION B — SHORT QUESTIONS
- Exactly {short_count} short questions.
- Each short question carries {short_marks:g} mark(s).
- Number them sequentially.

SECTION C — LONG QUESTIONS
- Exactly {long_count} long questions.
- Each long question carries {long_marks:g} mark(s).
- Number them sequentially.

OUTPUT:
Return valid JSON only, with this exact structure:
{{
 "title": "Question Paper",
 "subject": "Infer a suitable subject from the material",
 "instructions": ["..."],
 "section_a": [{{"question":"...", "options":{{"A":"...","B":"...","C":"...","D":"..."}},"answer":"A"}}],
 "section_b": ["..."],
 "section_c": ["..."]
}}
Do not include markdown fences or commentary. The answer key must not be placed beside MCQs.
Use clear, age-appropriate language. Questions should cover different parts of the material.
If the source material does not support the requested number of distinct questions, make the best possible set without fabricating facts and mention this limitation in instructions.

Additional instructions from user: {extra_instructions or "None"}

SOURCE MATERIAL:
{source_text}
"""


def extract_json(raw: str) -> dict:
    """Extract a JSON object from model output, including fenced or wrapped output."""
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)

    # First try the entire response.
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Then locate the outermost JSON object in any surrounding commentary.
    start = raw.find("{")
    if start >= 0:
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(raw)):
            ch = raw[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = raw[start:i + 1]
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            break

    # Last-resort repair for common model formatting mistakes such as trailing
    # commas, unquoted keys, or a missing closing brace. This does not invent
    # missing questions; the structure is validated after parsing.
    try:
        repaired = repair_json(raw, return_objects=True)
        if isinstance(repaired, dict):
            return repaired
    except Exception:
        pass

    preview = raw[:500].replace("\n", " ")
    raise ValueError(
        "The AI response could not be read as complete JSON. This can happen "
        "when the model stops before finishing the paper. Try fewer questions, "
        "or select another model. Response preview: " + preview
    )


def generate_question_paper(file_obj, mcq_count, mcq_marks, short_count,
                            short_marks, long_count, long_marks,
                            api_key="", model=DEFAULT_MODEL, extra_instructions="",
                            class_name="", teacher_name="", subject_name="",
                            mcq_attempt=None, short_attempt=None, long_attempt=None,
                            institute_name="", address="", phone="", email="", logo_file=None):
    inst = institute_profile(institute_name, address, phone, email, logo_file)
    validate_institute(inst)
    class_name = clean_class_name(class_name)
    if not class_name:
        raise ValueError("Please enter the class name (for example: 8 or Eight).")
    teacher_name = (teacher_name or "").strip()
    subject_name = (subject_name or "").strip()
    counts = [int(mcq_count), int(short_count), int(long_count)]
    if any(n < 0 for n in counts) or sum(counts) == 0:
        raise ValueError("Enter non-negative question counts, with at least one question overall.")
    attempts = []
    for label, count, att in (("Section A", counts[0], mcq_attempt),
                              ("Section B", counts[1], short_attempt),
                              ("Section C", counts[2], long_attempt)):
        att = count if att is None else int(att)
        if att > count:
            raise ValueError(f"{label}: compulsory questions ({att}) cannot exceed the total questions ({count}).")
        if att < 0 or (count > 0 and att == 0):
            raise ValueError(f"{label}: compulsory questions must be at least 1 when the section has questions.")
        attempts.append(att)
    if any(float(x) < 0 for x in [mcq_marks, short_marks, long_marks]):
        raise ValueError("Marks cannot be negative.")

    source = read_uploaded_file(file_obj)
    client = OpenAI(api_key=get_api_key(api_key),
                    base_url="https://api.groq.com/openai/v1")
    prompt = build_prompt(source, counts[0], float(mcq_marks),
                          counts[1], float(short_marks), counts[2],
                          float(long_marks), extra_instructions,
                          class_name, subject_name, inst["name"], inst["address"])
    response = client.chat.completions.create(
        model=(model or DEFAULT_MODEL).strip(),
        messages=[
            {"role": "system", "content": "You create reliable examination papers and return strict JSON."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.15,
        # A larger completion budget reduces incomplete JSON for full papers.
        max_tokens=3500,
    )
    choice = response.choices[0]
    if getattr(choice, "finish_reason", None) == "length":
        raise ValueError(
            "The model reached its output limit before finishing the question paper. "
            "Reduce the number of questions or choose a model with a larger output limit."
        )
    paper = extract_json(choice.message.content or "")
    required = ["section_a", "section_b", "section_c"]
    if any(k not in paper for k in required):
        raise ValueError("The AI response is missing one or more question sections. Please generate again.")
    if not all(isinstance(paper[k], list) for k in required):
        raise ValueError("The AI returned an unexpected question-section format. Please generate again.")
    expected = {"section_a": int(mcq_count), "section_b": int(short_count), "section_c": int(long_count)}
    for section, wanted in expected.items():
        if len(paper[section]) != wanted:
            raise ValueError(
                f"The model returned {len(paper[section])} questions for {section.replace('_', ' ').title()}, "
                f"but {wanted} were requested. Try a smaller question count or another model."
            )
    for item in paper["section_a"]:
        if (not isinstance(item, dict) or "question" not in item
                or not isinstance(item.get("options"), dict)
                or any(k not in item["options"] for k in ["A", "B", "C", "D"])):
            raise ValueError("The AI returned an invalid MCQ format. Please generate again.")
    paper["_config"] = {
        "mcq_count": int(mcq_count), "mcq_marks": float(mcq_marks),
        "short_count": int(short_count), "short_marks": float(short_marks),
        "long_count": int(long_count), "long_marks": float(long_marks),
        "mcq_attempt": attempts[0],
        "short_attempt": attempts[1],
        "long_attempt": attempts[2],
        "class_name": class_name,
        "institute": inst,
        "teacher_name": teacher_name,
        # Subject typed by the teacher wins; otherwise use the AI-inferred one.
        "subject_name": subject_name or str(paper.get("subject", "")).strip(),
    }
    return paper


def paper_to_text(paper: dict) -> str:
    cfg = paper["_config"]
    inst = cfg["institute"]
    header = [x for x in (inst["name"], inst["address"], contact_line(inst)) if x]
    lines = header + ["", paper_title(cfg).upper(),
             f"Teacher Name: {cfg.get('teacher_name') or '________________'}",
             f"Subject: {cfg.get('subject_name') or '________________'}",
             f"Class: {cfg.get('class_name', '')}",
             f"Total Marks: {paper_total(cfg):g}   |   Passing Marks (40%): {passing_marks(paper_total(cfg))}", "",
             f"SECTION A — MCQs ({cfg['mcq_attempt']} × {cfg['mcq_marks']:g} = {cfg['mcq_attempt']*cfg['mcq_marks']:g} marks)",
             "Note: " + attempt_note(cfg['mcq_attempt'], cfg['mcq_count'], cfg['mcq_marks'],
                                     "choose the single correct option for each question.")]
    for i, q in enumerate(paper.get("section_a", []), 1):
        lines.append(f"{i}. {q.get('question','')}")
        for k in ["A", "B", "C", "D"]:
            lines.append(f"   {k}) {q.get('options', {}).get(k, '')}")
    lines += ["", f"SECTION B — SHORT QUESTIONS ({cfg['short_attempt']} × {cfg['short_marks']:g} = {cfg['short_attempt']*cfg['short_marks']:g} marks)",
              "Note: " + attempt_note(cfg['short_attempt'], cfg['short_count'], cfg['short_marks'],
                                      "answers should be brief and to the point.")]
    for i, q in enumerate(paper.get("section_b", []), 1):
        lines.append(f"{i}. {q}")
    lines += ["", f"SECTION C — LONG QUESTIONS ({cfg['long_attempt']} × {cfg['long_marks']:g} = {cfg['long_attempt']*cfg['long_marks']:g} marks)",
              "Note: " + attempt_note(cfg['long_attempt'], cfg['long_count'], cfg['long_marks'],
                                      "answer in detail with relevant explanation and examples.")]
    for i, q in enumerate(paper.get("section_c", []), 1):
        lines.append(f"{i}. {q}")
    lines += ["", "ANSWER KEY — SECTION A"]
    for i, q in enumerate(paper.get("section_a", []), 1):
        lines.append(f"{i}. {q.get('answer', 'Not provided')}")
    return "\n".join(lines)


def draw_ai_logo(canvas, cx, cy, radius=13*mm, label=True):
    """Draw a compact IT/AI network emblem; everything scales with `radius`."""
    k = radius / (13*mm)
    canvas.saveState()
    canvas.setLineWidth(1.8 * max(k, 0.7))
    canvas.setStrokeColor(colors.HexColor("#1B6685"))
    canvas.setFillColor(colors.HexColor("#EEF6FA"))
    canvas.circle(cx, cy, radius, stroke=1, fill=1)

    nodes = [
        (cx - 6*mm*k, cy + 5*mm*k), (cx + 6*mm*k, cy + 5*mm*k),
        (cx - 6*mm*k, cy - 5*mm*k), (cx + 6*mm*k, cy - 5*mm*k),
        (cx, cy + 1*mm*k), (cx, cy - 3*mm*k)
    ]
    canvas.setStrokeColor(colors.HexColor("#2C7894"))
    canvas.setLineWidth(1.5 * max(k, 0.7))
    canvas.line(*nodes[0], *nodes[4])
    canvas.line(*nodes[1], *nodes[4])
    canvas.line(*nodes[4], *nodes[5])
    canvas.line(*nodes[2], *nodes[5])
    canvas.line(*nodes[3], *nodes[5])
    canvas.setFillColor(colors.HexColor("#2C7894"))
    for x, y in nodes:
        canvas.circle(x, y, 1.6*mm*k, stroke=0, fill=1)
    if label:
        canvas.setFillColor(colors.HexColor("#174A78"))
        canvas.setFont("Helvetica-Bold", 6.5)
        canvas.drawCentredString(cx, cy - radius - 3*mm, "AI")
    canvas.restoreState()


def draw_institute_logo(canvas, inst, cx, cy, radius=9*mm):
    """Draw the uploaded logo (aspect ratio kept) or, without one, a monogram badge."""
    from reportlab.lib.utils import ImageReader
    if inst.get("logo"):
        img = ImageReader(io.BytesIO(inst["logo"]))
        iw, ih = img.getSize()
        box = radius * 2
        scale = min(box / iw, box / ih)
        w, h = iw * scale, ih * scale
        canvas.drawImage(img, cx - w / 2, cy - h / 2, width=w, height=h,
                         mask="auto", preserveAspectRatio=True)
        return
    canvas.saveState()
    canvas.setLineWidth(1.6)
    canvas.setStrokeColor(colors.HexColor("#1B6685"))
    canvas.setFillColor(colors.HexColor("#EEF6FA"))
    canvas.circle(cx, cy, radius, stroke=1, fill=1)
    initials = institute_initials(inst.get("name", ""))
    size = 11 if len(initials) <= 2 else 9
    canvas.setFillColor(colors.HexColor("#174A78"))
    canvas.setFont("Helvetica-Bold", size)
    canvas.drawCentredString(cx, cy - size * 0.35, initials)
    canvas.restoreState()


def create_pdf(paper: dict) -> str:
    """Create a clean, print-ready A4 examination paper."""
    cfg = paper["_config"]
    inst = cfg["institute"]
    fd, out_path = tempfile.mkstemp(prefix="question_paper_", suffix=".pdf")
    os.close(fd)

    page_w, page_h = A4
    left = 19*mm
    right = 19*mm
    doc = SimpleDocTemplate(
        out_path, pagesize=A4,
        rightMargin=right, leftMargin=left,
        topMargin=33*mm, bottomMargin=16*mm
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="InstituteName", parent=styles["Title"],
        fontName="Helvetica-Bold", fontSize=15, leading=18,
        alignment=TA_CENTER, textColor=colors.HexColor("#173B57"),
        spaceAfter=2
    ))
    styles.add(ParagraphStyle(
        name="InstituteAddress", parent=styles["Normal"],
        fontName="Helvetica", fontSize=8.5, leading=11,
        alignment=TA_CENTER, textColor=colors.HexColor("#627789"),
        spaceAfter=5
    ))
    styles.add(ParagraphStyle(
        name="ExamTitle", parent=styles["Heading2"],
        fontName="Helvetica-Bold", fontSize=12, leading=15,
        alignment=TA_CENTER, textColor=colors.HexColor("#173B57"),
        spaceBefore=1, spaceAfter=4
    ))
    styles.add(ParagraphStyle(
        name="SectionHeading", parent=styles["Heading2"],
        fontName="Helvetica-Bold", fontSize=10.2, leading=13,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#173B57"),
        spaceBefore=6, spaceAfter=4
    ))
    styles.add(ParagraphStyle(
        name="QuestionText", parent=styles["BodyText"],
        fontName="Helvetica", fontSize=9.2, leading=11.4,
        textColor=colors.HexColor("#202B35"), spaceAfter=1
    ))
    styles.add(ParagraphStyle(
        name="OptionText", parent=styles["BodyText"],
        fontName="Helvetica", fontSize=8.5, leading=10,
        textColor=colors.HexColor("#263746")
    ))
    styles.add(ParagraphStyle(
        name="SmallInfo", parent=styles["Normal"],
        fontName="Helvetica", fontSize=8.5, leading=11,
        textColor=colors.HexColor("#263746")
    ))
    styles.add(ParagraphStyle(
        name="NoteText", parent=styles["Normal"],
        fontName="Helvetica-Oblique", fontSize=8.6, leading=12,
        alignment=TA_CENTER, textColor=colors.HexColor("#5B4A25")
    ))
    styles.add(ParagraphStyle(
        name="GoodLuck", parent=styles["Heading2"],
        fontName="Helvetica-Bold", fontSize=13, leading=16,
        alignment=TA_CENTER, textColor=colors.HexColor("#1B6685"),
        spaceBefore=15, spaceAfter=5
    ))

    story = [
        Paragraph(escape(paper_title(cfg).upper()), styles["ExamTitle"]),
    ]

    # Teacher / subject (pre-filled) above student identity (filled by hand).
    teacher = escape(cfg.get("teacher_name", "")) or "____________________________"
    subject = escape(cfg.get("subject_name", "")) or "____________________________"
    identity = [
        [Paragraph(f"<b>Teacher Name:</b> {teacher}", styles["SmallInfo"]),
         Paragraph(f"<b>Subject:</b> {subject}", styles["SmallInfo"])],
        [Paragraph("<b>Student Name:</b> ______________________________", styles["SmallInfo"]),
         Paragraph("<b>Roll No.:</b> ____________________", styles["SmallInfo"])],
    ]
    identity_table = Table(identity, colWidths=[doc.width * 0.56, doc.width * 0.44])
    identity_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#A9BAC7")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D5DEE5")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF4F8")),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F7FAFC")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    total_marks = paper_total(cfg)
    pass_marks = passing_marks(total_marks)
    story += [
        identity_table,
        Spacer(1, 7),
        Paragraph(
            f"<b>Class:</b> {escape(cfg.get('class_name', ''))}"
            f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <b>Total Marks:</b> {total_marks:g}"
            f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <b>Passing Marks (40%):</b> {pass_marks}",
            styles["SmallInfo"]
        ),
    ]

    def section_heading(text):
        # A thin rule directly under every section heading.
        return [
            Paragraph(escape(text), styles["SectionHeading"]),
            Table([[""]], colWidths=[doc.width], rowHeights=[0.8],
                  style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#2C7894"))]))
        ]

    def section_note(text):
        box = Table([[Paragraph(f"<b>Note:</b> {escape(text)}", styles["NoteText"])]],
                    colWidths=[doc.width])
        box.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FBF6EA")),
            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#D9BF86")),
            ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor("#B8924A")),
            ("LINEAFTER", (-1, 0), (-1, -1), 3, colors.HexColor("#B8924A")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ]))
        return [Spacer(1, 3), box, Spacer(1, 4)]

    a_total = cfg["mcq_attempt"] * cfg["mcq_marks"]
    b_total = cfg["short_attempt"] * cfg["short_marks"]
    c_total = cfg["long_attempt"] * cfg["long_marks"]

    note_a = attempt_note(cfg["mcq_attempt"], cfg["mcq_count"], cfg["mcq_marks"],
                          "choose the single correct option for each question.")
    note_b = attempt_note(cfg["short_attempt"], cfg["short_count"], cfg["short_marks"],
                          "answers should be brief and to the point.")
    note_c = attempt_note(cfg["long_attempt"], cfg["long_count"], cfg["long_marks"],
                          "answer in detail with relevant explanation and examples.")

    story += section_heading(
        f"SECTION A — MULTIPLE CHOICE QUESTIONS   ({cfg['mcq_attempt']} × {cfg['mcq_marks']:g} = {a_total:g} marks)"
    )
    story += section_note(note_a)
    for i, q in enumerate(paper.get("section_a", []), 1):
        question = Paragraph(f"<b>{i}.</b> {escape(str(q.get('question', '')))}", styles["QuestionText"])
        opts = q.get("options", {})
        # Four answer choices in a single horizontal row beneath the question.
        option_cells = [
            Paragraph(f"<b>A.</b> {escape(str(opts.get('A', '')))}", styles["OptionText"]),
            Paragraph(f"<b>B.</b> {escape(str(opts.get('B', '')))}", styles["OptionText"]),
            Paragraph(f"<b>C.</b> {escape(str(opts.get('C', '')))}", styles["OptionText"]),
            Paragraph(f"<b>D.</b> {escape(str(opts.get('D', '')))}", styles["OptionText"]),
        ]
        option_table = Table([option_cells], colWidths=[doc.width/4]*4, hAlign="LEFT")
        option_table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 1),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(KeepTogether([question, option_table, Spacer(1, 2)]))

    story.append(PageBreak())
    story += section_heading(
        f"SECTION B — SHORT QUESTIONS   ({cfg['short_attempt']} × {cfg['short_marks']:g} = {b_total:g} marks)"
    )
    story += section_note(note_b)
    for i, q in enumerate(paper.get("section_b", []), 1):
        story.append(Paragraph(f"<b>{i}.</b> {escape(str(q))}", styles["QuestionText"]))
        story.append(Spacer(1, 3))

    story.append(Spacer(1, 30))
    story += section_heading(
        f"SECTION C — LONG QUESTIONS   ({cfg['long_attempt']} × {cfg['long_marks']:g} = {c_total:g} marks)"
    )
    story += section_note(note_c)
    for i, q in enumerate(paper.get("section_c", []), 1):
        story.append(Paragraph(f"<b>{i}.</b> {escape(str(q))}", styles["QuestionText"]))
        story.append(Spacer(1, 5))

    story.append(Paragraph("<b>***** GOOD LUCK *****</b>", styles["GoodLuck"]))

    # Put the teacher answer key on a separate final page.
    story.append(PageBreak())
    story.append(Paragraph("TEACHER'S ANSWER KEY — SECTION A", styles["SectionHeading"]))
    story.append(Table([[""]], colWidths=[doc.width], rowHeights=[0.8],
                       style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#2C7894"))])))
    for i, q in enumerate(paper.get("section_a", []), 1):
        story.append(Paragraph(f"<b>{i}.</b> {escape(str(q.get('answer', 'Not provided')))}", styles["QuestionText"]))

    def fit_font(text, font, size, max_w, min_size):
        """Shrink the font until the line fits between the logo area and the margin."""
        while size > min_size and stringWidth(text, font, size) > max_w:
            size -= 0.5
        return size

    def page_decor(canvas, document):
        canvas.saveState()
        # Header band: logo and the title block share one vertical centre line.
        cy = page_h - 18*mm
        draw_institute_logo(canvas, inst, left + 9*mm, cy, radius=9*mm)
        mid_x = page_w / 2
        text_w = page_w - 2 * (left + 20*mm)
        name_size = fit_font(inst["name"], "Helvetica-Bold", 16, text_w, 9)
        canvas.setFillColor(colors.HexColor("#173B57"))
        canvas.setFont("Helvetica-Bold", name_size)
        canvas.drawCentredString(mid_x, cy + 3.4*mm, inst["name"])
        canvas.setFillColor(colors.HexColor("#4F6577"))
        for text, dy in ((inst["address"], -2.4*mm), (contact_line(inst), -6.6*mm)):
            if text:
                size = fit_font(text, "Helvetica", 8.5, text_w, 6.5)
                canvas.setFont("Helvetica", size)
                canvas.drawCentredString(mid_x, cy + dy, text)
        # Header rule
        canvas.setStrokeColor(colors.HexColor("#2C7894"))
        canvas.setLineWidth(0.9)
        canvas.line(left, page_h - 29.5*mm, page_w - right, page_h - 29.5*mm)
        # Footer
        canvas.setLineWidth(0.65)
        canvas.line(left, 13*mm, page_w - right, 13*mm)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#718291"))
        canvas.drawString(left, 8.5*mm, inst["name"])
        canvas.drawRightString(page_w - right, 8.5*mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=page_decor, onLaterPages=page_decor)
    return out_path


PREVIEW_HELP = ("Preview needs the PyMuPDF package. Add 'pymupdf' to requirements.txt "
                "(or run: pip install pymupdf) and restart the app. "
                "You can still download the PDF.")


def _import_or_install(module: str, package: str):
    """Import a module; if missing, try a one-time pip install, then import again."""
    import importlib
    import subprocess
    try:
        return importlib.import_module(module)
    except ImportError:
        pass
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package],
                       check=True, timeout=240)
        importlib.invalidate_caches()
        return importlib.import_module(module)
    except Exception:
        return None


def pdf_to_page_images(pdf_path: str, dpi: int = 110) -> list:
    """Render each PDF page to PNG bytes (PyMuPDF first, pypdfium2 as a backup)."""
    fitz_mod = _import_or_install("pymupdf", "pymupdf")
    if fitz_mod is not None:
        with fitz_mod.open(pdf_path) as pdf:
            return [page.get_pixmap(dpi=dpi).tobytes("png") for page in pdf]
    pdfium = _import_or_install("pypdfium2", "pypdfium2")
    if pdfium is not None:
        import io
        pdf = pdfium.PdfDocument(pdf_path)
        images = []
        for page in pdf:
            buf = io.BytesIO()
            page.render(scale=dpi / 72).to_pil().save(buf, format="PNG")
            images.append(buf.getvalue())
        return images
    return []


def pdf_preview_html(pdf_path: str) -> str:
    """Scrollable preview of every PDF page, drawn as images (never blocked by browsers)."""
    pages = pdf_to_page_images(pdf_path)
    if not pages:
        return f'<div style="padding:14px;border-radius:10px;background:#fff4e0;color:#5b4a25">{PREVIEW_HELP}</div>'
    imgs = "".join(
        f'<img src="data:image/png;base64,{base64.b64encode(b).decode("ascii")}" '
        f'alt="Page {i}" style="width:100%;max-width:794px;display:block;margin:0 auto 18px;'
        f'background:#fff;box-shadow:0 6px 22px rgba(15,44,67,.25);border-radius:2px">'
        for i, b in enumerate(pages, 1))
    return ('<div style="max-height:820px;overflow-y:auto;padding:20px 12px;'
            'background:linear-gradient(160deg,#cfd9e0,#b9c8d3);border-radius:14px">'
            f'{imgs}</div>')


# ----------------------------------------------------------------------------
# User interface
# ----------------------------------------------------------------------------

FONT_IMPORT = ("@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@600;700"
               "&family=Inter:wght@400;500;600&display=swap');")


def _logo_uri() -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(LOGO_SVG.encode("utf-8")).decode("ascii")


def letterhead_html(inst: dict) -> str:
    """Small on-screen preview of the header that will appear on the printed paper."""
    if inst.get("logo"):
        mark = (f'<img src="data:image/png;base64,{base64.b64encode(inst["logo"]).decode("ascii")}" '
                f'alt="Institute logo">')
    else:
        mark = f'<div class="lh-mono">{html.escape(institute_initials(inst.get("name", "")))}</div>'
    name = html.escape(inst.get("name", "")) or '<span class="lh-empty">Your institute name</span>'
    lines = [x for x in (inst.get("address", ""), contact_line(inst)) if x]
    body = "<br>".join(html.escape(x) for x in lines) or '<span class="lh-empty">Address, phone and email appear here</span>'
    return (f'<div class="lh"><div class="lh-mark">{mark}</div>'
            f'<div class="lh-text"><div class="lh-name">{name}</div><div class="lh-meta">{body}</div></div></div>')


SHARED_CSS = f"""
{FONT_IMPORT}
.lh {{display:flex;align-items:center;gap:16px;background:#fff;border:1px solid #d6e0e8;
      border-bottom:2px solid #2c7894;border-radius:8px;padding:14px 18px;}}
.lh-mark {{width:60px;height:60px;flex:none;display:flex;align-items:center;justify-content:center;}}
.lh-mark img {{max-width:60px;max-height:60px;object-fit:contain;}}
.lh-mono {{width:56px;height:56px;border-radius:50%;border:2px solid #1b6685;background:#eef6fa;
           color:#174a78;font:700 17px 'Inter',sans-serif;display:flex;align-items:center;justify-content:center;}}
.lh-text {{flex:1;text-align:center;padding-right:60px;}}
.lh-name {{font:700 1.2rem 'Source Serif 4',Georgia,serif;color:#173b57;line-height:1.25;}}
.lh-meta {{font:400 .8rem 'Inter',sans-serif;color:#5b6f80;margin-top:4px;line-height:1.5;}}
.lh-empty {{color:#9aa9b6;font-style:italic;}}
@media (max-width:640px) {{.lh {{flex-direction:column;text-align:center;}} .lh-text {{padding-right:0;}}}}
"""


def run_gradio():
    with gr.Blocks(
        title=APP_TITLE,
        theme=gr.themes.Soft(
            primary_hue="cyan", secondary_hue="slate", neutral_hue="slate",
            font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        ),
        css=SHARED_CSS + """
        body, .gradio-container {background:#f2f5f8 !important;}
        .gradio-container {max-width: 1120px !important; margin: auto !important;}
        .hero {display:flex;align-items:center;gap:18px;background:#14293d;color:#fff;
               padding:24px 30px;border-radius:14px;margin-bottom:18px;border-left:6px solid #c19a52;}
        .hero img {width:64px;height:64px;flex:none;}
        .hero h1 {color:#fff !important;margin:0 0 4px !important;font:700 1.9rem 'Source Serif 4',Georgia,serif !important;}
        .hero p {color:#c9d6e2 !important;margin:0;font-size:.95rem;}
        .sec h3 {font:600 1.15rem 'Source Serif 4',Georgia,serif !important;color:#173b57;margin:.6rem 0 0 !important;}
        .sec p {color:#5b6f80;margin:0 0 .4rem !important;font-size:.9rem;}
        .block, .form {background:#fff !important;border:1px solid #dbe4ea !important;border-radius:10px !important;}
        button.primary {background:#14293d !important;border:0 !important;color:#fff !important;font-weight:600 !important;}
        button.primary:hover {background:#1b6685 !important;}
        """
    ) as demo:
        gr.HTML(f"""
        <div class="hero">
          <img src="{_logo_uri()}" alt="App logo">
          <div><h1>{APP_TITLE}</h1>
          <p>Turn your course material into a print-ready exam paper with your institute's own letterhead.</p></div>
        </div>
        """)

        gr.Markdown("### Institute details\nThese appear in the header of every page of the question paper.",
                    elem_classes="sec")
        with gr.Row():
            with gr.Column(scale=3):
                inst_name = gr.Textbox(label="Institute name", value=DEFAULT_INSTITUTE_NAME, placeholder="e.g. Greenfield Public School")
                inst_address = gr.Textbox(label="Address", value=DEFAULT_ADDRESS, placeholder="Street, city, country")
                with gr.Row():
                    inst_phone = gr.Textbox(label="Phone", value=DEFAULT_PHONE, placeholder="e.g. 051-1234567")
                    inst_email = gr.Textbox(label="Email", value=DEFAULT_EMAIL, placeholder="e.g. info@school.edu")
            with gr.Column(scale=2):
                logo_img = gr.Image(label="Institute logo (optional)", type="filepath",
                                    sources=["upload"], height=210)
        letterhead = gr.HTML(letterhead_html(institute_profile(
            DEFAULT_INSTITUTE_NAME, DEFAULT_ADDRESS, DEFAULT_PHONE, DEFAULT_EMAIL)))

        def refresh_letterhead(n, a, p, e, logo):
            try:
                return letterhead_html(institute_profile(n, a, p, e, logo))
            except ValueError:
                return letterhead_html(institute_profile(n, a, p, e))
        lh_inputs = [inst_name, inst_address, inst_phone, inst_email, logo_img]
        for comp in lh_inputs:
            comp.change(refresh_letterhead, lh_inputs, letterhead, show_progress="hidden")

        gr.Markdown("### Study material\nUpload a **PDF or Word (.docx)** chapter or notes. Extracted text is limited "
                    "to about 16,000 characters per request to avoid Groq rate-limit errors.", elem_classes="sec")
        with gr.Row():
            source = gr.File(label="Study material (PDF or DOCX)", file_types=[".pdf", ".docx"], type="filepath")
            with gr.Column():
                api_key = gr.Textbox(label="Groq API key (optional if configured in environment)", type="password")
                model = gr.Textbox(label="Model", value=DEFAULT_MODEL)
                extra = gr.Textbox(label="Additional instructions (optional)", lines=3)

        gr.Markdown("### Paper details", elem_classes="sec")
        with gr.Row():
            class_name = gr.Textbox(label="Class name (e.g. 8)", placeholder="8")
            teacher_name = gr.Textbox(label="Teacher name", placeholder="Teacher name")
            subject_name = gr.Textbox(label="Subject name", placeholder="Leave blank to auto-detect")

        gr.Markdown("### Paper pattern\nCompulsory questions cannot exceed the number of questions in a section. "
                    "Total marks count only the questions to be attempted.", elem_classes="sec")
        with gr.Row():
            mcq_n = gr.Number(label="Section A: Number of MCQs", value=10, precision=0, minimum=0)
            mcq_c = gr.Number(label="Compulsory MCQs", value=10, precision=0, minimum=0, maximum=10)
            mcq_m = gr.Number(label="Marks per MCQ", value=1, minimum=0)
        with gr.Row():
            short_n = gr.Number(label="Section B: Number of short questions", value=7, precision=0, minimum=0)
            short_c = gr.Number(label="Compulsory short questions", value=5, precision=0, minimum=0, maximum=7)
            short_m = gr.Number(label="Marks per short question", value=4, minimum=0)
        with gr.Row():
            long_n = gr.Number(label="Section C: Number of long questions", value=4, precision=0, minimum=0)
            long_c = gr.Number(label="Compulsory long questions", value=2, precision=0, minimum=0, maximum=4)
            long_m = gr.Number(label="Marks per long question", value=10, minimum=0)

        def cap(n, c):
            """Keep 'compulsory' within the section's total question count."""
            n = int(n or 0)
            c = int(c or 0)
            return gr.update(maximum=n, value=min(c, n))
        for n_box, c_box in ((mcq_n, mcq_c), (short_n, short_c), (long_n, long_c)):
            n_box.change(cap, [n_box, c_box], c_box)

        generate = gr.Button("Generate question paper", variant="primary", size="lg")
        status = gr.Markdown()
        gr.Markdown("### Question paper preview", elem_classes="sec")
        preview = gr.HTML()
        pdf_file = gr.File(label="Download question paper PDF")

        def go(f, key, a, m, sn, sm, ln, lm, mod, ins, cls, teacher, subj, ac, sc, lc,
               i_name, i_addr, i_phone, i_email, i_logo):
            try:
                paper = generate_question_paper(f, int(a), float(m), int(sn), float(sm),
                                                int(ln), float(lm), key, mod, ins,
                                                cls, teacher, subj,
                                                int(ac or 0), int(sc or 0), int(lc or 0),
                                                institute_name=i_name, address=i_addr,
                                                phone=i_phone, email=i_email, logo_file=i_logo)
                pdf = create_pdf(paper)
                return "Question paper generated successfully.", pdf_preview_html(pdf), pdf
            except Exception as e:
                return f"**Error:** {e}", "", None
        generate.click(go, [source, api_key, mcq_n, mcq_m, short_n, short_m, long_n, long_m, model, extra,
                            class_name, teacher_name, subject_name,
                            mcq_c, short_c, long_c,
                            inst_name, inst_address, inst_phone, inst_email, logo_img],
                       [status, preview, pdf_file])
    demo.launch(
        share=True,
        auth=check_credentials,
        auth_message=f"{APP_TITLE}\nAuthorised access only. Please sign in with your username and password.",
    )


def streamlit_login() -> bool:
    """Sign-in page. Returns True once the user is authenticated."""
    if st.session_state.get("authenticated"):
        return True

    st.markdown(f"""
    <style>
    {FONT_IMPORT}
    .stApp {{background:#f2f5f8;}}
    header[data-testid="stHeader"], footer {{background:transparent;visibility:hidden;}}
    .block-container {{max-width:1180px;padding-top:3.5rem;}}
    .login-brand {{text-align:center;margin-bottom:20px;}}
    .login-brand h1 {{font-family:'Source Serif 4',Georgia,serif;color:#14293d;font-size:1.9rem;
                      font-weight:700;margin:12px 0 4px;}}
    .login-brand p {{color:#5b6f80;margin:0;font-size:.95rem;}}
    div[data-testid="stForm"] {{background:#fff;border:1px solid #dbe4ea;border-radius:14px;
             padding:28px 28px 20px;border-top:4px solid #c19a52;box-shadow:0 12px 32px rgba(20,41,61,.10);}}
    div[data-testid="stForm"] h3 {{font-family:'Source Serif 4',Georgia,serif;color:#14293d;text-align:center;margin:0 0 2px;}}
    .login-sub {{text-align:center;color:#6b7c8a;font-size:.88rem;margin-bottom:14px;}}
    div[data-testid="stForm"] button[kind="primaryFormSubmit"],
    div[data-testid="stForm"] button[kind="primary"] {{background:#14293d;border:0;border-radius:8px;
             color:#fff;font-weight:600;padding:.6rem 1rem;}}
    div[data-testid="stForm"] button:hover {{background:#1b6685;}}
    .login-foot {{text-align:center;color:#7d8c99;font-size:.78rem;margin-top:16px;}}
    </style>
    """, unsafe_allow_html=True)
    st.markdown(
        '<div class="login-brand">'
        f'<img src="{_logo_uri()}" alt="App logo" width="72">'
        f'<h1>{APP_TITLE}</h1>'
        '<p>Create print-ready exam papers from your course material</p>'
        '</div>',
        unsafe_allow_html=True)

    _, mid, _ = st.columns([1, 1.15, 1])
    with mid:
        with st.form("login_form", clear_on_submit=False):
            st.markdown("### Welcome back")
            st.markdown('<div class="login-sub">Sign in to continue to your workspace</div>',
                        unsafe_allow_html=True)
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
        if submitted:
            now = time.time()
            locked_for = st.session_state.get("lock_until", 0) - now
            if locked_for > 0:
                st.error(f"Too many failed attempts. Please wait {int(locked_for) + 1} seconds.")
            elif check_credentials(username, password):
                st.session_state["authenticated"] = True
                st.session_state["login_fails"] = 0
                st.rerun()
            else:
                fails = st.session_state.get("login_fails", 0) + 1
                st.session_state["login_fails"] = fails
                if fails >= 5:
                    st.session_state["lock_until"] = now + 30
                    st.session_state["login_fails"] = 0
                    st.error("Too many failed attempts. Please wait 30 seconds and try again.")
                else:
                    st.error("Incorrect username or password.")
        st.markdown('<div class="login-foot">Authorised users only</div>', unsafe_allow_html=True)
    return False


STREAMLIT_CSS = f"""
<style>
{SHARED_CSS}
html, body, .stApp, [class*="css"] {{font-family:'Inter',system-ui,sans-serif;}}
.stApp {{background:#f2f5f8;}}
header[data-testid="stHeader"] {{background:transparent;}}
section[data-testid="stSidebar"] {{background:#e8eef3;border-right:1px solid #d3dde5;}}
.block-container {{max-width:1120px;padding-top:1.6rem;padding-bottom:3rem;}}
.pa-hero {{display:flex;align-items:center;gap:20px;background:#14293d;border-radius:14px;
           padding:24px 30px;margin-bottom:22px;border-left:6px solid #c19a52;}}
.pa-hero img {{width:64px;height:64px;flex:none;}}
.pa-hero h1 {{font-family:'Source Serif 4',Georgia,serif;color:#fff;font-size:2rem;font-weight:700;
              margin:0 0 4px;padding:0;line-height:1.2;}}
.pa-hero p {{color:#c9d6e2;margin:0;font-size:.95rem;}}
.sec-title {{font-family:'Source Serif 4',Georgia,serif;color:#173b57;font-size:1.2rem;font-weight:600;margin:0;}}
.sec-sub {{color:#5b6f80;font-size:.88rem;margin:2px 0 12px;}}
.sec-label {{color:#173b57;font-weight:600;font-size:.95rem;margin-bottom:6px;
             padding-bottom:6px;border-bottom:2px solid #2c7894;}}
div[data-testid="stVerticalBlockBorderWrapper"] {{background:#fff;border-color:#dbe4ea;border-radius:12px;}}
div.stButton > button[kind="primary"] {{background:#14293d;border:0;border-radius:8px;color:#fff;
             font-weight:600;padding:.7rem 1.8rem;}}
div.stButton > button[kind="primary"]:hover:not(:disabled) {{background:#1b6685;}}
div.stButton > button[kind="primary"]:disabled {{background:#b9c5cf;color:#fff;}}
div[data-testid="stFileUploader"] section {{background:#f7fafc;border:1px dashed #9fb4c4;border-radius:10px;}}
div[data-testid="stMetric"] {{background:#f7fafc;border:1px solid #dbe4ea;border-radius:10px;padding:12px 16px;}}
div[data-testid="stMetricLabel"] p {{color:#5b6f80;}}
div[data-testid="stMetricValue"] {{color:#14293d;font-family:'Source Serif 4',Georgia,serif;}}
</style>
"""


def _section(title: str, sub: str = ""):
    st.markdown(f'<div class="sec-title">{title}</div><div class="sec-sub">{sub}</div>',
                unsafe_allow_html=True)


def run_streamlit():
    st.set_page_config(page_title=APP_TITLE, page_icon="🧠", layout="wide")
    if not streamlit_login():
        st.stop()
    st.markdown(STREAMLIT_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="pa-hero">'
        f'<img src="{_logo_uri()}" alt="App logo">'
        f'<div><h1>{APP_TITLE}</h1>'
        "<p>Turn your course material into a print-ready exam paper with your institute's own letterhead.</p></div>"
        '</div>',
        unsafe_allow_html=True)

    with st.sidebar:
        if st.button("Sign out", use_container_width=True):
            st.session_state.clear()
            st.rerun()
        st.header("AI configuration")
        api_key = st.text_input("Groq API key", type="password", help="Alternatively configure GROQ_API_KEY in Streamlit secrets.")
        model = st.text_input("Model name", value=DEFAULT_MODEL)
        extra = st.text_area("Additional instructions", placeholder="e.g. Suitable for Grade 8; use simple language.")
        st.caption("Keep your API key private. Do not put it in public source code.")

    # --- Institute details -------------------------------------------------
    with st.container(border=True):
        _section("Institute details", "These appear in the header of every page of the question paper.")
        left, right = st.columns([3, 2], gap="large")
        with left:
            inst_name = st.text_input("Institute name", value=DEFAULT_INSTITUTE_NAME, placeholder="e.g. Greenfield Public School")
            inst_address = st.text_input("Address", value=DEFAULT_ADDRESS, placeholder="Street, city, country")
            p1, p2 = st.columns(2)
            with p1:
                inst_phone = st.text_input("Phone", value=DEFAULT_PHONE, placeholder="e.g. 051-1234567")
            with p2:
                inst_email = st.text_input("Email", value=DEFAULT_EMAIL, placeholder="e.g. info@school.edu")
        with right:
            logo_up = st.file_uploader("Institute logo (optional)", type=["png", "jpg", "jpeg", "webp"],
                                       help="A square or wide image under 5 MB works best. Without a logo, "
                                            "a monogram of the institute's initials is used.")
        logo_bytes = logo_up.getvalue() if logo_up is not None else None
        try:
            preview_inst = institute_profile(inst_name, inst_address, inst_phone, inst_email, logo_bytes)
        except ValueError as e:
            st.warning(str(e))
            preview_inst = institute_profile(inst_name, inst_address, inst_phone, inst_email)
        st.markdown('<div class="sec-sub" style="margin:6px 0 6px">Letterhead preview</div>', unsafe_allow_html=True)
        st.markdown(letterhead_html(preview_inst), unsafe_allow_html=True)

    # --- Study material ----------------------------------------------------
    with st.container(border=True):
        _section("Study material",
                 "Upload a PDF or Word chapter or notes. Extracted text is limited to about 16,000 "
                 "characters per request to avoid Groq rate-limit errors.")
        uploaded = st.file_uploader("Upload study material", type=["pdf", "docx"],
                                    label_visibility="collapsed")

    # --- Paper details -----------------------------------------------------
    with st.container(border=True):
        _section("Paper details")
        d1, d2, d3 = st.columns(3)
        with d1:
            class_name = st.text_input("Class name", placeholder="e.g. 8")
        with d2:
            teacher_name = st.text_input("Teacher name")
        with d3:
            subject_name = st.text_input("Subject name", placeholder="Leave blank to auto-detect")

    # --- Pattern -----------------------------------------------------------
    with st.container(border=True):
        _section("Question paper pattern",
                 "Compulsory questions cannot exceed the number of questions in a section.")
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown('<div class="sec-label">Section A: MCQs</div>', unsafe_allow_html=True)
            mcq_n = st.number_input("Number of MCQs", min_value=0, value=10, step=1)
            mcq_c = st.number_input("Compulsory MCQs", min_value=0, max_value=int(mcq_n),
                                    value=int(mcq_n), step=1,
                                    help="Cannot exceed the number of MCQs.")
            mcq_m = st.number_input("Marks per MCQ", min_value=0.0, value=1.0, step=0.5)
        with c2:
            st.markdown('<div class="sec-label">Section B: Short questions</div>', unsafe_allow_html=True)
            short_n = st.number_input("Number of short questions", min_value=0, value=7, step=1)
            short_c = st.number_input("Compulsory short questions", min_value=0, max_value=int(short_n),
                                      value=min(5, int(short_n)), step=1,
                                      help="Cannot exceed the number of short questions.")
            short_m = st.number_input("Marks per short question", min_value=0.0, value=4.0, step=0.5)
        with c3:
            st.markdown('<div class="sec-label">Section C: Long questions</div>', unsafe_allow_html=True)
            long_n = st.number_input("Number of long questions", min_value=0, value=4, step=1)
            long_c = st.number_input("Compulsory long questions", min_value=0, max_value=int(long_n),
                                     value=min(2, int(long_n)), step=1,
                                     help="Cannot exceed the number of long questions.")
            long_m = st.number_input("Marks per long question", min_value=0.0, value=10.0, step=0.5)

        total = mcq_c*mcq_m + short_c*short_m + long_c*long_m
        m1, m2, m3 = st.columns(3)
        m1.metric("Total marks", f"{total:g}")
        m2.metric("Passing marks (40%)", passing_marks(total))
        m3.metric("Questions to attempt", int(mcq_c + short_c + long_c))
        st.caption(f"Compulsory to attempt: Section A {int(mcq_c)} of {int(mcq_n)}  |  "
                   f"Section B {int(short_c)} of {int(short_n)}  |  Section C {int(long_c)} of {int(long_n)}")

    if st.button("Generate question paper", type="primary", disabled=uploaded is None):
        try:
            with st.spinner("Reading study material and generating questions..."):
                # Save Streamlit upload to a temporary file for shared parser.
                suffix = Path(uploaded.name).suffix.lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.getvalue())
                    temp_input = tmp.name
                try:
                    paper = generate_question_paper(temp_input, mcq_n, mcq_m, short_n,
                                                    short_m, long_n, long_m, api_key, model, extra,
                                                    class_name, teacher_name, subject_name,
                                                    int(mcq_c), int(short_c), int(long_c),
                                                    institute_name=inst_name, address=inst_address,
                                                    phone=inst_phone, email=inst_email,
                                                    logo_file=logo_bytes)
                    pdf_path = create_pdf(paper)
                finally:
                    try:
                        os.unlink(temp_input)
                    except OSError:
                        pass
            st.session_state["paper_text"] = paper_to_text(paper)
            st.session_state["paper_slug"] = file_slug(paper["_config"]["institute"]["name"])
            with open(pdf_path, "rb") as f:
                st.session_state["paper_pdf"] = f.read()
            st.session_state["paper_pages"] = pdf_to_page_images(pdf_path)
            st.success("Question paper generated.")
        except Exception as e:
            st.error(str(e))

    if "paper_text" in st.session_state:
        slug = st.session_state.get("paper_slug", "Institute")
        with st.container(border=True):
            _section("Question paper preview")
            d1, d2, _ = st.columns([1, 1, 2])
            with d1:
                st.download_button("Download question paper (PDF)", data=st.session_state["paper_pdf"],
                                   file_name=f"{slug}_Question_Paper.pdf", mime="application/pdf")
            with d2:
                st.download_button("Download editable text copy", data=st.session_state["paper_text"],
                                   file_name=f"{slug}_Question_Paper.txt", mime="text/plain")
            pages = st.session_state.get("paper_pages") or []
            if pages:
                st.caption("This is the exact PDF you will download.")
                _, mid, _ = st.columns([1, 3, 1])
                with mid:
                    for img in pages:
                        st.image(img, width=780)
            else:
                st.warning(PREVIEW_HELP)


if __name__ == "__main__":
    if "--gradio" in sys.argv:
        run_gradio()
    else:
        run_streamlit()
