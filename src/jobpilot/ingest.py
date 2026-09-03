"""Turn an uploaded resume into the structured Markdown JobPilot indexes.

Asking someone to hand-convert a Word resume before they can try the tool is
a real barrier, and the format is not arbitrary: the headings decide how the
resume is chunked, and the chunks are what job requirements get matched
against. So the conversion is done here and then shown to the user to edit,
rather than applied silently. A wrong guess about a heading quietly degrades
every score afterwards, which is exactly the class of failure this project
tries not to hide.

.docx is read with the standard library (it is a zip of XML). PDF needs a
third-party extractor and degrades to a clear message if none is installed.
"""
from __future__ import annotations

import io
import re
import zipfile
from xml.etree import ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

SECTION_WORDS = {
    "summary": "Summary", "profile": "Summary", "objective": "Summary",
    "about": "Summary", "professional summary": "Summary",
    "experience": "Experience", "work experience": "Experience",
    "professional experience": "Experience", "employment": "Experience",
    "employment history": "Experience", "work history": "Experience",
    "education": "Education", "academic background": "Education",
    "skills": "Skills", "technical skills": "Skills", "core competencies": "Skills",
    "competencies": "Skills", "technologies": "Skills",
    "projects": "Projects", "selected projects": "Projects",
    "certifications": "Certifications", "certificates": "Certifications",
    "licenses": "Certifications", "awards": "Awards", "publications": "Publications",
}

BULLET_CHARS = "-*•◦▪·‣–—"
DATE_RE = re.compile(
    r"(19|20)\d{2}\s*[-–—to]+\s*((19|20)\d{2}|present|current|now)", re.I)
CONTACT_RE = re.compile(r"@|\(\d{3}\)|\d{3}[-.]\d{3}[-.]\d{4}|linkedin\.com|github\.com",
                        re.I)


# ----------------------------------------------------------------- extraction

def _docx_lines(data: bytes) -> list[tuple[str, bool, str]]:
    """(text, is_bullet, style) per paragraph, from a .docx."""
    out: list[tuple[str, bool, str]] = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("word/document.xml")
    root = ET.fromstring(xml)
    for para in root.iter(f"{W}p"):
        text = "".join(t.text or "" for t in para.iter(f"{W}t")).strip()
        if not text:
            continue
        pr = para.find(f"{W}pPr")
        style, bullet = "", False
        if pr is not None:
            st = pr.find(f"{W}pStyle")
            if st is not None:
                style = st.get(f"{W}val", "")
            bullet = pr.find(f"{W}numPr") is not None or "ListParagraph" in style
        out.append((text, bullet, style))
    return out


def _pdf_lines(data: bytes) -> list[tuple[str, bool, str]]:
    try:
        from pdfminer.high_level import extract_text          # type: ignore
    except ImportError:
        raise RuntimeError(
            "Reading PDF needs one extra package. Either run "
            "'pip install pdfminer.six' and try again, or save your resume as "
            ".docx or .txt, which work without it.")
    text = extract_text(io.BytesIO(data)) or ""
    if not text.strip():
        raise RuntimeError(
            "No text could be read from that PDF. If it is a scan or an image, "
            "it needs OCR first - a .docx or .txt copy is the quickest fix.")
    return [(ln.strip(), ln.strip()[:1] in BULLET_CHARS, "")
            for ln in text.splitlines() if ln.strip()]


def _plain_lines(data: bytes) -> list[tuple[str, bool, str]]:
    text = data.decode("utf-8", errors="replace")
    return [(ln.strip(), ln.strip()[:1] in BULLET_CHARS, "")
            for ln in text.splitlines() if ln.strip()]


def extract(filename: str, data: bytes) -> list[tuple[str, bool, str]]:
    name = filename.lower()
    if name.endswith(".docx"):
        return _docx_lines(data)
    if name.endswith(".pdf"):
        return _pdf_lines(data)
    if name.endswith((".txt", ".md", ".markdown")):
        return _plain_lines(data)
    if name.endswith(".doc"):
        raise RuntimeError(
            "Old .doc files cannot be read directly. Open it in Word and use "
            "Save As to make a .docx, then upload that.")
    raise RuntimeError(f"Cannot read {filename}. Upload a .docx, .pdf, .txt or .md.")


# ---------------------------------------------------------------- structuring

def _section_of(line: str) -> str | None:
    """Is this line a section heading like EXPERIENCE or 'Technical Skills'?

    Real resumes qualify their headings - "Core Technical Skills", "Relevant
    Work Experience", "Professional Certifications". Matching only the exact
    phrase misses those, and a missed heading is worse than it sounds: the
    line stops being a heading and is glued onto the paragraph above it, so
    an entire skills list ends up inside the summary as one enormous chunk.
    So the last word or two is checked as well.
    """
    t = re.sub(r"[^a-z ]", "", line.lower()).strip()
    words = t.split()
    if not words or len(words) > 4:
        return None
    if t in SECTION_WORDS:
        return SECTION_WORDS[t]
    for n in (2, 1):
        if len(words) > n and " ".join(words[-n:]) in SECTION_WORDS:
            return SECTION_WORDS[" ".join(words[-n:])]
    return None


def _looks_like_job(line: str) -> bool:
    """A job or degree heading: has a date range, or Title at/-/| Company."""
    if len(line.split()) > 16:
        return False
    if DATE_RE.search(line):
        return True
    return bool(re.match(r"^[A-Z][\w&/,. ]{2,40}\s+(?:at|[-–|@])\s+[A-Z][\w&/,. ]{2,40}$",
                         line.strip()))


def to_markdown(lines: list[tuple[str, bool, str]]) -> tuple[str, list[str]]:
    """Build the structured resume. Returns (markdown, warnings)."""
    warnings: list[str] = []
    out: list[str] = []
    name, contact = "", ""

    # The name is the first substantial line; contact details usually follow.
    idx = 0
    for i, (text, _, _) in enumerate(lines[:6]):
        if _section_of(text):
            break
        if not name and 1 <= len(text.split()) <= 6 and not CONTACT_RE.search(text):
            name, idx = text, i + 1
            continue
        if name and CONTACT_RE.search(text):
            contact = text if not contact else contact + " | " + text
            idx = i + 1
    if not name:
        name, idx = "Your Name", 0
        warnings.append("Could not find your name at the top - fill it in.")

    out.append(f"# {name}")
    if contact:
        out.append(contact)
    else:
        warnings.append("No contact line found. Add one under your name.")

    section = ""
    seen_sections: set[str] = set()
    body_since_heading = 0

    for text, is_bullet, style in lines[idx:]:
        found = _section_of(text)
        if found:
            section = found
            seen_sections.add(found)
            out += ["", f"## {found}"]
            body_since_heading = 0
            continue

        if section in ("Experience", "Education", "Projects") and not is_bullet \
                and _looks_like_job(text):
            out.append(f"### {text}")
            body_since_heading = 0
            continue

        body = text.lstrip(BULLET_CHARS + " ").strip()
        if not body:
            continue
        if is_bullet or section in ("Experience", "Projects", "Certifications"):
            out.append(f"- {body}")
        else:
            out.append(body)
        body_since_heading += 1

    if "Experience" not in seen_sections:
        warnings.append(
            "No Experience heading was found, so nothing was split into roles. "
            "Add '## Experience' above your jobs.")
    if "Skills" not in seen_sections:
        warnings.append("No Skills section found - add one, it matches strongly.")

    md = "\n".join(out).strip() + "\n"
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md, warnings
