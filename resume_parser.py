import os
import re
from typing import Any

import pdfplumber
from PyPDF2 import PdfReader
from docx import Document

from preprocessing import extract_skills, extract_top_keywords, preprocess_for_matching

SECTION_HEADERS = {
    "education": [
        "education", "academic background", "academic qualifications",
        "qualifications", "educational background",
    ],
    "experience": [
        "experience", "work experience", "professional experience",
        "employment history", "work history", "career history", "internships",
    ],
    "skills": [
        "skills", "technical skills", "core competencies", "technologies",
        "key skills", "skill set",
    ],
    "certifications": [
        "certifications", "certificates", "licenses", "certifications & courses",
        "courses & certifications", "training",
    ],
    "projects": [
        "projects", "key projects", "academic projects", "personal projects",
        "selected projects",
    ],
    "summary": [
        "summary", "professional summary", "profile", "objective", "career objective",
        "about me",
    ],
}

DEGREE_PATTERN = re.compile(
    r"\b(b\.?tech|b\.?e\.?|b\.?sc|b\.?c\.?a|b\.?a\.?|m\.?tech|m\.?e\.?|m\.?sc|m\.?c\.?a|m\.?b\.?a|"
    r"ph\.?d|bachelor(?:'s)?|master(?:'s)?|diploma|associate\s+degree|university|institute\s+of\s+technology)\b",
    re.IGNORECASE,
)

CERT_PATTERN = re.compile(
    r"\b(certified|certification|aws\s+certified|azure\s+(?:fundamentals|administrator|developer)|"
    r"google\s+cloud|oracle\s+certified|pmp|scrum\s+master|comptia|cisco|ccna|coursera|udemy|nptel)\b",
    re.IGNORECASE,
)

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(
    r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4,6}\b"
)


def extract_text_from_pdf(filepath: str) -> str:
    """Extract text from PDF using pdfplumber with PyPDF2 fallback."""
    pages_text: list[str] = []
    try:
        with pdfplumber.open(filepath) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                if text.strip():
                    pages_text.append(text)
    except Exception:
        pages_text = []

    if not "\n".join(pages_text).strip():
        try:
            reader = PdfReader(filepath)
            for page in reader.pages:
                text = page.extract_text() or ""
                if text.strip():
                    pages_text.append(text)
        except Exception as exc:
            raise ValueError(f"Could not read PDF file: {exc}") from exc

    return "\n".join(pages_text).strip()


def extract_text_from_docx(filepath: str) -> str:
    """Extract text from DOCX paragraphs and tables."""
    try:
        doc = Document(filepath)
    except Exception as exc:
        raise ValueError(f"Could not read DOCX file: {exc}") from exc

    parts: list[str] = []
    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text.strip())

    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(dict.fromkeys(row_cells)))

    return "\n".join(parts).strip()


def extract_text_from_file(filepath: str) -> str:
    """Dispatch text extraction based on file extension."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(filepath)
    if ext == ".docx":
        return extract_text_from_docx(filepath)
    raise ValueError("Unsupported file type. Only PDF and DOCX files are allowed.")


def _identify_header(line: str) -> str | None:
    """Determine if a short line corresponds to a known resume section header."""
    cleaned = re.sub(r"[:\-|•*]+$", "", line.strip()).strip().lower()
    if not cleaned or len(cleaned.split()) > 5:
        return None
    for section, aliases in SECTION_HEADERS.items():
        if cleaned in aliases:
            return section
    return None


def _split_into_sections(raw_text: str) -> dict[str, list[str]]:
    """Group resume lines under recognized section headers."""
    sections: dict[str, list[str]] = {key: [] for key in SECTION_HEADERS}
    sections["header"] = []

    current_section = "header"
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        detected = _identify_header(line)
        if detected:
            current_section = detected
            continue
        sections[current_section].append(line)

    return sections


def _extract_candidate_name(raw_text: str, email: str | None) -> str | None:
    """Heuristically identify candidate name from the top lines of the resume."""
    ignored_terms = {
        "resume", "curriculum vitae", "cv", "profile", "summary", "contact",
        "email", "phone", "mobile", "address", "linkedin", "github", "portfolio",
    }
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()][:8]
    for line in lines:
        if EMAIL_PATTERN.search(line) or "http" in line.lower() or "www." in line.lower():
            continue
        if any(char.isdigit() for char in line):
            continue
        cleaned = re.sub(r"[^A-Za-z\s.'-]", " ", line).strip()
        words = [w for w in cleaned.split() if len(w) > 1]
        if 1 < len(words) <= 4 and cleaned.lower() not in ignored_terms:
            return " ".join(w.capitalize() if w.isupper() else w for w in words)

    if email:
        local_part = email.split("@")[0]
        parts = [p for p in re.split(r"[._-]+", local_part) if p.isalpha() and len(p) > 1]
        if parts:
            return " ".join(p.capitalize() for p in parts[:3])
    return None


def _extract_email(raw_text: str) -> str | None:
    match = EMAIL_PATTERN.search(raw_text)
    return match.group(0) if match else None


def _extract_phone(raw_text: str) -> str | None:
    for match in PHONE_PATTERN.finditer(raw_text):
        candidate = match.group(0).strip()
        digits = re.sub(r"\D", "", candidate)
        # Filter out year ranges like 2020-2024 or short numbers
        if 10 <= len(digits) <= 15:
            return candidate
    return None


def _extract_education(sections: dict[str, list[str]], raw_text: str) -> list[str]:
    items = [line for line in sections.get("education", []) if len(line) > 3]
    if items:
        return items[:8]

    fallback: list[str] = []
    for line in raw_text.splitlines():
        clean_line = line.strip()
        if clean_line and DEGREE_PATTERN.search(clean_line):
            if clean_line not in fallback:
                fallback.append(clean_line)
    return fallback[:6]


def _extract_experience(sections: dict[str, list[str]], raw_text: str) -> list[str]:
    items = [line for line in sections.get("experience", []) if len(line) > 4]
    if items:
        return items[:12]

    role_pattern = re.compile(
        r"\b(intern|developer|engineer|analyst|tester|scientist|consultant|architect|manager)\b",
        re.IGNORECASE,
    )
    fallback: list[str] = []
    for line in raw_text.splitlines():
        clean_line = line.strip()
        if (
            clean_line
            and role_pattern.search(clean_line)
            and re.search(r"\b(19|20)\d{2}\b|\byears?\b|\bmonths?\b", clean_line, re.IGNORECASE)
        ):
            if clean_line not in fallback:
                fallback.append(clean_line)
    return fallback[:8]


def _extract_certifications(sections: dict[str, list[str]], raw_text: str) -> list[str]:
    items = [line for line in sections.get("certifications", []) if len(line) > 3]
    if items:
        return items[:8]

    fallback: list[str] = []
    for line in raw_text.splitlines():
        clean_line = line.strip()
        if clean_line and CERT_PATTERN.search(clean_line):
            if clean_line not in fallback:
                fallback.append(clean_line)
    return fallback[:6]


def _extract_projects(sections: dict[str, list[str]]) -> list[str]:
    items = [line for line in sections.get("projects", []) if len(line) > 4]
    return items[:10]


def parse_and_analyze_resume(filepath: str, corpus: list[str] | None = None) -> dict[str, Any]:
    """Parse a PDF/DOCX resume, extract structured entities, and run NLP analysis."""
    raw_text = extract_text_from_file(filepath)
    if not raw_text or len(raw_text.strip()) < 20:
        raise ValueError(
            "Unable to extract meaningful text from the uploaded file. "
            "Please ensure the PDF or DOCX is text-based (not a scanned image)."
        )

    cleaned_text = preprocess_for_matching(raw_text)
    sections = _split_into_sections(raw_text)

    candidate_email = _extract_email(raw_text)
    candidate_phone = _extract_phone(raw_text)
    candidate_name = _extract_candidate_name(raw_text, candidate_email)

    education = _extract_education(sections, raw_text)
    experience = _extract_experience(sections, raw_text)
    certifications = _extract_certifications(sections, raw_text)
    projects = _extract_projects(sections)
    skills = extract_skills(raw_text)
    top_keywords = extract_top_keywords(raw_text, corpus=corpus, top_n=15)

    missing_sections: list[str] = []
    checks = [
        ("Candidate Name", bool(candidate_name), 10),
        ("Contact Email", bool(candidate_email), 10),
        ("Phone Number", bool(candidate_phone), 10),
        ("Technical Skills", len(skills) > 0, 25),
        ("Education", len(education) > 0, 15),
        ("Work Experience", len(experience) > 0, 15),
        ("Projects", len(projects) > 0, 10),
        ("Certifications", len(certifications) > 0, 5),
    ]

    completeness_score = 0.0
    for label, present, weight in checks:
        if present:
            completeness_score += weight
        else:
            missing_sections.append(label)

    word_count = len(raw_text.split())
    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned_text,
        "candidate_name": candidate_name,
        "candidate_email": candidate_email,
        "candidate_phone": candidate_phone,
        "education": education,
        "skills": skills,
        "experience": experience,
        "certifications": certifications,
        "projects": projects,
        "missing_sections": missing_sections,
        "top_keywords": top_keywords,
        "word_count": word_count,
        "completeness_score": round(completeness_score, 1),
    }
