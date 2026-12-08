import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class ExtractedSection:
    heading: str
    outcomes: tuple[str, ...]


OUTCOME_HEADING_RE = re.compile(
    r"\b("
    r"course\s+learning\s+outcomes?|"
    r"learning\s+outcomes?|"
    r"course\s+outcomes?|"
    r"acts\s+outcomes?(?:\s*\(if\s+applicable\))?|"
    r"student\s+learning\s+outcomes?|"
    r"student\s+learning\s+outcomes?\s+for\s+this\s+course|"
    r"expected\s+student\s+learning\s+outcomes?|"
    r"expected\s+student\s+outcomes?|"
    r"student\s+outcomes?|"
    r"slo(?:s)?\b|"
    r"objectives?"
    r")\b",
    re.IGNORECASE,
)

COURSE_DESCRIPTION_HEADING_RE = re.compile(
    r"\b("
    r"course\s+description|"
    r"catalog\s+description|"
    r"course\s+overview|"
    r"description\s+of\s+course"
    r")\b",
    re.IGNORECASE,
)

STOP_HEADING_RE = re.compile(
    r"\b("
    r"assessment|evaluation|grading|grade\s+scale|"
    r"attendance|schedule|calendar|"
    r"required\s+(text|texts|materials)|textbook|materials|"
    r"polic(y|ies)|accommodations|disabilit(y|ies)|"
    r"academic\s+integrity|honesty|"
    r"course\s+description|catalog\s+description|"
    r"course\s+content|course\s+outline|content/outline|outline|"
    r"instructor|contact\s+information|office\s+hours|"
    r"assignments?|exams?|tests?|quizzes?|"
    r"late\s+work|make-?up|"
    r"technology|technical\s+support|communication|"
    r"important\s+dates?|"
    r"tentative\s+schedule"
    r")\b",
    re.IGNORECASE,
)

ASSIGNMENT_HEADING_KEYWORD_RE = re.compile(
    r"\b("
    r"assignments?|major\s+assignments?|writing\s+assignments?|"
    r"graded\s+work|coursework|work\s+for\s+this\s+course|"
    r"projects?|papers?|essays?|portfolio|"
    r"discussion\s+boards?|discussions?|journals?|reflections?|"
    r"peer\s+review|presentation|presentations?|homework"
    r")\b",
    re.IGNORECASE,
)

_SEMANTIC_HEADING_MODEL = None
_SEMANTIC_HEADING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_ASSIGNMENT_HEADING_CANONICALS = (
    "Assignments",
    "Major Assignments",
    "Graded Work",
    "Coursework",
    "Projects and Papers",
    "Writing Assignments",
    "Essay Assignments",
    "Paper Assignments",
    "Portfolio",
    "Discussion Board",
    "Peer Review",
)


def _get_semantic_heading_model():
    global _SEMANTIC_HEADING_MODEL
    if _SEMANTIC_HEADING_MODEL is not None:
        return _SEMANTIC_HEADING_MODEL
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return None
    _SEMANTIC_HEADING_MODEL = SentenceTransformer(_SEMANTIC_HEADING_MODEL_NAME)
    return _SEMANTIC_HEADING_MODEL


def _semantic_heading_match(text: str, targets: tuple[str, ...], threshold: float) -> bool:
    model = _get_semantic_heading_model()
    if model is None:
        return False
    import numpy as np

    vecs = model.encode([text, *targets], normalize_embeddings=True, show_progress_bar=False)
    emb = np.asarray(vecs, dtype=np.float32)
    scores = emb[1:] @ emb[0]
    return float(scores.max(initial=-1.0)) >= threshold


def is_assignment_heading(line: str) -> bool:
    if not line:
        return False
    line_norm = re.sub(r"(assignments?)(?=[A-Za-z])", r"\1 ", line, flags=re.IGNORECASE)
    compact = " ".join(line_norm.split()).strip().lower().replace("↑", "")
    if ASSIGNMENT_HEADING_KEYWORD_RE.search(line_norm) and (
        looks_like_heading(line)
        or compact.startswith(
            (
                "assignments",
                "major assignments",
                "major writing assignments",
                "writing assignments",
                "course assignments",
                "graded work",
                "coursework",
            )
        )
    ):
        return True
    if not looks_like_heading(line):
        return False
    return _semantic_heading_match(line, _ASSIGNMENT_HEADING_CANONICALS, threshold=0.60)

BULLET_START_RE = re.compile(
    r"^\s*(?:"
    r"[-*•●·]\s+|"
    r"[❑□]\s*|"
    r"[eE]@?\s+(?=[A-Z])|"
    r"[o]\s+|"
    r"ò\s+|"
    r"\(?\d{1,3}\)?[.)]\s+|"
    r"[A-Za-z][.)]\s+"
    r")"
)

TAG_SPLIT_RE = re.compile(r"\b(?:LO|GEO|SO|MD|E)\s*\d{1,3}\s*:", re.IGNORECASE)
GENERIC_PREFACE_RE = re.compile(
    r"^\s*(?:upon|by)\s+completion\b.*\bable\s+to\b\s*[:.]*\s*$",
    re.IGNORECASE,
)
URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
PAGE_FRACTION_RE = re.compile(r"\b\d+\s*/\s*\d+\b")
INCOMPLETE_TRAILING_RE = re.compile(r":\s*$")
SPACED_LETTERS_RE = re.compile(r"(?:\b[A-Za-z]\b\s+){3,}\b[A-Za-z]\b")

COMMON_GROUND_EXCLUDED_PDFS = {
    "ENG 101 - English Composition I -.pdf",
}


def read_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    parts: list[str] = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text:
            parts.append(text)
    return "\n".join(parts)


def _find_tesseract_exe() -> str | None:
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


def ocr_pdf_text(pdf_path: Path, max_pages: int = 6) -> str:
    tesseract_exe = _find_tesseract_exe()
    if not tesseract_exe:
        raise RuntimeError("tesseract not found")

    import fitz
    import pytesseract
    from PIL import Image

    pytesseract.pytesseract.tesseract_cmd = tesseract_exe

    doc = fitz.open(str(pdf_path))
    try:
        page_count = min(len(doc), max_pages)
        parts: list[str] = []
        matrix = fitz.Matrix(2, 2)
        for i in range(page_count):
            page = doc.load_page(i)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            parts.append(pytesseract.image_to_string(img))
        return "\n".join(parts)
    finally:
        doc.close()


def _split_embedded_tags(line: str) -> list[str]:
    matches = list(TAG_SPLIT_RE.finditer(line))
    if not matches:
        return [line]
    segments: list[str] = []
    if matches[0].start() > 0:
        prefix = line[: matches[0].start()].strip()
        if prefix:
            segments.append(prefix)
    for idx, m in enumerate(matches):
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(line)
        segment = line[start:end].strip()
        if segment:
            segments.append("- " + segment)
    return segments or [line]


def _split_glyph_bullets(line: str) -> list[str]:
    if "/gL" not in line:
        return [line]
    parts = [p.strip() for p in line.split("/gL")]
    out: list[str] = []
    for idx, p in enumerate(parts):
        if not p:
            continue
        if idx == 0:
            out.append(p)
        else:
            out.append("- " + p)
    return out or [line]


def _split_inline_bullets(line: str) -> list[str]:
    for sym in ["●", "•", "·"]:
        if sym not in line:
            continue
        parts = [p.strip() for p in line.split(sym)]
        out: list[str] = []
        for idx, p in enumerate(parts):
            if not p:
                continue
            if idx == 0:
                out.append(p)
            else:
                out.append("- " + p)
        return out or [line]
    return [line]


def _trim_at_noise_phrases(line: str) -> str:
    for phrase in [
        "Technical Support",
        "Need help with technology?",
        "Help Desk Link:",
        "Course Goals",
    ]:
        pos = line.find(phrase)
        if pos != -1:
            return line[:pos].strip()
    return line


def _is_slug_fragment(line: str) -> bool:
    compact = line.strip()
    if " " in compact:
        return False
    if len(compact) < 12:
        return False
    if "-" in compact or "_" in compact:
        return True
    return False


def _clean_noise_from_line(line: str) -> str:
    line = (
        line.replace("ΓÇó", "•")
        .replace("â€¢", "•")
        .replace("ï‚·", "•")
        .replace("ï¿½", "•")
    )
    line = _trim_at_noise_phrases(line)
    lowered = line.lower()

    if re.match(r"^\d{1,2}\.\s*\d{1,2}\.", line) and (
        "오전" in line or "오후" in line or re.search(r"\b(?:AM|PM)\b", line)
    ):
        if " - " in line:
            line = line.rsplit(" - ", 1)[-1].strip()
        else:
            return ""

    if "simple syllabus" in lowered or "simplesyllabus.com" in lowered:
        line = URL_RE.sub("", line)
        line = re.sub(r"\bsimple syllabus\b", "", line, flags=re.IGNORECASE)
        line = re.sub(r"\bmode=view&print=true\b", "", line, flags=re.IGNORECASE)
        fractions = list(PAGE_FRACTION_RE.finditer(line))
        if fractions:
            tail = line[fractions[-1].end() :].strip()
            line = tail
        else:
            line = line.strip()
    else:
        line = URL_RE.sub("", line)

    line = " ".join(line.split())
    if SPACED_LETTERS_RE.search(line):
        line = SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), line)
        line = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", line)
        line = " ".join(line.split())
    if _is_slug_fragment(line):
        return ""
    return line


def to_lines(text: str) -> list[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "")
    raw_lines = text.split("\n")
    lines: list[str] = []
    for line in raw_lines:
        cleaned = " ".join(line.replace("\t", " ").split())
        cleaned = _clean_noise_from_line(cleaned)
        if not cleaned.strip():
            lines.append("")
            continue
        exploded: list[str] = []
        for p in _split_glyph_bullets(cleaned):
            for q in _split_inline_bullets(p):
                exploded.extend(_split_embedded_tags(q))
        for p in exploded:
            p = p.strip()
            p = _clean_noise_from_line(p)
            if p:
                lines.append(p)
            else:
                lines.append("")
    return lines


def looks_like_heading(line: str) -> bool:
    if not line:
        return False
    if len(line) > 110:
        return False
    if line.endswith(":"):
        return True
    words = [w for w in re.split(r"\s+", line) if w]
    if len(words) > 14:
        return False
    letters = [c for c in line if c.isalpha()]
    if not letters:
        return False
    upper_ratio = sum(1 for c in letters if c.isupper()) / max(1, len(letters))
    if upper_ratio >= 0.75:
        return True
    title_like = sum(1 for w in words if w[:1].isupper()) / max(1, len(words))
    return title_like >= 0.65


def is_outcome_heading(line: str) -> bool:
    line_norm = re.sub(r"(outcomes?)(?=[A-Za-z])", r"\1 ", line, flags=re.IGNORECASE)
    line_norm = re.sub(r"(objectives?)(?=[A-Za-z])", r"\1 ", line_norm, flags=re.IGNORECASE)
    if not OUTCOME_HEADING_RE.search(line_norm):
        return False
    if looks_like_heading(line):
        return True
    compact = " ".join(line_norm.split()).strip().lower()
    compact = compact.replace("↑", "")
    if len(compact) <= 180 and compact.startswith(
        (
            "student learning outcomes",
            "course learning outcomes",
            "course outcomes",
            "learning outcomes",
            "expected student learning outcomes",
            "course objectives",
            "objectives",
        )
    ):
        return True
    if len(compact) <= 90 and compact.startswith(
        (
            "student learning outcomes",
            "course learning outcomes",
            "course outcomes",
            "learning outcomes",
            "expected student learning outcomes",
            "course objectives",
            "objectives",
        )
    ):
        return True
    if len(compact.split()) <= 10 and compact.endswith(("outcomes", "outcomes for this course")):
        return True
    return False


def is_course_description_heading(line: str) -> bool:
    if not COURSE_DESCRIPTION_HEADING_RE.search(line):
        return False
    if looks_like_heading(line):
        return True
    compact = " ".join(line.split()).strip().lower().replace("↑", "")
    if len(compact) <= 90 and compact.startswith(("course description", "catalog description", "course overview")):
        return True
    return False


def is_stop_heading(line: str) -> bool:
    if not line:
        return False
    if is_outcome_heading(line):
        return True
    if is_course_description_heading(line):
        return True
    if is_assignment_heading(line):
        return True
    return bool(STOP_HEADING_RE.search(line)) and looks_like_heading(line)


def normalize_outcomes(block_lines: list[str]) -> tuple[str, ...]:
    items: list[str] = []
    current: list[str] = []

    def flush() -> None:
        nonlocal current
        if current:
            joined = " ".join(current).strip(" -:\u2013\u2014")
            if joined:
                items.append(joined)
            current = []

    for line in block_lines:
        if not line:
            flush()
            continue

        if BULLET_START_RE.match(line):
            flush()
            line = BULLET_START_RE.sub("", line).strip()
            current = [line] if line else []
            continue

        if current:
            current.append(line)
        else:
            current = [line]

    flush()

    deduped: list[str] = []
    seen = set()
    for item in items:
        key = re.sub(r"\s+", " ", item).strip().lower()
        if key and key not in seen:
            seen.add(key)
            deduped.append(item)

    filtered: list[str] = []
    for item in deduped:
        if is_outcome_heading(item):
            continue
        if GENERIC_PREFACE_RE.match(item):
            continue
        lowered = item.strip().lower()
        if lowered in {"variable by course/instructor", "variable by course/instructor."}:
            continue
        if lowered.startswith("http://") or lowered.startswith("https://"):
            continue
        if "simplesyllabus.com" in lowered or "simple syllabus" in lowered:
            continue
        filtered.append(item)

    return tuple(filtered)


def extract_outcome_sections(text: str) -> list[ExtractedSection]:
    lines = to_lines(text)
    sections: list[ExtractedSection] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        heading_line = line
        next_idx = i + 1
        if not is_outcome_heading(heading_line) and next_idx < len(lines):
            while next_idx < len(lines) and not lines[next_idx]:
                next_idx += 1
            if next_idx < len(lines):
                combined = f"{heading_line} {lines[next_idx]}".strip()
                if is_outcome_heading(combined) or (
                    OUTCOME_HEADING_RE.search(combined) and looks_like_heading(combined)
                ):
                    heading_line = combined
                    i = next_idx

        if not is_outcome_heading(heading_line):
            i += 1
            continue

        heading = heading_line.rstrip(":").strip()
        if len(heading) > 80:
            m = OUTCOME_HEADING_RE.search(heading_line)
            if m:
                heading = m.group(0).strip()
        block: list[str] = []
        blanks_since_content = 0
        j = i + 1
        while j < len(lines):
            next_line = lines[j]
            if is_stop_heading(next_line) and block:
                break
            if next_line:
                block.append(next_line)
                blanks_since_content = 0
            else:
                if block:
                    blanks_since_content += 1
                if blanks_since_content >= 6:
                    break
            if len(block) >= 80:
                break
            j += 1

        outcomes = normalize_outcomes(block)
        if outcomes:
            sections.append(ExtractedSection(heading=heading, outcomes=outcomes))
        i = max(i + 1, j)

    if sections:
        return sections

    idxs = [k for k, l in enumerate(lines) if OUTCOME_HEADING_RE.search(l)]
    for k in idxs[:1]:
        heading = lines[k].rstrip(":").strip() or "Outcomes"
        if len(heading) > 80:
            m = OUTCOME_HEADING_RE.search(lines[k])
            if m:
                heading = m.group(0).strip()
        block = []
        for l in lines[k + 1 : k + 61]:
            if is_stop_heading(l) and block:
                break
            block.append(l)
        outcomes = normalize_outcomes(block)
        if outcomes:
            return [ExtractedSection(heading=heading, outcomes=outcomes)]

    return []


def extract_course_description(text: str) -> str:
    lines = to_lines(text)
    i = 0
    while i < len(lines):
        line = lines[i]
        lowered = line.lower()
        if any(k in lowered for k in ["course description:", "catalog description:", "course overview:"]):
            _, after = line.split(":", 1)
            return after.strip()
        if is_course_description_heading(line):
            heading_line = line
            after = ""
            if ":" in heading_line:
                parts = heading_line.split(":", 1)
                heading_part, after_part = parts[0], parts[1]
                if is_course_description_heading(heading_part):
                    after = after_part.strip()
            if after:
                return after

            block: list[str] = []
            blanks_since_content = 0
            j = i + 1
            while j < len(lines):
                next_line = lines[j]
                if (is_stop_heading(next_line) or looks_like_heading(next_line)) and block:
                    break
                if next_line:
                    block.append(next_line)
                    blanks_since_content = 0
                else:
                    if block:
                        blanks_since_content += 1
                    if blanks_since_content >= 2:
                        break
                if len(" ".join(block)) >= 1400:
                    break
                j += 1
            desc = " ".join(block).strip()
            return desc
        i += 1
    return ""


def extract_assignment_sections(text: str) -> list[ExtractedSection]:
    lines = to_lines(text)
    sections: list[ExtractedSection] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        heading_line = line
        next_idx = i + 1
        if not is_assignment_heading(heading_line) and next_idx < len(lines):
            while next_idx < len(lines) and not lines[next_idx]:
                next_idx += 1
            if next_idx < len(lines):
                combined = f"{heading_line} {lines[next_idx]}".strip()
                if is_assignment_heading(combined):
                    heading_line = combined
                    i = next_idx

        if not is_assignment_heading(heading_line):
            i += 1
            continue

        heading = heading_line.rstrip(":").strip()
        block: list[str] = []
        blanks_since_content = 0
        j = i + 1
        while j < len(lines):
            next_line = lines[j]
            if next_line and looks_like_heading(next_line) and not is_assignment_heading(next_line) and block:
                break
            if next_line and (is_outcome_heading(next_line) or is_course_description_heading(next_line)) and block:
                break
            if next_line:
                block.append(next_line)
                blanks_since_content = 0
            else:
                if block:
                    blanks_since_content += 1
                if blanks_since_content >= 4:
                    break
            if len(block) >= 140:
                break
            j += 1

        assignments = normalize_outcomes(block)
        if assignments:
            sections.append(ExtractedSection(heading=heading, outcomes=assignments))
        i = max(i + 1, j)

    return sections


def write_folder_csv(folder: Path, rows: list[dict[str, str]]) -> Path:
    out_path = folder / "syllabus_outcomes.csv"
    fieldnames = [
        "pdf_file",
        "has_outcomes",
        "section_heading",
        "outcome_count",
        "outcomes",
        "extraction_note",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    missing = [r["pdf_file"] for r in rows if r["has_outcomes"] == "no"]
    if missing:
        missing_path = folder / "missing_outcomes.txt"
        with missing_path.open("w", encoding="utf-8") as f:
            f.write("Files with no outcomes found:\n")
            for m in missing:
                f.write(f"- {m}\n")
    
    return out_path


def write_description_csv(folder: Path, rows: list[dict[str, str]]) -> Path:
    out_path = folder / "syllabus_descriptions.csv"
    fieldnames = [
        "pdf_file",
        "has_description",
        "course_description",
        "extraction_note",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    missing = [r["pdf_file"] for r in rows if r["has_description"] == "no"]
    if missing:
        missing_path = folder / "missing_descriptions.txt"
        with missing_path.open("w", encoding="utf-8") as f:
            f.write("Files with no course description found:\n")
            for m in missing:
                f.write(f"- {m}\n")

    return out_path


def write_assignment_csv(folder: Path, rows: list[dict[str, str]]) -> Path:
    out_path = folder / "syllabus_assignments.csv"
    fieldnames = [
        "pdf_file",
        "has_assignments",
        "section_heading",
        "assignment_count",
        "assignments",
        "extraction_note",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    missing = [r["pdf_file"] for r in rows if r["has_assignments"] == "no"]
    if missing:
        missing_path = folder / "missing_assignments.txt"
        with missing_path.open("w", encoding="utf-8") as f:
            f.write("Files with no assignments section found:\n")
            for m in missing:
                f.write(f"- {m}\n")

    return out_path


def convert_word_to_pdf(folder: Path):
    try:
        import win32com.client
    except ImportError:
        print("win32com not available, skipping Word to PDF conversion.")
        return

    word = None
    try:
        for ext in ["*.docx", "*.doc", "*.rtf"]:
            for f in folder.glob(ext):
                if f.name.startswith("~"):
                    continue
                pdf_path = f.with_suffix(".pdf")
                if not pdf_path.exists():
                    if word is None:
                        word = win32com.client.Dispatch("Word.Application")
                        word.Visible = False
                    print(f"Converting to PDF: {f.name}")
                    try:
                        doc = word.Documents.Open(str(f.resolve()))
                        doc.SaveAs(str(pdf_path.resolve()), FileFormat=17)
                        doc.Close()
                    except Exception as e:
                        print(f"  Error converting {f.name}: {e}")
    finally:
        if word:
            word.Quit()


def _has_any_section_signal(text: str) -> bool:
    lines = to_lines(text)
    for line in lines[:600]:
        if not line:
            continue
        if is_outcome_heading(line):
            return True
        if is_course_description_heading(line):
            return True
        if is_assignment_heading(line):
            return True
    return False


def _smashed_text_score(text: str) -> float:
    sample = text[:8000]
    words = re.findall(r"[A-Za-z]{2,}", sample)
    if not words:
        return 0.0
    long_words = sum(1 for w in words if len(w) >= 22)
    avg_len = sum(len(w) for w in words) / max(1, len(words))
    return (long_words / max(1, len(words))) + max(0.0, (avg_len - 7.5) / 12.0)


def process_folder(folder: Path) -> Path:
    convert_word_to_pdf(folder)
    pdfs = sorted(folder.rglob("*.pdf"))
    rows: list[dict[str, str]] = []
    description_rows: list[dict[str, str]] = []
    assignment_rows: list[dict[str, str]] = []

    for pdf in pdfs:
        if pdf.name.startswith("~"):
            continue
        note = ""
        try:
            text = read_pdf_text(pdf)
            if not text.strip():
                try:
                    text = ocr_pdf_text(pdf)
                    note = "ocr"
                except Exception as ocr_err:
                    raise RuntimeError(f"No extractable text found (ocr_failed: {type(ocr_err).__name__})")

            if not note and _smashed_text_score(text) >= 0.32:
                try:
                    ocr_text = ocr_pdf_text(pdf)
                    if _smashed_text_score(ocr_text) < _smashed_text_score(text):
                        text = ocr_text
                        note = "ocr"
                except Exception:
                    pass
            sections = extract_outcome_sections(text)
            if not sections and not note:
                alpha_count = sum(1 for c in text if c.isalpha())
                if alpha_count < 200 or not _has_any_section_signal(text):
                    try:
                        ocr_text = ocr_pdf_text(pdf)
                        ocr_sections = extract_outcome_sections(ocr_text)
                        if ocr_sections:
                            text = ocr_text
                            sections = ocr_sections
                            note = "ocr"
                    except Exception:
                        pass

            course_description = extract_course_description(text)
            if not course_description and note == "ocr":
                course_description = extract_course_description(text)

            assignment_sections = extract_assignment_sections(text)

            description_rows.append(
                {
                    "pdf_file": pdf.name,
                    "has_description": "yes" if bool(course_description.strip()) else "no",
                    "course_description": course_description.strip(),
                    "extraction_note": note,
                }
            )
            if not assignment_sections and not note:
                assignment_rows.append(
                    {
                        "pdf_file": pdf.name,
                        "has_assignments": "no",
                        "section_heading": "",
                        "assignment_count": "0",
                        "assignments": "",
                        "extraction_note": "no assignments section found",
                    }
                )
            elif not assignment_sections and note:
                assignment_rows.append(
                    {
                        "pdf_file": pdf.name,
                        "has_assignments": "no",
                        "section_heading": "",
                        "assignment_count": "0",
                        "assignments": "",
                        "extraction_note": note,
                    }
                )
            else:
                for section in assignment_sections:
                    assignment_rows.append(
                        {
                            "pdf_file": pdf.name,
                            "has_assignments": "yes",
                            "section_heading": section.heading,
                            "assignment_count": str(len(section.outcomes)),
                            "assignments": "\n".join(section.outcomes),
                            "extraction_note": note,
                        }
                    )
        except Exception as e:
            sections = []
            note = f"error: {type(e).__name__}: {e}"
            description_rows.append(
                {
                    "pdf_file": pdf.name,
                    "has_description": "no",
                    "course_description": "",
                    "extraction_note": note,
                }
            )
            assignment_rows.append(
                {
                    "pdf_file": pdf.name,
                    "has_assignments": "no",
                    "section_heading": "",
                    "assignment_count": "0",
                    "assignments": "",
                    "extraction_note": note,
                }
            )

        if not sections and not note:
            rows.append(
                {
                    "pdf_file": pdf.name,
                    "has_outcomes": "no",
                    "section_heading": "",
                    "outcome_count": "0",
                    "outcomes": "",
                    "extraction_note": "no outcomes section found",
                }
            )
            continue

        if not sections and note:
            rows.append(
                {
                    "pdf_file": pdf.name,
                    "has_outcomes": "no",
                    "section_heading": "",
                    "outcome_count": "0",
                    "outcomes": "",
                    "extraction_note": note,
                }
            )
            continue

        for section in sections:
            rows.append(
                {
                    "pdf_file": pdf.name,
                    "has_outcomes": "yes",
                    "section_heading": section.heading,
                    "outcome_count": str(len(section.outcomes)),
                    "outcomes": "\n".join(section.outcomes),
                    "extraction_note": note,
                }
            )

    write_description_csv(folder, description_rows)
    write_assignment_csv(folder, assignment_rows)
    return write_folder_csv(folder, rows)


@dataclass(frozen=True)
class OutcomeRow:
    pdf_file: str
    section_heading: str
    outcome: str


@dataclass(frozen=True)
class AssignmentRow:
    pdf_file: str
    section_heading: str
    assignment: str


def _split_outcome_into_sentences(text: str) -> list[str]:
    text = " ".join(text.split()).strip()
    if not text:
        return []
    if len(text) <= 240:
        return [text]
    parts = re.split(r"(?<=[.!?;:])\s+(?=[A-Z])", text)
    out = [p.strip() for p in parts if p and p.strip()]
    if len(out) <= 1:
        out = [p.strip() for p in re.split(r"\s+(?=By the end of)", text) if p and p.strip()]
    return out or [text]


def read_outcome_rows(csv_path: Path) -> list[OutcomeRow]:
    rows: list[OutcomeRow] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pdf_file = (row.get("pdf_file") or "").strip()
            section_heading = (row.get("section_heading") or "").strip()
            outcomes_text = row.get("outcomes") or ""
            for raw in outcomes_text.splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                raw = raw.strip(" \t-•●*")
                for sentence in _split_outcome_into_sentences(raw):
                    cleaned = sentence.strip(" \t-•●*")
                    cleaned = cleaned.strip()
                    cleaned = re.sub(r"[\"'“”‘’]+\s*$", "", cleaned)
                    cleaned = cleaned.strip().strip("\"'“”‘’").rstrip("\"'“”‘’")
                    if not cleaned:
                        continue
                    if GENERIC_PREFACE_RE.match(cleaned):
                        continue
                    lowered = cleaned.lower()
                    if lowered.endswith("outcomes: students should be able to"):
                        continue
                    if INCOMPLETE_TRAILING_RE.search(cleaned):
                        continue
                    if len(cleaned) < 12:
                        continue
                    if cleaned:
                        rows.append(
                            OutcomeRow(
                                pdf_file=pdf_file,
                                section_heading=section_heading,
                                outcome=cleaned,
                            )
                        )
    deduped: list[OutcomeRow] = []
    seen: set[tuple[str, str]] = set()
    for r in rows:
        key = (r.pdf_file, re.sub(r"\s+", " ", r.outcome).strip().lower())
        if key[1] and key not in seen:
            seen.add(key)
            deduped.append(r)
    return deduped


def read_assignment_rows(csv_path: Path) -> list[AssignmentRow]:
    rows: list[AssignmentRow] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pdf_file = (row.get("pdf_file") or "").strip()
            section_heading = (row.get("section_heading") or "").strip()
            assignments_text = row.get("assignments") or ""
            for raw in assignments_text.splitlines():
                cleaned = raw.strip()
                if not cleaned:
                    continue
                cleaned = cleaned.strip(" \t-•●*")
                cleaned = re.sub(r"[\"'“”‘’]+\s*$", "", cleaned)
                cleaned = cleaned.strip().strip("\"'“”‘’").rstrip("\"'“”‘’")
                if not cleaned:
                    continue
                if len(cleaned) < 8:
                    continue
                rows.append(
                    AssignmentRow(
                        pdf_file=pdf_file,
                        section_heading=section_heading,
                        assignment=cleaned,
                    )
                )
    deduped: list[AssignmentRow] = []
    seen: set[tuple[str, str]] = set()
    for r in rows:
        key = (r.pdf_file, re.sub(r"\s+", " ", r.assignment).strip().lower())
        if key[1] and key not in seen:
            seen.add(key)
            deduped.append(r)
    return deduped


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def write_common_ground_csv(folder: Path, rows: list[dict[str, str]]) -> Path:
    out_path = folder / "common_ground_outcomes.csv"
    fieldnames = [
        "theme_id",
        "representative_outcome",
        "cluster_size",
        "pdf_coverage_count",
        "pdf_files",
        "pdf_missing_count",
        "pdf_missing_files",
        "is_common_across_pdfs",
        "member_outcomes",
    ]
    try:
        f = out_path.open("w", newline="", encoding="utf-8")
    except PermissionError:
        out_path = folder / "common_ground_outcomes_regenerated.csv"
        f = out_path.open("w", newline="", encoding="utf-8")
    with f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out_path


def process_common_ground(folder: Path, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Path:
    csv_path = folder / "syllabus_outcomes.csv"
    if not csv_path.exists():
        return write_common_ground_csv(folder, [])

    outcome_rows = read_outcome_rows(csv_path)
    outcome_rows = [r for r in outcome_rows if r.pdf_file not in COMMON_GROUND_EXCLUDED_PDFS]
    if len(outcome_rows) < 2:
        return write_common_ground_csv(folder, [])

    outcomes = [r.outcome for r in outcome_rows]
    pdf_files = [r.pdf_file for r in outcome_rows]
    all_pdfs = sorted({p for p in pdf_files if p})

    from sentence_transformers import SentenceTransformer

    import numpy as np

    model = SentenceTransformer(model_name)
    embeddings = model.encode(outcomes, normalize_embeddings=True, show_progress_bar=False)
    emb = np.asarray(embeddings, dtype=np.float32)

    sims = emb @ emb.T
    np.fill_diagonal(sims, -1.0)
    top1 = sims.max(axis=1)
    threshold = float(np.clip(np.median(top1) - 0.03, 0.62, 0.80))

    uf = _UnionFind(len(outcomes))
    for i in range(len(outcomes)):
        for j in range(i + 1, len(outcomes)):
            if pdf_files[i] == pdf_files[j]:
                continue
            if float(sims[i, j]) >= threshold:
                uf.union(i, j)

    clusters: dict[int, list[int]] = {}
    for idx in range(len(outcomes)):
        root = uf.find(idx)
        clusters.setdefault(root, []).append(idx)

    cluster_rows: list[dict[str, str]] = []
    theme_id = 1

    for _, members in clusters.items():
        if len(members) == 1:
            continue
        member_pdfs = sorted({pdf_files[i] for i in members if pdf_files[i]})
        pdf_coverage_count = len(member_pdfs)
        missing_pdfs = [p for p in all_pdfs if p not in set(member_pdfs)]
        centroid = emb[members].mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 0:
            centroid = centroid / norm
        rep_scores = emb[members] @ centroid
        rep_local_idx = int(np.argmax(rep_scores))
        rep_idx = members[rep_local_idx]
        rep_outcome = outcomes[rep_idx]

        member_outcomes = [outcomes[i] for i in members]
        member_outcomes_sorted = sorted(member_outcomes, key=lambda s: s.lower())

        cluster_rows.append(
            {
                "theme_id": str(theme_id),
                "representative_outcome": rep_outcome,
                "cluster_size": str(len(members)),
                "pdf_coverage_count": str(pdf_coverage_count),
                "pdf_files": "; ".join(member_pdfs),
                "pdf_missing_count": str(len(missing_pdfs)),
                "pdf_missing_files": "; ".join(missing_pdfs),
                "is_common_across_pdfs": "yes" if pdf_coverage_count >= 2 else "no",
                "member_outcomes": "\n".join(member_outcomes_sorted),
            }
        )
        theme_id += 1

    def sort_key(r: dict[str, str]) -> tuple[int, int, int, str]:
        common = 1 if r["is_common_across_pdfs"] == "yes" else 0
        return (-common, -int(r["pdf_coverage_count"]), -int(r["cluster_size"]), r["representative_outcome"].lower())

    cluster_rows.sort(key=sort_key)
    return write_common_ground_csv(folder, cluster_rows)


def write_common_ground_assignments_csv(folder: Path, rows: list[dict[str, str]]) -> Path:
    out_path = folder / "common_ground_assignments.csv"
    fieldnames = [
        "theme_id",
        "representative_assignment",
        "cluster_size",
        "pdf_coverage_count",
        "pdf_files",
        "pdf_missing_count",
        "pdf_missing_files",
        "is_common_across_pdfs",
        "member_assignments",
    ]
    try:
        f = out_path.open("w", newline="", encoding="utf-8")
    except PermissionError:
        out_path = folder / "common_ground_assignments_regenerated.csv"
        f = out_path.open("w", newline="", encoding="utf-8")
    with f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out_path


def process_common_ground_assignments(
    folder: Path, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
) -> Path:
    csv_path = folder / "syllabus_assignments.csv"
    if not csv_path.exists():
        return write_common_ground_assignments_csv(folder, [])

    assignment_rows = read_assignment_rows(csv_path)
    assignment_rows = [r for r in assignment_rows if r.pdf_file not in COMMON_GROUND_EXCLUDED_PDFS]
    if len(assignment_rows) < 2:
        return write_common_ground_assignments_csv(folder, [])

    assignments = [r.assignment for r in assignment_rows]
    pdf_files = [r.pdf_file for r in assignment_rows]
    all_pdfs = sorted({p for p in pdf_files if p})

    from sentence_transformers import SentenceTransformer

    import numpy as np

    model = SentenceTransformer(model_name)
    embeddings = model.encode(assignments, normalize_embeddings=True, show_progress_bar=False)
    emb = np.asarray(embeddings, dtype=np.float32)

    sims = emb @ emb.T
    np.fill_diagonal(sims, -1.0)
    top1 = sims.max(axis=1)
    threshold = float(np.clip(np.median(top1) - 0.03, 0.60, 0.82))

    uf = _UnionFind(len(assignments))
    for i in range(len(assignments)):
        for j in range(i + 1, len(assignments)):
            if pdf_files[i] == pdf_files[j]:
                continue
            if float(sims[i, j]) >= threshold:
                uf.union(i, j)

    clusters: dict[int, list[int]] = {}
    for idx in range(len(assignments)):
        root = uf.find(idx)
        clusters.setdefault(root, []).append(idx)

    cluster_rows: list[dict[str, str]] = []
    theme_id = 1

    for _, members in clusters.items():
        if len(members) == 1:
            continue
        member_pdfs = sorted({pdf_files[i] for i in members if pdf_files[i]})
        pdf_coverage_count = len(member_pdfs)
        missing_pdfs = [p for p in all_pdfs if p not in set(member_pdfs)]

        centroid = emb[members].mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 0:
            centroid = centroid / norm
        rep_scores = emb[members] @ centroid
        rep_local_idx = int(np.argmax(rep_scores))
        rep_idx = members[rep_local_idx]
        rep_assignment = assignments[rep_idx]

        member_assignments = [assignments[i] for i in members]
        member_assignments_sorted = sorted(member_assignments, key=lambda s: s.lower())

        cluster_rows.append(
            {
                "theme_id": str(theme_id),
                "representative_assignment": rep_assignment,
                "cluster_size": str(len(members)),
                "pdf_coverage_count": str(pdf_coverage_count),
                "pdf_files": "; ".join(member_pdfs),
                "pdf_missing_count": str(len(missing_pdfs)),
                "pdf_missing_files": "; ".join(missing_pdfs),
                "is_common_across_pdfs": "yes" if pdf_coverage_count >= 2 else "no",
                "member_assignments": "\n".join(member_assignments_sorted),
            }
        )
        theme_id += 1

    def sort_key(r: dict[str, str]) -> tuple[int, int, int, str]:
        common = 1 if r["is_common_across_pdfs"] == "yes" else 0
        return (
            -common,
            -int(r["pdf_coverage_count"]),
            -int(r["cluster_size"]),
            r["representative_assignment"].lower(),
        )

    cluster_rows.sort(key=sort_key)
    return write_common_ground_assignments_csv(folder, cluster_rows)


def _l2_normalize(vec):
    import numpy as np

    vec = np.asarray(vec, dtype=np.float32)
    n = float(np.linalg.norm(vec))
    if n <= 0:
        return vec
    return vec / n


def _doc_embedding(emb, idxs: list[int]):
    import numpy as np

    if not idxs:
        return None
    v = np.asarray(emb[idxs], dtype=np.float32).mean(axis=0)
    return _l2_normalize(v)


def _avg_best_match_similarity(emb, src: list[int], dst: list[int]) -> float:
    import numpy as np

    if not src or not dst:
        return float("nan")
    sims = np.asarray(emb[src], dtype=np.float32) @ np.asarray(emb[dst], dtype=np.float32).T
    best = sims.max(axis=1)
    return float(best.mean())


def write_similarity_csv(folder: Path, rows: list[dict[str, str]]) -> Path:
    out_path = folder / "similarity_report.csv"
    fieldnames = [
        "target_pdf",
        "candidate_pdf",
        "doc_cosine",
        "avg_best_match_target_to_candidate",
        "avg_best_match_candidate_to_target",
        "avg_best_match_symmetric",
        "target_outcome_count",
        "candidate_outcome_count",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out_path


def process_similarity_compare(
    folder: Path,
    target_pdf: str,
    candidates: list[str] | None = None,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> tuple[Path, str]:
    process_folder(folder)
    csv_path = folder / "syllabus_outcomes.csv"
    outcome_rows = read_outcome_rows(csv_path)
    if not outcome_rows:
        out_csv = write_similarity_csv(folder, [])
        return out_csv, "no outcomes found"

    outcomes = [r.outcome for r in outcome_rows]
    pdf_files = [r.pdf_file for r in outcome_rows]

    target_pdf = target_pdf.strip()
    target_idxs = [i for i, p in enumerate(pdf_files) if p == target_pdf]
    if not target_idxs:
        out_csv = write_similarity_csv(folder, [])
        return out_csv, f"target pdf not found in extracted outcomes: {target_pdf}"

    unique_pdfs = sorted({p for p in pdf_files if p})
    if candidates is None:
        candidates = [p for p in unique_pdfs if p != target_pdf]
    else:
        candidates = [c.strip() for c in candidates if c.strip() and c.strip() != target_pdf]

    from sentence_transformers import SentenceTransformer

    import numpy as np

    model = SentenceTransformer(model_name)
    embeddings = model.encode(outcomes, normalize_embeddings=True, show_progress_bar=False)
    emb = np.asarray(embeddings, dtype=np.float32)

    target_doc = _doc_embedding(emb, target_idxs)
    if target_doc is None:
        out_csv = write_similarity_csv(folder, [])
        return out_csv, f"no usable outcomes for target: {target_pdf}"

    rows: list[dict[str, str]] = []
    best_candidate = ""
    best_score = -1.0

    for cand in candidates:
        cand_idxs = [i for i, p in enumerate(pdf_files) if p == cand]
        if not cand_idxs:
            continue
        cand_doc = _doc_embedding(emb, cand_idxs)
        if cand_doc is None:
            continue

        doc_cos = float(target_doc @ cand_doc)
        t2c = _avg_best_match_similarity(emb, target_idxs, cand_idxs)
        c2t = _avg_best_match_similarity(emb, cand_idxs, target_idxs)
        sym = float(np.nanmean([t2c, c2t]))

        score = sym if not math.isnan(sym) else doc_cos
        if score > best_score:
            best_score = score
            best_candidate = cand

        rows.append(
            {
                "target_pdf": target_pdf,
                "candidate_pdf": cand,
                "doc_cosine": f"{doc_cos:.4f}",
                "avg_best_match_target_to_candidate": f"{t2c:.4f}" if not math.isnan(t2c) else "",
                "avg_best_match_candidate_to_target": f"{c2t:.4f}" if not math.isnan(c2t) else "",
                "avg_best_match_symmetric": f"{sym:.4f}" if not math.isnan(sym) else "",
                "target_outcome_count": str(len(target_idxs)),
                "candidate_outcome_count": str(len(cand_idxs)),
            }
        )

    rows.sort(key=lambda r: float(r["doc_cosine"]), reverse=True)
    out_csv = write_similarity_csv(folder, rows)

    if best_candidate:
        summary = f"{target_pdf} is closer to {best_candidate} (avg_best_match_symmetric={best_score:.4f})"
    else:
        summary = "no candidates found"
    return out_csv, summary


def main(argv: list[str]) -> int:
    base_dir = Path.cwd()
    if len(argv) >= 2 and argv[1].replace("_", "-").lower() in {"compare", "similarity-compare"}:
        folder_name = argv[2] if len(argv) >= 3 else "Similarity"
        target_pdf = argv[3] if len(argv) >= 4 else "UarkEastArkPrinciplesofAccounting.pdf"
        candidates = argv[4:] if len(argv) >= 5 else None
        folder = (base_dir / folder_name).resolve()
        out_csv, summary = process_similarity_compare(folder, target_pdf=target_pdf, candidates=candidates)
        print(str(out_csv))
        print(summary)
        return 0

    if len(argv) >= 2 and argv[1].replace("_", "-").lower() == "common-ground":
        folders = argv[2:] if len(argv) > 2 else ["Biology", "English", "Math"]
        out_paths: list[Path] = []
        for folder_name in folders:
            folder = (base_dir / folder_name).resolve()
            if not folder.exists() or not folder.is_dir():
                continue
            out_paths.append(process_common_ground(folder))
            out_paths.append(process_common_ground_assignments(folder))
        for p in out_paths:
            print(str(p))
        return 0

    folders = argv[1:] if len(argv) > 1 else ["Biology", "English", "Math"]
    out_paths: list[Path] = []
    for folder_name in folders:
        folder = (base_dir / folder_name).resolve()
        if not folder.exists() or not folder.is_dir():
            continue
        out_paths.append(process_folder(folder))

    for p in out_paths:
        print(str(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
