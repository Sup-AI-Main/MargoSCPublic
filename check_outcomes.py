import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable


import extract_outcomes as eo


@dataclass(frozen=True)
class BaselineSpec:
    name: str
    general_description: str
    outcomes: tuple[str, ...]


_BULLET_STRIP_RE = re.compile(r"^\s*(?:[-*•●·]|[o]|ò|||❑|□)\s*")
_GOAL_HEADING_RE = re.compile(
    r"\b("
    r"course\s+goals?|"
    r"learning\s+goals?|"
    r"goals?"
    r")\b",
    re.IGNORECASE,
)
_MODEL_CACHE: dict[str, object] = {}
_STOPWORDS = {
    "the",
    "and",
    "or",
    "to",
    "of",
    "in",
    "a",
    "an",
    "for",
    "with",
    "on",
    "by",
    "at",
    "from",
    "that",
    "this",
    "these",
    "those",
    "be",
    "is",
    "are",
    "was",
    "were",
    "as",
    "it",
    "their",
    "they",
    "will",
    "students",
    "student",
    "course",
    "courses",
}


def _base_dir() -> Path:
    env = (os.environ.get("SYLLABUS_BASE_DIR") or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parent


def _clean_bullet(line: str) -> str:
    line = (line or "").strip()
    line = _BULLET_STRIP_RE.sub("", line).strip()
    line = re.sub(r"\s+", " ", line).strip()
    return line


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _parse_baseline_md_text(text: str, name: str) -> BaselineSpec:
    raw_text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    raw_text = raw_text.replace("\u00a0", " ")
    raw_text = re.sub(r"\s*(?:•|·|\u2022)\s*", "\n", raw_text)
    raw_text = re.sub(r"(?i)\s*(General Description\s*:)", r"\n\1", raw_text)
    raw_text = re.sub(r"(?i)\s*(Expected Student Learning Outcomes\s*:)", r"\n\1", raw_text)
    raw_text = re.sub(r"(?i)\s+(The student will\b)", r"\n\1", raw_text)
    raw_text = re.sub(r"(?i)\s+(Students will\b)", r"\n\1", raw_text)
    lines = [l.rstrip() for l in raw_text.split("\n")]

    desc_lines: list[str] = []
    outcome_lines: list[str] = []
    in_desc = False
    in_outcomes = False
    saw_outcomes_header = False

    for raw in lines:
        line = raw.strip()
        if not line:
            if in_desc:
                in_desc = False
            continue
        lowered = re.sub(r"\s+", " ", line.lower()).strip()
        if lowered.startswith("general description"):
            in_desc = True
            in_outcomes = False
            if ":" in line:
                tail = line.split(":", 1)[1].strip()
                if tail:
                    desc_lines.append(tail)
            continue
        if lowered.startswith("expected student learning outcomes") or lowered.startswith("student learning outcomes") or lowered.startswith("learning outcomes"):
            in_outcomes = True
            in_desc = False
            saw_outcomes_header = True
            if ":" in line:
                tail = _clean_bullet(line.split(":", 1)[1].strip())
                if tail:
                    outcome_lines.append(tail)
            continue
        if in_desc:
            desc_lines.append(line)
            continue
        if in_outcomes:
            cleaned = _clean_bullet(line)
            if cleaned:
                outcome_lines.append(cleaned)

    desc = " ".join(desc_lines).strip()
    if not outcome_lines and not saw_outcomes_header:
        candidates: list[str] = []
        first_nonempty = True
        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            if first_nonempty:
                first_nonempty = False
                continue
            low = line.lower().strip()
            if low.startswith("general description") or low.startswith("expected student learning outcomes"):
                continue
            cleaned = _clean_bullet(line)
            if cleaned:
                candidates.append(cleaned)
        outcome_lines = candidates
    outcomes: list[str] = []
    seen: set[str] = set()
    for o in outcome_lines:
        o = _clean_bullet(o)
        if not o:
            continue
        low = o.lower().strip()
        if low.endswith(":"):
            continue
        if low in {"the student will", "the student will:"}:
            continue
        if low.startswith("the student will:"):
            continue
        k = low
        if k not in seen:
            seen.add(k)
            outcomes.append(o)
    return BaselineSpec(name=name, general_description=desc, outcomes=tuple(outcomes))


def _parse_baseline_md(path: Path, name: str) -> BaselineSpec:
    return _parse_baseline_md_text(_read_text_file(path), name=name)


def _find_tesseract() -> bool:
    return bool(eo._find_tesseract_exe())


def _smashed_text_score(text: str) -> float:
    sample = (text or "")[:8000]
    words = re.findall(r"[A-Za-z]{2,}", sample)
    if not words:
        return 0.0
    long_words = sum(1 for w in words if len(w) >= 22)
    avg_len = sum(len(w) for w in words) / max(1, len(words))
    return (long_words / max(1, len(words))) + max(0.0, (avg_len - 7.5) / 12.0)


def _extract_text_from_pdf(pdf_path: Path) -> tuple[str, str]:
    note = ""
    text = eo.read_pdf_text(pdf_path)
    if not text.strip() and _find_tesseract():
        try:
            text = eo.ocr_pdf_text(pdf_path, max_pages=14)
            note = "ocr"
        except Exception:
            pass
    if text.strip() and not note and _find_tesseract() and _smashed_text_score(text) >= 0.32:
        try:
            ocr_text = eo.ocr_pdf_text(pdf_path, max_pages=14)
            if _smashed_text_score(ocr_text) < _smashed_text_score(text):
                text = ocr_text
                note = "ocr"
        except Exception:
            pass
    return text, note


def _word_to_pdf(word_path: Path) -> Path | None:
    if word_path.suffix.lower() not in {".docx", ".doc", ".rtf"}:
        return None
    pdf_path = word_path.with_suffix(".pdf")
    if pdf_path.exists():
        return pdf_path
    try:
        import win32com.client
    except Exception:
        return None
    word = None
    try:
        word = win32com.client.Dispatch("Word.Application")
        word.Visible = False
        doc = word.Documents.Open(str(word_path.resolve()))
        doc.SaveAs(str(pdf_path.resolve()), FileFormat=17)
        doc.Close()
        return pdf_path if pdf_path.exists() else None
    except Exception:
        return None
    finally:
        if word:
            word.Quit()


def _extract_text_any(path: Path) -> tuple[str, str]:
    if path.suffix.lower() == ".pdf":
        return _extract_text_from_pdf(path)
    pdf = _word_to_pdf(path)
    if pdf:
        return _extract_text_from_pdf(pdf)
    return "", "unsupported"


def _normalize_sentence(s: str) -> str:
    s = (s or "").strip()
    s = s.strip(" \t-•●*")
    s = re.sub(r"[\"'“”‘’]+\s*$", "", s).strip()
    s = s.strip("\"'“”‘’").rstrip("\"'“”‘’").strip()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _normalize_for_embedding(s: str) -> str:
    s = (s or "").replace("&", " and ")
    s = s.lower()
    s = re.sub(r"\b(?:clo|plo|slo|geo|lo|md|gec)\s*\d{1,3}\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b\d{1,4}\b", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _expand_baseline_outcome(text: str) -> str:
    t = (text or "").strip()
    low = t.lower()
    extras: list[str] = []

    if any(k in low for k in ["rhetorical", "audien", "purpose", "context", "genre", "situation"]):
        extras.append("audience purpose context rhetorical situation genre conventions")
    if any(k in low for k in ["writing and reading", "reading", "inquiry", "learning", "thinking", "communicat"]):
        extras.append("read analyze texts inquiry critical thinking communication")
    if any(k in low for k in ["integrate", "ideas with those of others", "sources", "synthesize"]):
        extras.append("integrate sources synthesize cite citation attribution mla apa")
    if any(k in low for k in ["revis", "edit", "proofread", "draft"]):
        extras.append("invention drafting revision editing proofreading feedback")
    if any(k in low for k in ["collabor", "peer", "group"]):
        extras.append("peer review collaboration workshop group writing process")
    if any(k in low for k in ["structure", "paragraph", "tone", "mechanic", "syntax", "grammar", "documentation"]):
        extras.append("structure paragraphing tone mechanics syntax grammar documentation citation")

    if not extras:
        return t
    return f"{t} {' '.join(extras)}".strip()


def _collapse_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def _find_context(text: str, phrase: str, before: int = 220, after: int = 420) -> str:
    text = text or ""
    phrase = _collapse_ws(phrase)
    if not text.strip() or not phrase:
        return ""

    hay_original = _collapse_ws(text)
    hay = hay_original.lower()
    needle = phrase.lower()
    idx = hay.find(needle)
    if idx == -1:
        anchor = " ".join(needle.split()[:7]).strip()
        if anchor and len(anchor) >= 18:
            idx = hay.find(anchor)
    if idx == -1:
        return ""

    start = max(0, idx - before)
    end = min(len(hay), idx + after)
    snippet = hay_original[start:end]
    return snippet.strip()


def _overlap_words(baseline: str, candidate: str) -> list[str]:
    b = {w for w in re.findall(r"[a-z]{3,}", (baseline or "").lower()) if w not in _STOPWORDS}
    c = {w for w in re.findall(r"[a-z]{3,}", (candidate or "").lower()) if w not in _STOPWORDS}
    overlap = sorted(b & c)
    return overlap[:18]


def _closest_word(baseline: str, candidate: str) -> tuple[str, str, float]:
    b_words = [w for w in re.findall(r"[a-z]{3,}", (baseline or "").lower()) if w not in _STOPWORDS]
    c_words = [w for w in re.findall(r"[a-z]{3,}", (candidate or "").lower()) if w not in _STOPWORDS]
    best_c = ""
    best_b = ""
    best = 0.0
    for bw in b_words:
        for cw in c_words:
            r = SequenceMatcher(None, bw, cw).ratio()
            if r > best:
                best = r
                best_b = bw
                best_c = cw
    return best_c, best_b, float(best)


def _split_to_candidate_sentences(raw: str) -> list[str]:
    raw = _normalize_sentence(raw)
    if not raw:
        return []
    out: list[str] = []
    for sentence in eo._split_outcome_into_sentences(raw):
        cleaned = _normalize_sentence(sentence)
        if cleaned and len(cleaned) >= 8:
            out.append(cleaned)
    return out


def _extract_goal_sections(text: str) -> list[eo.ExtractedSection]:
    lines = eo.to_lines(text)
    sections: list[eo.ExtractedSection] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        heading_line = line
        next_idx = i + 1
        if not _GOAL_HEADING_RE.search(heading_line) and next_idx < len(lines):
            while next_idx < len(lines) and not lines[next_idx]:
                next_idx += 1
            if next_idx < len(lines):
                combined = f"{heading_line} {lines[next_idx]}".strip()
                if _GOAL_HEADING_RE.search(combined) and eo.looks_like_heading(combined):
                    heading_line = combined
                    i = next_idx

        if not (_GOAL_HEADING_RE.search(heading_line) and eo.looks_like_heading(heading_line)):
            i += 1
            continue

        heading = heading_line.rstrip(":").strip()
        block: list[str] = []
        blanks_since_content = 0
        j = i + 1
        while j < len(lines):
            next_line = lines[j]
            if eo.is_stop_heading(next_line) and block:
                break
            if next_line:
                block.append(next_line)
                blanks_since_content = 0
            else:
                if block:
                    blanks_since_content += 1
                if blanks_since_content >= 5:
                    break
            if len(block) >= 80:
                break
            j += 1

        goals = eo.normalize_outcomes(block)
        if goals:
            sections.append(eo.ExtractedSection(heading=heading, outcomes=goals))
        i = max(i + 1, j)

    return sections


def _candidate_description(text: str) -> str:
    desc = eo.extract_course_description(text).strip()
    if desc:
        short = len(desc) < 220 or len(desc.split()) < 22 or desc.rstrip().endswith(("and", "or", "with", "to", "of", "in", "for"))
        if not short:
            return desc

    lines = eo.to_lines(text)
    i = 0
    while i < len(lines):
        line = lines[i]
        lowered = (line or "").lower()
        is_inline = any(k in lowered for k in ["course description:", "catalog description:", "course overview:"])
        if is_inline or eo.is_course_description_heading(line):
            after = ""
            if ":" in line:
                _, after = line.split(":", 1)
                after = after.strip()
            block: list[str] = []
            if after:
                block.append(after)
            blanks_since_content = 0
            j = i + 1
            while j < len(lines):
                next_line = lines[j]
                if (eo.is_stop_heading(next_line) or eo.looks_like_heading(next_line)) and block:
                    break
                if next_line:
                    block.append(next_line)
                    blanks_since_content = 0
                else:
                    if block:
                        blanks_since_content += 1
                    if blanks_since_content >= 4:
                        break
                if len(" ".join(block)) >= 1400:
                    break
                j += 1
            improved = " ".join(block).strip()
            if improved:
                return improved
        i += 1

    lines = eo.to_lines(text)
    chunk: list[str] = []
    for l in lines:
        if not l:
            if chunk:
                break
            continue
        chunk.append(l)
        if len(" ".join(chunk)) >= 700:
            break
    return " ".join(chunk).strip()


def _get_model(model_name: str):
    provider = (os.environ.get("SYLLABUS_EMBEDDING_PROVIDER") or "local").strip().lower()
    cache_key = f"{provider}:{model_name}"
    model = _MODEL_CACHE.get(cache_key)
    if model is not None:
        return model
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    class _OpenRouterEmbedder:
        def __init__(self, name: str) -> None:
            self._name = name
            self._api_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
            if not self._api_key:
                raise RuntimeError(
                    "OPENROUTER_API_KEY is required when "
                    "SYLLABUS_EMBEDDING_PROVIDER=openrouter."
                )
            self._url = (
                os.environ.get("OPENROUTER_EMBEDDINGS_URL")
                or "https://openrouter.ai/api/v1/embeddings"
            ).strip()
            self._timeout = float(os.environ.get("OPENROUTER_TIMEOUT_SECONDS") or 60)
            self._batch_size = max(
                1, int(os.environ.get("OPENROUTER_EMBEDDING_BATCH_SIZE") or 64)
            )
            self.dim = 0

        def _request(self, texts: list[str]) -> list[list[float]]:
            payload = json.dumps({"model": self._name, "input": texts}).encode("utf-8")
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
            app_url = (os.environ.get("OPENROUTER_APP_URL") or "").strip()
            app_name = (os.environ.get("OPENROUTER_APP_NAME") or "Margo Syllabus Checker").strip()
            if app_url:
                headers["HTTP-Referer"] = app_url
            if app_name:
                headers["X-OpenRouter-Title"] = app_name

            last_error: Exception | None = None
            for attempt in range(4):
                req = urllib.request.Request(
                    self._url, data=payload, headers=headers, method="POST"
                )
                try:
                    with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                        result = json.loads(resp.read().decode("utf-8"))
                    items = sorted(result.get("data") or [], key=lambda item: item["index"])
                    vectors = [item["embedding"] for item in items]
                    if len(vectors) != len(texts):
                        raise RuntimeError(
                            f"OpenRouter returned {len(vectors)} embeddings for "
                            f"{len(texts)} inputs."
                        )
                    return vectors
                except urllib.error.HTTPError as exc:
                    body = exc.read().decode("utf-8", errors="replace")[:1000]
                    last_error = RuntimeError(
                        f"OpenRouter embeddings request failed ({exc.code}): {body}"
                    )
                    if exc.code not in {408, 409, 429, 500, 502, 503, 504}:
                        raise last_error from exc
                    retry_after = exc.headers.get("Retry-After")
                    try:
                        delay = min(float(retry_after), 10.0) if retry_after else 2**attempt
                    except ValueError:
                        delay = 2**attempt
                    time.sleep(delay)
                except (urllib.error.URLError, TimeoutError) as exc:
                    last_error = exc
                    time.sleep(2**attempt)
            raise RuntimeError(f"OpenRouter embeddings request failed: {last_error}")

        def encode(
            self,
            texts: list[str],
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,  # noqa: ARG002
        ):
            import numpy as np

            if not texts:
                return np.zeros((0, self.dim), dtype=np.float32)
            vectors: list[list[float]] = []
            for i in range(0, len(texts), self._batch_size):
                vectors.extend(self._request(texts[i : i + self._batch_size]))
            out = np.asarray(vectors, dtype=np.float32)
            if out.ndim != 2:
                raise RuntimeError("OpenRouter returned malformed embedding data.")
            self.dim = int(out.shape[1])
            if normalize_embeddings:
                norms = np.linalg.norm(out, axis=1, keepdims=True)
                out = out / np.maximum(norms, np.finfo(np.float32).eps)
            return out

    class _HFTextEmbedder:
        def __init__(self, name: str) -> None:
            import torch
            from transformers import AutoModel
            from transformers import AutoTokenizer

            self._torch = torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._tokenizer = AutoTokenizer.from_pretrained(name)
            self._model = AutoModel.from_pretrained(name)
            self._model.eval()
            self._model.to(self._device)
            self.dim = int(getattr(self._model.config, "hidden_size", 384) or 384)

        def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False):  # noqa: ARG002
            import numpy as np

            torch = self._torch
            if not texts:
                return np.zeros((0, self.dim), dtype=np.float32)

            batch_size = 32
            all_out: list[np.ndarray] = []
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    batch = texts[i : i + batch_size]
                    enc = self._tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=256,
                        return_tensors="pt",
                    )
                    enc = {k: v.to(self._device) for k, v in enc.items()}
                    out = self._model(**enc)
                    token_emb = out.last_hidden_state
                    mask = enc.get("attention_mask")
                    if mask is None:
                        pooled = token_emb.mean(dim=1)
                    else:
                        mask_f = mask.unsqueeze(-1).type_as(token_emb)
                        summed = (token_emb * mask_f).sum(dim=1)
                        denom = torch.clamp(mask_f.sum(dim=1), min=1e-6)
                        pooled = summed / denom
                    if normalize_embeddings:
                        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                    all_out.append(pooled.detach().cpu().numpy().astype(np.float32, copy=False))
            return np.vstack(all_out)

    if provider == "openrouter":
        embedder = _OpenRouterEmbedder(model_name)
    elif provider == "local":
        embedder = _HFTextEmbedder(model_name)
    else:
        raise ValueError(
            "SYLLABUS_EMBEDDING_PROVIDER must be 'openrouter' or 'local'."
        )
    _MODEL_CACHE[cache_key] = embedder
    return embedder


@dataclass(frozen=True)
class BaselineEmbeddings:
    spec: BaselineSpec
    description_embedding: "object"
    outcomes_embedding: "object"


def _embed_texts(model, texts: list[str]):
    import numpy as np

    if not texts:
        dim = int(getattr(model, "dim", 384) or 384)
        return np.zeros((0, dim), dtype=np.float32)
    norm = [_normalize_for_embedding(t) for t in texts]
    emb = model.encode(norm, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(emb, dtype=np.float32)


def _gather_candidates(text: str) -> tuple[list[str], list[str]]:
    candidates: list[str] = []
    sources: list[str] = []
    seen: set[str] = set()

    def add_sentence(s: str, source: str) -> None:
        k = (s or "").strip().lower()
        if not k or k in seen:
            return
        seen.add(k)
        candidates.append(s)
        sources.append(source)

    def add_split(raw: str, source: str) -> None:
        for s in _split_to_candidate_sentences(raw):
            add_sentence(s, source)

    for sec in eo.extract_outcome_sections(text):
        for item in sec.outcomes:
            add_split(item, "outcomes")

    for sec in _extract_goal_sections(text):
        for item in sec.outcomes:
            add_split(item, "goals")

    for sec in eo.extract_assignment_sections(text):
        for item in sec.outcomes:
            add_split(item, "assignments")

    desc = _candidate_description(text)
    if desc:
        desc_clean = _normalize_sentence(desc)
        if desc_clean:
            add_sentence(desc_clean, "description")
        sents = _split_to_candidate_sentences(desc_clean)
        for s in sents:
            add_sentence(s, "description")
        for win in (2, 3):
            if len(sents) >= win:
                for i in range(0, len(sents) - win + 1):
                    chunk = _normalize_sentence(" ".join(sents[i : i + win]))
                    if chunk and len(chunk) >= 40:
                        add_sentence(chunk, "description")

    for line in eo.to_lines(text)[:2000]:
        if not line:
            continue
        if eo.BULLET_START_RE.match(line) or "❑" in line or "□" in line or "" in line or "" in line:
            cleaned = _clean_bullet(line)
            if cleaned:
                add_split(cleaned, "bullets_anywhere")

    return candidates, sources


def evaluate_file(
    input_path: Path,
    baseline_name: str,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    strong_threshold: float = 0.62,
    similar_threshold: float = 0.55,
    baseline_text: str | None = None,
) -> dict:
    if baseline_text is not None and str(baseline_text).strip():
        baseline_spec = _parse_baseline_md_text(str(baseline_text), name=baseline_name)
    else:
        base_dir = _base_dir()
        baseline_path = base_dir / f"{baseline_name}.md"
        baseline_spec = _parse_baseline_md(baseline_path, name=baseline_name)
    model = _get_model(model_name)
    baseline_desc_emb = _embed_texts(model, [baseline_spec.general_description])
    expanded_outcomes = [_expand_baseline_outcome(o) for o in baseline_spec.outcomes]
    baseline_out_emb = _embed_texts(model, expanded_outcomes)
    baseline = BaselineEmbeddings(
        spec=baseline_spec,
        description_embedding=baseline_desc_emb,
        outcomes_embedding=baseline_out_emb,
    )

    try:
        text, note = _extract_text_any(input_path)
    except Exception as e:
        note = f"error: {type(e).__name__}: {e}"
        text = ""

    rows: list[dict[str, str]] = []
    if not text.strip():
        for b in baseline.spec.outcomes:
            rows.append(
                {
                    "category": "outcome",
                    "baseline": b,
                    "best_match": "",
                    "cosine_similarity": "",
                    "matched": "no",
                    "level": "no",
                }
            )
        return {
            "file": input_path.name,
            "baseline_name": baseline.spec.name,
            "extraction_note": note,
            "strong_threshold": float(strong_threshold),
            "similar_threshold": float(similar_threshold),
            "description_row": {
                "category": "general_description",
                "baseline": baseline.spec.general_description,
                "best_match": "",
                "best_match_text": "",
                "best_match_source": "",
                "best_match_context": "",
                "overlap_words": "",
                "closest_word_in_file": "",
                "closest_word_to_baseline": "",
                "closest_word_ratio": "",
                "cosine_similarity": "",
                "level": "no",
            },
            "outcome_rows": rows,
            "factor_rows": [],
            "strong_count": 0,
            "similar_count": 0,
            "no_count": len(baseline.spec.outcomes),
            "total": len(baseline.spec.outcomes),
            "match": "no",
            "top_yes": [],
        }

    candidates, sources = _gather_candidates(text)
    import numpy as np

    cand_emb = _embed_texts(model, candidates)
    sims_out = np.asarray(baseline.outcomes_embedding, dtype=np.float32) @ cand_emb.T if cand_emb.shape[0] else None

    desc_row: dict[str, str]
    if cand_emb.shape[0] == 0:
        desc_row = {
            "category": "general_description",
            "baseline": baseline.spec.general_description,
            "best_match": "",
            "best_match_text": "",
            "best_match_source": "",
            "best_match_context": "",
            "overlap_words": "",
            "closest_word_in_file": "",
            "closest_word_to_baseline": "",
            "closest_word_ratio": "",
            "cosine_similarity": "",
            "level": "no",
        }
    else:
        sims_desc = np.asarray(baseline.description_embedding, dtype=np.float32) @ cand_emb.T
        j = int(np.argmax(sims_desc[0]))
        score = float(sims_desc[0, j])
        desc_strong = max(0.45, min(0.85, float(strong_threshold) - 0.10))
        desc_similar = max(0.45, min(0.85, float(similar_threshold) - 0.10))
        level = "no"
        if score >= desc_similar:
            level = "similar"
        if score >= desc_strong:
            level = "strong"
        match_text = candidates[j]
        match_source = sources[j]
        ctx = _find_context(text, match_text)
        overlap = _overlap_words(baseline.spec.general_description, match_text)
        cw, bw, wr = _closest_word(baseline.spec.general_description, match_text)
        desc_row = {
            "category": "general_description",
            "baseline": baseline.spec.general_description,
            "best_match": f"[{match_source}] {match_text}",
            "best_match_text": match_text,
            "best_match_source": match_source,
            "best_match_context": ctx,
            "overlap_words": ", ".join(overlap),
            "closest_word_in_file": cw,
            "closest_word_to_baseline": bw,
            "closest_word_ratio": f"{wr:.3f}",
            "cosine_similarity": f"{score:.4f}",
            "level": level,
        }

    for i, base in enumerate(baseline.spec.outcomes):
        if sims_out is None:
            rows.append(
                {
                    "category": "outcome",
                    "baseline": base,
                    "best_match": "",
                    "best_match_text": "",
                    "best_match_source": "",
                    "best_match_context": "",
                    "overlap_words": "",
                    "cosine_similarity": "",
                    "matched": "no",
                    "level": "no",
                }
            )
            continue
        j = int(np.argmax(sims_out[i]))
        score = float(sims_out[i, j])
        level = "no"
        if score >= float(similar_threshold):
            level = "similar"
        if score >= float(strong_threshold):
            level = "strong"
        match_text = candidates[j]
        match_source = sources[j]
        ctx = _find_context(text, match_text)
        overlap = _overlap_words(base, match_text)
        cw, bw, wr = _closest_word(base, match_text)
        rows.append(
            {
                "category": "outcome",
                "baseline": base,
                "best_match": f"[{match_source}] {match_text}",
                "best_match_text": match_text,
                "best_match_source": match_source,
                "best_match_context": ctx,
                "overlap_words": ", ".join(overlap),
                "closest_word_in_file": cw,
                "closest_word_to_baseline": bw,
                "closest_word_ratio": f"{wr:.3f}",
                "cosine_similarity": f"{score:.4f}",
                "matched": "yes" if score >= float(strong_threshold) else "no",
                "level": level,
            }
        )

    strong_count = sum(1 for r in rows if r["level"] == "strong")
    similar_count = sum(1 for r in rows if r["level"] == "similar")
    no_count = sum(1 for r in rows if r["level"] == "no")
    total = len(rows)
    match = "yes" if (strong_count + similar_count) >= 1 else "no"

    factor_rows: list[dict[str, str]] = []
    factor_rows.append(desc_row)
    factor_rows.extend(rows)
    for r in factor_rows:
        if r.get("cosine_similarity"):
            r["cosine"] = r["cosine_similarity"]
        else:
            r["cosine"] = ""

    yes_rows = [r for r in rows if r["level"] in {"strong", "similar"} and r.get("cosine_similarity")]
    yes_rows = sorted(yes_rows, key=lambda r: float(r["cosine_similarity"]), reverse=True)
    top_yes = yes_rows[:5]

    return {
        "file": input_path.name,
        "baseline_name": baseline.spec.name,
        "extraction_note": note,
        "strong_threshold": float(strong_threshold),
        "similar_threshold": float(similar_threshold),
        "description_row": desc_row,
        "outcome_rows": rows,
        "factor_rows": factor_rows,
        "strong_count": strong_count,
        "similar_count": similar_count,
        "no_count": no_count,
        "total": total,
        "match": match,
        "top_yes": top_yes,
    }


def check_file(
    input_path: Path,
    baseline: BaselineEmbeddings,
    model,
    threshold: float,
    out_csv: Path | None,
) -> int:
    try:
        text, note = _extract_text_any(input_path)
    except Exception as e:
        note = f"error: {type(e).__name__}: {e}"
        text = ""

    if not text.strip():
        desc_rows = [
            {
                "file": input_path.name,
                "baseline_name": baseline.spec.name,
                "category": "general_description",
                "baseline": baseline.spec.general_description,
                "best_match": "",
                "cosine_similarity": "",
                "matched": "no",
                "extraction_note": note,
            }
        ]
        out_rows = [
            {
                "file": input_path.name,
                "baseline_name": baseline.spec.name,
                "category": "outcome",
                "baseline": b,
                "best_match": "",
                "cosine_similarity": "",
                "matched": "no",
                "extraction_note": note,
            }
            for b in baseline.spec.outcomes
        ]
        rows = desc_rows + out_rows
        print(
            f"{input_path.name} -> matched 0/{len(baseline.spec.outcomes)} outcomes ({baseline.spec.name}), extraction_note={note}"
        )
        if out_csv:
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            fieldnames = [
                "file",
                "baseline_name",
                "category",
                "baseline",
                "best_match",
                "cosine_similarity",
                "matched",
                "extraction_note",
            ]
            write_header = not out_csv.exists()
            with out_csv.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                if write_header:
                    w.writeheader()
                for r in rows:
                    w.writerow(r)
        return 2

    candidates, sources = _gather_candidates(text)
    if not candidates:
        candidates = []
        sources = []

    import numpy as np

    cand_emb = _embed_texts(model, candidates)
    out_rows: list[dict[str, str]] = []
    if cand_emb.shape[0] == 0:
        out_rows = [
            {"baseline": b, "best_match": "", "cosine_similarity": "", "matched": "no"}
            for b in baseline.spec.outcomes
        ]
        desc_row = {"baseline": baseline.spec.general_description, "best_match": "", "cosine_similarity": "", "matched": "no"}
    else:
        sims_out = np.asarray(baseline.outcomes_embedding, dtype=np.float32) @ cand_emb.T
        sims_desc = np.asarray(baseline.description_embedding, dtype=np.float32) @ cand_emb.T
        desc_j = int(np.argmax(sims_desc[0]))
        desc_score = float(sims_desc[0, desc_j])
        desc_row = {
            "baseline": baseline.spec.general_description,
            "best_match": f"[{sources[desc_j]}] {candidates[desc_j]}",
            "cosine_similarity": f"{desc_score:.4f}",
            "matched": "yes" if desc_score >= max(0.45, min(0.85, threshold - 0.10)) else "no",
        }
        for i, base in enumerate(baseline.spec.outcomes):
            j = int(np.argmax(sims_out[i]))
            score = float(sims_out[i, j])
            out_rows.append(
                {
                    "baseline": base,
                    "best_match": f"[{sources[j]}] {candidates[j]}",
                    "cosine_similarity": f"{score:.4f}",
                    "matched": "yes" if score >= threshold else "no",
                }
            )

    rows: list[dict[str, str]] = []
    rows.append(
        {
            "file": input_path.name,
            "baseline_name": baseline.spec.name,
            "category": "general_description",
            "baseline": desc_row["baseline"],
            "best_match": desc_row["best_match"],
            "cosine_similarity": desc_row["cosine_similarity"],
            "matched": desc_row["matched"],
            "extraction_note": note,
        }
    )
    for r in out_rows:
        rows.append(
            {
                "file": input_path.name,
                "baseline_name": baseline.spec.name,
                "category": "outcome",
                "baseline": r["baseline"],
                "best_match": r["best_match"],
                "cosine_similarity": r["cosine_similarity"],
                "matched": r["matched"],
                "extraction_note": note,
            }
        )

    matched = sum(1 for r in rows if r["matched"] == "yes" and r["category"] == "outcome")
    total = sum(1 for r in rows if r["category"] == "outcome")
    print(
        f"{input_path.name} -> matched {matched}/{total} outcomes ({baseline.spec.name}), extraction_note={note or 'normal'}"
    )

    if out_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "file",
            "baseline_name",
            "category",
            "baseline",
            "best_match",
            "cosine_similarity",
            "matched",
            "extraction_note",
        ]
        write_header = not out_csv.exists()
        with out_csv.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                w.writeheader()
            for r in rows:
                w.writerow(r)
    return 0


def _iter_inputs(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    exts = {".pdf", ".docx", ".doc", ".rtf"}
    return sorted([p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in exts])


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", choices=["CompI", "CompII"], required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-csv", default="")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--threshold", type=float, default=0.62)
    args = parser.parse_args(argv)

    base_dir = _base_dir()
    baseline_path = base_dir / f"{args.baseline}.md"
    baseline_spec = _parse_baseline_md(baseline_path, name=args.baseline)
    model = _get_model(args.model)
    baseline_desc_emb = _embed_texts(model, [baseline_spec.general_description])
    expanded_outcomes = [_expand_baseline_outcome(o) for o in baseline_spec.outcomes]
    baseline_out_emb = _embed_texts(model, expanded_outcomes)
    baseline = BaselineEmbeddings(
        spec=baseline_spec,
        description_embedding=baseline_desc_emb,
        outcomes_embedding=baseline_out_emb,
    )

    input_path = Path(args.input).expanduser().resolve()
    out_csv = Path(args.out_csv).expanduser().resolve() if args.out_csv else None

    files = _iter_inputs(input_path)
    if not files:
        print(f"no supported files found under: {input_path}")
        return 2

    exit_code = 0
    for f in files:
        rc = check_file(
            f,
            baseline=baseline,
            model=model,
            threshold=float(args.threshold),
            out_csv=out_csv,
        )
        exit_code = max(exit_code, rc)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
