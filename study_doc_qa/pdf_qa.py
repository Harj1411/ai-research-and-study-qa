"""Single-document Study PDF Question-Answering engine with page citations."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from dotenv import load_dotenv

    # Load local .env first, then parent workspace .env if present.
    _here = Path(__file__).resolve().parent
    load_dotenv(_here / ".env")
    load_dotenv(_here.parent / ".env")
except ImportError:
    pass

NOT_FOUND_MESSAGE = "I could not find this in the document"

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "is", "are", "was", "were", "be",
    "been", "being", "to", "of", "in", "for", "on", "with", "at", "by", "from", "as", "it",
    "its", "this", "that", "these", "those", "what", "which", "who", "whom", "where", "when",
    "why", "how", "do", "does", "did", "can", "could", "should", "would", "may", "might",
    "will", "about", "into", "over", "under", "between", "after", "before", "many", "much",
    "more", "most", "some", "any", "there", "their", "they", "you", "your", "we", "our",
    "tell", "me", "explain", "describe", "give", "used", "using", "use", "mentioned",
    "document", "pdf", "study", "guide", "page", "say", "says", "according",
}


@dataclass
class Passage:
    """A text chunk extracted from a specific page of a PDF."""

    chunk_id: int
    page: int
    text: str


@dataclass
class RetrievedPassage:
    """A passage ranked for a user query."""

    chunk_id: int
    page: int
    score: float
    term_overlap: float
    text: str


@dataclass
class QAResult:
    """Complete output of a question-answering call."""

    question: str
    answer: str
    pages: list[int] = field(default_factory=list)
    retrieved: list[RetrievedPassage] = field(default_factory=list)
    found: bool = False
    mode: str = "extractive"


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\-]*", (text or "").lower())
    return {w for w in words if len(w) >= 2 and w not in STOPWORDS}


def load_pdf_pages(pdf_path: str | Path) -> list[tuple[int, str]]:
    """Extract text page-by-page from a text-based PDF (1-indexed page numbers)."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = _normalize_whitespace(raw)
        if cleaned:
            pages.append((idx, cleaned))
    if not pages:
        raise ValueError(
            "No extractable text found in PDF. Please provide a text-based PDF (not scanned images)."
        )
    return pages


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = 85,
    overlap: int = 20,
) -> list[Passage]:
    """Split each page's text into overlapping word-window passages preserving page numbers."""
    passages: list[Passage] = []
    chunk_id = 1
    step = max(1, chunk_size - overlap)
    for page_num, text in pages:
        words = text.split()
        if not words:
            continue
        if len(words) <= chunk_size:
            passages.append(Passage(chunk_id=chunk_id, page=page_num, text=text))
            chunk_id += 1
            continue
        for start in range(0, len(words), step):
            window = words[start : start + chunk_size]
            if len(window) < 12 and start > 0:
                break
            passages.append(
                Passage(
                    chunk_id=chunk_id,
                    page=page_num,
                    text=" ".join(window),
                )
            )
            chunk_id += 1
            if start + chunk_size >= len(words):
                break
    return passages


class StudyDocumentQA:
    """Loads one text-based PDF, retrieves relevant passages, and answers with page citations."""

    def __init__(
        self,
        pdf_path: str | Path,
        chunk_size: int = 85,
        overlap: int = 20,
        min_score: float = 0.14,
        min_overlap: float = 0.25,
        api_key: Optional[str] = None,
        model: str = "gemini-3.5-flash-lite",
    ) -> None:
        self.pdf_path = Path(pdf_path)
        self.pages = load_pdf_pages(self.pdf_path)
        self.passages = chunk_pages(self.pages, chunk_size=chunk_size, overlap=overlap)
        self.min_score = min_score
        self.min_overlap = min_overlap
        self.model = model
        self.api_key = (
            api_key
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
            or ""
        ).strip()

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.passage_matrix = self.vectorizer.fit_transform([p.text for p in self.passages])

    @property
    def has_llm(self) -> bool:
        return bool(self.api_key)

    @property
    def engine_label(self) -> str:
        return f"Gemini ({self.model})" if self.has_llm else "Extractive (Offline)"

    def retrieve(self, question: str, top_k: int = 3) -> list[RetrievedPassage]:
        """Retrieve the top-k most relevant passages using TF-IDF cosine similarity."""
        question = _normalize_whitespace(question)
        if not question:
            return []

        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.passage_matrix).flatten()
        q_tokens = _content_tokens(question)

        ranked_indices = scores.argsort()[::-1][:top_k]
        results: list[RetrievedPassage] = []
        for idx in ranked_indices:
            p = self.passages[int(idx)]
            score = float(scores[int(idx)])
            p_tokens = _content_tokens(p.text)
            overlap = (len(q_tokens & p_tokens) / len(q_tokens)) if q_tokens else 0.0
            results.append(
                RetrievedPassage(
                    chunk_id=p.chunk_id,
                    page=p.page,
                    score=round(score, 4),
                    term_overlap=round(overlap, 4),
                    text=p.text,
                )
            )
        return results

    def _has_sufficient_evidence(self, retrieved: list[RetrievedPassage]) -> bool:
        if not retrieved:
            return False
        best = retrieved[0]
        return best.score >= self.min_score and best.term_overlap >= self.min_overlap

    def _generate_with_gemini(
        self,
        question: str,
        relevant_passages: list[RetrievedPassage],
    ) -> str:
        from google import genai
        from google.genai import types

        context_blocks = [
            f"[Passage {i} | Page {p.page} | Score {p.score:.3f}]\n{p.text}"
            for i, p in enumerate(relevant_passages, start=1)
        ]
        context = "\n\n".join(context_blocks)

        system_prompt = (
            "You are a strict study-document question-answering assistant.\n"
            "Answer the user's question using ONLY the provided passages.\n"
            "Rules:\n"
            f'1. If the passages do not contain enough evidence to answer the question, respond with EXACTLY: "{NOT_FOUND_MESSAGE}"\n'
            "2. Do NOT use outside knowledge, guess, or extrapolate.\n"
            "3. Keep the answer concise, accurate, and cite unique page numbers inline: use (p. 2) for a single page or (pp. 2, 3) for multiple distinct pages. Never repeat the same page number."
        )
        user_prompt = (
            f"Passages:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

        client = genai.Client(api_key=self.api_key)
        response = client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
                max_output_tokens=350,
            ),
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return text

    def _generate_extractive(
        self,
        question: str,
        relevant_passages: list[RetrievedPassage],
    ) -> str:
        q_tokens = _content_tokens(question)
        scored_sentences: list[tuple[float, int, str]] = []
        for p in relevant_passages:
            sentences = re.split(r"(?<=[.!?])\s+", p.text)
            for sent in sentences:
                sent = sent.strip()
                if len(sent) < 20:
                    continue
                s_tokens = _content_tokens(sent)
                overlap = len(q_tokens & s_tokens)
                if overlap > 0:
                    scored_sentences.append((overlap + p.score, p.page, sent))
        if not scored_sentences:
            return NOT_FOUND_MESSAGE
        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        parts: list[str] = []
        chosen_texts: list[str] = []
        for _, pg, sent in scored_sentences:
            norm = sent.lower()
            if any(norm in prev or prev in norm for prev in chosen_texts):
                continue
            chosen_texts.append(norm)
            parts.append(f"{sent} (p. {pg})")
            if len(parts) >= 2:
                break
        return " ".join(parts)

    def answer(self, question: str, top_k: int = 3) -> QAResult:
        """Retrieve relevant passages and return a grounded answer with page references."""
        question = _normalize_whitespace(question)
        if not question:
            return QAResult(
                question="",
                answer=NOT_FOUND_MESSAGE,
                found=False,
                mode="validation",
            )

        retrieved = self.retrieve(question, top_k=top_k)
        if not self._has_sufficient_evidence(retrieved):
            return QAResult(
                question=question,
                answer=NOT_FOUND_MESSAGE,
                pages=[],
                retrieved=retrieved,
                found=False,
                mode="retrieval-gate",
            )

        # Keep passages that clear a modest relevance bar for answer generation.
        supporting = [
            p for p in retrieved if p.score >= max(self.min_score * 0.55, 0.08)
        ] or [retrieved[0]]

        mode = "extractive"
        answer_text = ""
        if self.has_llm:
            try:
                answer_text = self._generate_with_gemini(question, supporting)
                mode = f"gemini:{self.model}"
            except Exception:
                answer_text = self._generate_extractive(question, supporting)
                mode = "extractive-fallback"
        else:
            answer_text = self._generate_extractive(question, supporting)

        if NOT_FOUND_MESSAGE.lower() in answer_text.lower():
            return QAResult(
                question=question,
                answer=NOT_FOUND_MESSAGE,
                pages=[],
                retrieved=retrieved,
                found=False,
                mode=mode,
            )

        cited_pages = sorted({p.page for p in supporting})
        return QAResult(
            question=question,
            answer=answer_text,
            pages=cited_pages,
            retrieved=retrieved,
            found=True,
            mode=mode,
        )
