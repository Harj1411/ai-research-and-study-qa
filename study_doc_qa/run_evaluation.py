"""Run 10 test questions against sample_study_document.pdf and save retrieval & answer logs."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from generate_sample_pdf import build_sample_pdf
from pdf_qa import NOT_FOUND_MESSAGE, StudyDocumentQA

HERE = Path(__file__).resolve().parent
SAMPLE_PDF = HERE / "sample_study_document.pdf"
RESULTS_MD = HERE / "evaluation_results.md"
RESULTS_JSON = HERE / "evaluation_results.json"

TEST_CASES: list[dict[str, object]] = [
    {
        "id": 1,
        "question": "Who introduced the perceptron and in what year?",
        "expected_pages": [1],
        "answerable": True,
    },
    {
        "id": 2,
        "question": "Why is the ReLU activation function widely used in hidden layers?",
        "expected_pages": [2],
        "answerable": True,
    },
    {
        "id": 3,
        "question": "What does the softmax activation function do in multi-class classification?",
        "expected_pages": [2],
        "answerable": True,
    },
    {
        "id": 4,
        "question": "What are the two phases of backpropagation?",
        "expected_pages": [3],
        "answerable": True,
    },
    {
        "id": 5,
        "question": "What is the standard default learning rate for the Adam optimizer?",
        "expected_pages": [4],
        "answerable": True,
    },
    {
        "id": 6,
        "question": "What is the difference between L1 and L2 regularization?",
        "expected_pages": [5],
        "answerable": True,
    },
    {
        "id": 7,
        "question": "How does dropout prevent neurons from co-adapting?",
        "expected_pages": [5],
        "answerable": True,
    },
    {
        "id": 8,
        "question": "What is a common train, validation, and test split ratio for medium-sized datasets?",
        "expected_pages": [6],
        "answerable": True,
    },
    {
        "id": 9,
        "question": "What is the capital city of France?",
        "expected_pages": [],
        "answerable": False,
    },
    {
        "id": 10,
        "question": "How do you configure a Kubernetes Horizontal Pod Autoscaler?",
        "expected_pages": [],
        "answerable": False,
    },
]


def main() -> None:
    if not SAMPLE_PDF.exists():
        build_sample_pdf(SAMPLE_PDF)

    qa = StudyDocumentQA(SAMPLE_PDF)
    print(f"Loaded {SAMPLE_PDF.name}: {len(qa.pages)} pages, {len(qa.passages)} chunks")
    print(f"Engine: {qa.engine_label}\n")

    records: list[dict[str, object]] = []
    md_lines = [
        "# Study Document QA — Evaluation Results (10 Test Questions)",
        "",
        f"**Sample PDF:** `sample_study_document.pdf` ({len(qa.pages)} pages, {len(qa.passages)} chunks)  ",
        f"**Retrieval:** TF-IDF (unigrams + bigrams) cosine similarity + term-overlap gate  ",
        f"**Generation Engine:** `{qa.engine_label}`  ",
        f"**Not-Found Fallback:** `{NOT_FOUND_MESSAGE}`",
        "",
    ]

    passed = 0
    for tc in TEST_CASES:
        qid = tc["id"]
        question = str(tc["question"])
        expected_pages = list(tc["expected_pages"])  # type: ignore[arg-type]
        answerable = bool(tc["answerable"])

        res = qa.answer(question, top_k=3)

        if answerable:
            hit_expected_page = any(p in res.pages for p in expected_pages)
            ok = res.found and hit_expected_page
        else:
            ok = (not res.found) and (res.answer.strip() == NOT_FOUND_MESSAGE)

        if ok:
            passed += 1

        status = "PASS" if ok else "CHECK"
        pages_str = ", ".join(f"Page {p}" for p in res.pages) if res.pages else "None"
        print(f"[Q{qid:02d}] {status} | {question}")
        print(f"      Answer ({res.mode}): {res.answer}")
        print(f"      Source Pages: {pages_str}\n")

        records.append(
            {
                "id": qid,
                "question": question,
                "answerable": answerable,
                "expected_pages": expected_pages,
                "status": status,
                "result": asdict(res),
            }
        )

        md_lines.extend(
            [
                f"## Q{qid}: {question}",
                f"**Expected:** {'Page(s) ' + ', '.join(map(str, expected_pages)) if answerable else 'Unanswerable → `' + NOT_FOUND_MESSAGE + '`'} | **Status:** `{status}`  ",
                f"**Source Page References:** {pages_str} | **Mode:** `{res.mode}`",
                "",
                f"**Answer:**  ",
                f"> {res.answer}",
                "",
                "**Retrieval Results (Top 3 Passages):**",
                "",
            ]
        )
        for rank, p in enumerate(res.retrieved, start=1):
            snippet = p.text[:260] + ("..." if len(p.text) > 260 else "")
            md_lines.append(
                f"{rank}. **Page {p.page}** (Score: `{p.score:.3f}`, Term Overlap: `{p.term_overlap:.2f}`) — \"{snippet}\""
            )
        md_lines.append("")

    md_lines.insert(
        6,
        f"**Summary:** **{passed}/{len(TEST_CASES)}** test questions passed exact expectations.\n",
    )

    RESULTS_MD.write_text("\n".join(md_lines), encoding="utf-8")
    RESULTS_JSON.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Summary: {passed}/{len(TEST_CASES)} passed.")
    print(f"Saved: {RESULTS_MD}")
    print(f"Saved: {RESULTS_JSON}")


if __name__ == "__main__":
    main()
