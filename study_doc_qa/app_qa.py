"""Gradio web interface for the single-document Study PDF QA tool."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import gradio as gr

from pdf_qa import NOT_FOUND_MESSAGE, StudyDocumentQA

HERE = Path(__file__).resolve().parent
SAMPLE_PDF = HERE / "sample_study_document.pdf"

_qa_cache: dict[str, StudyDocumentQA] = {}


def _get_engine(pdf_file: Optional[str], api_key: str) -> StudyDocumentQA:
    target = pdf_file if pdf_file else str(SAMPLE_PDF)
    cache_key = f"{target}|{bool(api_key.strip())}"
    if cache_key not in _qa_cache:
        _qa_cache[cache_key] = StudyDocumentQA(
            pdf_path=target,
            api_key=api_key.strip() or None,
        )
    return _qa_cache[cache_key]


def answer_question(
    pdf_file: Optional[str],
    question: str,
    top_k: int,
    api_key: str,
) -> tuple[str, str, str]:
    question = (question or "").strip()
    if not question:
        return "Please enter a question.", "—", "_No passages retrieved yet._"

    try:
        engine = _get_engine(pdf_file, api_key)
    except Exception as exc:
        return f"Error loading PDF: {exc}", "—", "_Could not index PDF._"

    result = engine.answer(question, top_k=int(top_k))
    pages_display = (
        ", ".join(f"Page {p}" for p in result.pages)
        if result.found and result.pages
        else "None (insufficient evidence)"
    )

    if not result.retrieved:
        passages_md = "_No passages retrieved._"
    else:
        blocks = [f"**Document:** `{Path(engine.pdf_path).name}` ({len(engine.pages)} pages, {len(engine.passages)} chunks) | **Mode:** `{result.mode}`\n"]
        for i, p in enumerate(result.retrieved, start=1):
            blocks.append(
                f"#### Passage {i} — Page {p.page} (TF-IDF Score: `{p.score:.3f}`, Term Overlap: `{p.term_overlap:.2f}`)\n"
                f"> {p.text}\n"
            )
        passages_md = "\n".join(blocks)

    answer_md = result.answer
    if result.answer == NOT_FOUND_MESSAGE:
        answer_md = f"**{NOT_FOUND_MESSAGE}**"

    return answer_md, pages_display, passages_md


def build_ui() -> gr.Blocks:
    default_doc_note = (
        f"Loaded default sample: `{SAMPLE_PDF.name}`"
        if SAMPLE_PDF.exists()
        else "Upload a text-based PDF to begin."
    )

    with gr.Blocks(title="Study Document Q&A Tool") as demo:
        gr.Markdown(
            "# Study Document Q&A Tool\n"
            "Upload a **text-based PDF** (or use the included 6-page *Neural Networks & Deep Learning* study guide), "
            "ask a question, and inspect the retrieved passages and exact source page numbers.\n\n"
            f"> {default_doc_note} | If evidence is insufficient, it returns: **`{NOT_FOUND_MESSAGE}`** | [View on GitHub ↗](https://github.com/Harj1411/ai-research-and-study-qa)"
        )

        with gr.Row():
            with gr.Column(scale=1):
                pdf_input = gr.File(
                    label="Upload Study PDF (optional — defaults to sample PDF)",
                    file_types=[".pdf"],
                    type="filepath",
                )
                top_k = gr.Slider(
                    minimum=1,
                    maximum=5,
                    value=3,
                    step=1,
                    label="Top-K Passages to Retrieve",
                )
                api_key_input = gr.Textbox(
                    label="Gemini API Key (optional; auto-reads .env)",
                    type="password",
                    placeholder="Leave blank to use .env or offline extractive mode",
                )
            with gr.Column(scale=2):
                question_input = gr.Textbox(
                    label="Ask a Question About the Document",
                    placeholder="e.g., What is the default learning rate of the Adam optimizer?",
                    lines=2,
                )
                ask_btn = gr.Button("Ask Question", variant="primary")
                answer_output = gr.Markdown(label="Answer")
                pages_output = gr.Textbox(label="Source Page Numbers", interactive=False)

        with gr.Accordion("Retrieved Passages & Relevance Scores", open=True):
            passages_output = gr.Markdown("_Retrieved passages will appear here._")

        gr.Examples(
            examples=[
                ["Who introduced the perceptron and in what year?"],
                ["Why is ReLU widely used in hidden layers?"],
                ["What is the default learning rate for the Adam optimizer?"],
                ["What is the difference between overfitting and underfitting?"],
                ["What is the capital city of Australia?"],
            ],
            inputs=question_input,
            label="Sample Questions",
        )

        ask_btn.click(
            fn=answer_question,
            inputs=[pdf_input, question_input, top_k, api_key_input],
            outputs=[answer_output, pages_output, passages_output],
        )
        question_input.submit(
            fn=answer_question,
            inputs=[pdf_input, question_input, top_k, api_key_input],
            outputs=[answer_output, pages_output, passages_output],
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    port = int(os.getenv("QA_PORT", "7861"))
    app.launch(server_name="127.0.0.1", server_port=port, share=False)
