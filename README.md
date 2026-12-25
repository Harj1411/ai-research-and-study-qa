# AI Research Assistant & Study Document Q&A

[![GitHub Repository](https://img.shields.io/badge/GitHub-ai--research--and--study--qa-181717?logo=github)](https://github.com/Harj1411/ai-research-and-study-qa)

Two practical AI applications with interactive **Gradio** interfaces, powered by **Google Gemini (`gemini-3.5-flash-lite`)** with automatic **offline extractive fallback** when no API key is configured.

---

## 1. Multi-Agent AI Research Assistant (`app.py`)

A three-agent research pipeline that turns any topic into a cited, structured Markdown research report with live streaming progress updates.

```text
User Topic (Gradio UI)
   │
   ▼
1. Web Search Agent       → Plans query variants, searches web (DDGS → DDG HTML → Wikipedia)
   │
   ▼
2. Summarizer Agent       → Synthesizes cross-source findings, themes & per-source summaries
   │
   ▼
3. Report Generator Agent → Produces structured Markdown report + clickable references (.md download)
```

### Key Files
- [`app.py`](app.py) — Gradio web interface (`http://127.0.0.1:7860`)
- [`agents.py`](agents.py) — `WebSearchAgent`, `SummarizerAgent`, `ReportGeneratorAgent`, `ResearchOrchestrator`
- [`search_tools.py`](search_tools.py) — Tiered web search, URL deduplication, and page excerpt extraction
- [`llm_client.py`](llm_client.py) — Provider-agnostic adapter (Gemini, OpenAI-compatible, Anthropic, Offline)
- [`tests/test_pipeline.py`](tests/test_pipeline.py) — Unit & orchestrator tests

---

## 2. Study Document Q&A Tool (`study_doc_qa/`)

A single-document RAG question-answering tool for text-based PDFs that retrieves relevant passages, generates strictly grounded answers with **source page numbers**, and returns **`"I could not find this in the document"`** when evidence is insufficient.

### Key Files
- [`study_doc_qa/pdf_qa.py`](study_doc_qa/pdf_qa.py) — Page-aware PDF loader (`pypdf`), overlapping chunker, TF-IDF retriever (`scikit-learn`), sufficiency gate, and grounded generator
- [`study_doc_qa/app_qa.py`](study_doc_qa/app_qa.py) — Gradio Q&A interface (`http://127.0.0.1:7861`)
- [`study_doc_qa/generate_sample_pdf.py`](study_doc_qa/generate_sample_pdf.py) — Generates the 6-page sample study guide
- [`study_doc_qa/sample_study_document.pdf`](study_doc_qa/sample_study_document.pdf) — Sample 6-page study PDF (*Neural Networks & Deep Learning*)
- [`study_doc_qa/run_evaluation.py`](study_doc_qa/run_evaluation.py) — Runs 10 test questions (8 answerable + 2 unanswerable)
- [`study_doc_qa/evaluation_results.md`](study_doc_qa/evaluation_results.md) — **10/10 passed** evaluation report with retrieval scores and cited answers

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Key (Optional)
Copy `.env.example` to `.env` and add your key:
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=... (or OPENAI_API_KEY / ANTHROPIC_API_KEY)
```
> Without an API key, both tools automatically run in **Offline Extractive Mode**.

### 3. Run the Apps
```bash
# Multi-Agent AI Research Assistant (port 7860)
python app.py

# Study Document Q&A Tool (port 7861)
python study_doc_qa/app_qa.py
```

### 4. Run Tests & Evaluation
```bash
python -m unittest discover -s tests -v
python study_doc_qa/run_evaluation.py
```

## Security
- `.env` is excluded via `.gitignore` so API keys are never committed.
- Keep `.env.example` free of real secrets.
