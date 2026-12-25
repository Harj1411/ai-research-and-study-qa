# Study Document Question-Answering Tool

A question-answering tool for a single text-based study PDF that retrieves relevant passages, generates grounded answers with **source page numbers**, and returns **`"I could not find this in the document"`** when evidence is insufficient.

## Files
- [generate_sample_pdf.py](generate_sample_pdf.py) — Creates the 6-page sample study guide (`sample_study_document.pdf`) on *Neural Networks & Deep Learning*.
- [pdf_qa.py](pdf_qa.py) — Core PDF loader (`pypdf`), overlapping word-window chunker, TF-IDF retriever (`scikit-learn`), evidence-sufficiency gate, and Gemini/extractive answer generator.
- [app_qa.py](app_qa.py) — Interactive Gradio web UI (upload any text-based PDF or use the included sample PDF).
- [run_evaluation.py](run_evaluation.py) — Runs 10 test questions (8 answerable + 2 unanswerable) and writes full retrieval results and answers with page references to [evaluation_results.md](evaluation_results.md) and [evaluation_results.json](evaluation_results.json).

## Usage

```powershell
# 1. Regenerate sample PDF (optional; already generated)
python generate_sample_pdf.py

# 2. Run the 10 test questions & save retrieval + answer report
python run_evaluation.py

# 3. Launch the interactive Gradio UI
python app_qa.py
```
Open `http://127.0.0.1:7861` in your browser. (Automatically picks up `GEMINI_API_KEY` from `.env` in this folder or the parent `WEEK3` folder.)
