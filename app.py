"""Gradio web interface for the Multi-Agent AI Research Assistant."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Iterator

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import gradio as gr

from agents import ResearchOrchestrator, ResearchState
from llm_client import LLMClient, LLMConfig


def _format_sources_markdown(state: ResearchState) -> str:
    if not state.search_results:
        return "_No web sources collected yet._"
    lines = [f"### Collected Web Sources ({len(state.search_results)})\n"]
    if state.queries:
        lines.append("**Planned Queries:** " + " · ".join(f"`{q}`" for q in state.queries) + "\n")
    for r in state.search_results:
        excerpt_flag = " *(page excerpt extracted)*" if r.content else " *(snippet only)*"
        lines.append(f"#### [{r.index}] [{r.title}]({r.url})")
        lines.append(f"**Origin:** `{r.source}`{excerpt_flag}")
        if r.snippet:
            lines.append(f"> {r.snippet}")
        if r.content:
            preview = r.content[:420] + ("..." if len(r.content) > 420 else "")
            lines.append(f"\n**Extracted Text Preview:** {preview}")
        lines.append("")
    return "\n".join(lines)


def _format_summaries_markdown(state: ResearchState) -> str:
    bundle = state.summaries
    if bundle is None:
        return "_Summaries will appear here after the Summarizer Agent runs._"
    lines = [
        f"### Synthesis Overview *(mode: `{bundle.mode}`)*\n",
        bundle.overall_synthesis,
        "",
    ]
    if bundle.key_themes:
        lines.append("**Key Themes:** " + " · ".join(f"`{t}`" for t in bundle.key_themes))
        lines.append("")
    if bundle.source_summaries:
        lines.append("### Per-Source Summaries\n")
        for s in bundle.source_summaries:
            lines.append(f"#### [{s.index}] [{s.title}]({s.url})")
            lines.append(s.summary)
            if len(s.key_points) > 1:
                lines.append("")
                for pt in s.key_points:
                    lines.append(f"- {pt}")
            lines.append("")
    return "\n".join(lines)


def _format_logs_markdown(state: ResearchState) -> str:
    if not state.logs:
        return "_Agent activity log will stream here during execution._"
    badge = {
        "running": "⏳",
        "info": "ℹ️",
        "done": "✅",
        "warning": "⚠️",
        "error": "❌",
    }
    lines = ["| Time | Agent | Status | Message |", "| :--- | :--- | :--- | :--- |"]
    for entry in state.logs:
        icon = badge.get(entry.status, "•")
        msg = entry.message.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{entry.timestamp}` | **{entry.agent}** | {icon} {entry.status} | {msg} |")
    return "\n".join(lines)


def _save_report_file(topic: str, report_md: str) -> str | None:
    if not report_md.strip():
        return None
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", topic.strip().lower()).strip("_")[:50] or "research_report"
    out_dir = Path(tempfile.gettempdir()) / "ai_research_assistant"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{slug}.md"
    out_path.write_text(report_md, encoding="utf-8")
    return str(out_path)


def run_research_pipeline(
    topic: str,
    max_sources: int,
    max_queries: int,
    fetch_pages: bool,
    report_depth: str,
    provider: str,
    model_name: str,
    api_key: str,
    base_url: str,
) -> Iterator[tuple[str, str, str, str, str, str | None]]:
    """Generator connected to Gradio for live multi-agent status updates."""
    topic = (topic or "").strip()
    if not topic:
        yield (
            "⚠️ Please enter a research topic to begin.",
            "_Enter a topic above and click **Run Research Pipeline**._",
            "_No summaries yet._",
            "_No sources yet._",
            "_Idle._",
            None,
        )
        return

    config = LLMConfig(
        provider=provider.lower(),
        model=(model_name or "").strip(),
        api_key=(api_key or "").strip(),
        base_url=(base_url or "").strip(),
    )
    llm = LLMClient(config)
    orchestrator = ResearchOrchestrator(llm=llm)
    state = ResearchState(
        topic=topic,
        max_sources=int(max_sources),
        max_queries=int(max_queries),
        fetch_pages=bool(fetch_pages),
        report_depth=report_depth,
    )

    final_state = state
    for stage_msg, updated_state in orchestrator.stream_research(state):
        final_state = updated_state
        status_md = f"**Status:** {stage_msg}  \n**Engine:** `{updated_state.llm_label}`"
        report_view = (
            updated_state.report_markdown
            if updated_state.report_markdown
            else "_Waiting for Report Generator Agent..._"
        )
        download_path = (
            _save_report_file(topic, updated_state.report_markdown)
            if updated_state.report_markdown
            else None
        )
        yield (
            status_md,
            report_view,
            _format_summaries_markdown(updated_state),
            _format_sources_markdown(updated_state),
            _format_logs_markdown(updated_state),
            download_path,
        )

    # Ensure final saved artifact is attached.
    if final_state.report_markdown:
        final_path = _save_report_file(topic, final_state.report_markdown)
        status_md = (
            f"**Status:** ✅ Research complete — **{len(final_state.search_results)}** source(s) analyzed.  \n"
            f"**Engine:** `{final_state.llm_label}`"
        )
        yield (
            status_md,
            final_state.report_markdown,
            _format_summaries_markdown(final_state),
            _format_sources_markdown(final_state),
            _format_logs_markdown(final_state),
            final_path,
        )


def build_ui() -> gr.Blocks:
    """Construct and return the Gradio Blocks application."""
    detected_engine = LLMClient().label

    custom_css = """
    .header-box {
        padding: 16px 20px;
        border-radius: 12px;
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #ffffff;
        margin-bottom: 12px;
    }
    .header-box h1 { margin: 0 0 6px 0; color: #ffffff; font-size: 1.65rem; }
    .header-box p { margin: 0; color: #cbd5e1; font-size: 0.96rem; }
    .agent-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        background: rgba(255,255,255,0.16);
        color: #f8fafc;
        font-size: 0.82rem;
        margin-right: 6px;
        margin-top: 8px;
    }
    """

    with gr.Blocks(title="AI Research Assistant — Multi-Agent System") as demo:
        gr.HTML(
            f"""
            <style>{custom_css}</style>
            <div class="header-box">
              <h1>AI Research Assistant</h1>
              <p>A three-agent workflow that searches the web, synthesizes findings, and generates a structured research report.</p>
              <span class="agent-pill">1. Web Search Agent</span>
              <span class="agent-pill">2. Summarizer Agent</span>
              <span class="agent-pill">3. Report Generator Agent</span>
              <span class="agent-pill">Default Engine: {detected_engine}</span>
              <a class="agent-pill" href="https://github.com/Harj1411/ai-research-and-study-qa" target="_blank" rel="noopener noreferrer" style="text-decoration:none;">View on GitHub ↗</a>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=3):
                topic_input = gr.Textbox(
                    label="Research Topic or Question",
                    placeholder="e.g., Impact of solid-state batteries on electric vehicles in 2025",
                    lines=2,
                )
            with gr.Column(scale=1, min_width=180):
                run_btn = gr.Button("Run Research Pipeline", variant="primary", size="lg")
                clear_btn = gr.Button("Clear", variant="secondary")

        gr.Examples(
            examples=[
                ["Solid-state batteries for electric vehicles: breakthroughs and challenges"],
                ["Retrieval-Augmented Generation (RAG) best practices for enterprise AI"],
                ["Quantum error correction progress and near-term applications"],
                ["Small Modular Reactors (SMRs) vs utility-scale solar + storage"],
            ],
            inputs=topic_input,
            label="Quick Example Topics",
        )

        with gr.Accordion("Pipeline & Model Settings (Optional)", open=False):
            with gr.Row():
                max_sources = gr.Slider(
                    minimum=3,
                    maximum=12,
                    value=6,
                    step=1,
                    label="Max Unique Sources",
                )
                max_queries = gr.Slider(
                    minimum=1,
                    maximum=4,
                    value=3,
                    step=1,
                    label="Search Query Variants",
                )
                report_depth = gr.Radio(
                    choices=["Brief", "Standard", "Comprehensive"],
                    value="Standard",
                    label="Report Depth",
                )
                fetch_pages = gr.Checkbox(
                    value=True,
                    label="Extract Full Page Excerpts",
                )
            with gr.Row():
                provider = gr.Dropdown(
                    choices=["Auto", "Gemini", "OpenAI", "Anthropic", "Offline"],
                    value="Auto",
                    label="LLM Provider",
                )
                model_name = gr.Textbox(
                    label="Model Name (optional)",
                    placeholder="e.g., gemini-2.5-flash or gpt-4o-mini",
                )
                api_key = gr.Textbox(
                    label="API Key (optional; falls back to env vars)",
                    type="password",
                    placeholder="Paste key or set GEMINI_API_KEY / OPENAI_API_KEY",
                )
                base_url = gr.Textbox(
                    label="Custom Base URL (OpenAI-compatible, optional)",
                    placeholder="https://api.openai.com/v1",
                )

        status_output = gr.Markdown("**Status:** Ready — enter a topic and click **Run Research Pipeline**.")

        with gr.Tabs():
            with gr.Tab("Final Research Report"):
                report_output = gr.Markdown(
                    value="_Your structured research report will appear here._",
                )
                download_file = gr.File(label="Download Report (.md)", interactive=False)
            with gr.Tab("Summarizer Agent Output"):
                summaries_output = gr.Markdown(
                    value="_Cross-source synthesis and per-source summaries will appear here._"
                )
            with gr.Tab("Web Search Agent Sources"):
                sources_output = gr.Markdown(
                    value="_Retrieved web sources and excerpts will appear here._"
                )
            with gr.Tab("Agent Execution Log"):
                logs_output = gr.Markdown(
                    value="_Step-by-step agent handoff log will appear here._"
                )

        run_btn.click(
            fn=run_research_pipeline,
            inputs=[
                topic_input,
                max_sources,
                max_queries,
                fetch_pages,
                report_depth,
                provider,
                model_name,
                api_key,
                base_url,
            ],
            outputs=[
                status_output,
                report_output,
                summaries_output,
                sources_output,
                logs_output,
                download_file,
            ],
        )

        topic_input.submit(
            fn=run_research_pipeline,
            inputs=[
                topic_input,
                max_sources,
                max_queries,
                fetch_pages,
                report_depth,
                provider,
                model_name,
                api_key,
                base_url,
            ],
            outputs=[
                status_output,
                report_output,
                summaries_output,
                sources_output,
                logs_output,
                download_file,
            ],
        )

        clear_btn.click(
            fn=lambda: (
                "",
                "**Status:** Ready — enter a topic and click **Run Research Pipeline**.",
                "_Your structured research report will appear here._",
                "_Cross-source synthesis and per-source summaries will appear here._",
                "_Retrieved web sources and excerpts will appear here._",
                "_Step-by-step agent handoff log will appear here._",
                None,
            ),
            outputs=[
                topic_input,
                status_output,
                report_output,
                summaries_output,
                sources_output,
                logs_output,
                download_file,
            ],
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    port = int(os.getenv("PORT", "7860"))
    app.launch(server_name="127.0.0.1", server_port=port, share=False)
