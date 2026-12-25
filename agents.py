"""Multi-agent AI research pipeline: WebSearchAgent -> SummarizerAgent -> ReportGeneratorAgent."""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Iterator, Optional
from urllib.parse import urlparse

from llm_client import LLMClient
from search_tools import (
    SearchResult,
    deduplicate_results,
    fetch_page_excerpt,
    generate_search_queries,
    polite_delay,
    search_web,
)

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "at", "by", "for",
    "with", "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "once", "here", "there", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own",
    "same", "so", "than", "too", "very", "can", "will", "just", "should", "now", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "of",
    "as", "it", "its", "this", "that", "these", "those", "they", "them", "their", "we", "our",
    "you", "your", "he", "him", "his", "she", "her", "which", "who", "whom", "also", "may",
    "might", "must", "would", "could", "using", "used", "use", "based", "including", "new",
    "one", "two", "many", "much", "such", "well", "while", "within", "across", "among",
}


@dataclass
class AgentLogEntry:
    """Timestamped log entry produced by an agent."""

    timestamp: str
    agent: str
    status: str
    message: str


@dataclass
class SourceSummary:
    """Structured summary of a single source."""

    index: int
    title: str
    url: str
    summary: str
    key_points: list[str] = field(default_factory=list)


@dataclass
class SummaryBundle:
    """Combined output of the Summarizer Agent."""

    overall_synthesis: str
    key_themes: list[str]
    source_summaries: list[SourceSummary]
    mode: str  # "llm" | "extractive"


@dataclass
class ResearchState:
    """Shared state passed across the three agents."""

    topic: str
    max_sources: int = 6
    max_queries: int = 3
    fetch_pages: bool = True
    report_depth: str = "Standard"  # Brief | Standard | Comprehensive
    queries: list[str] = field(default_factory=list)
    search_results: list[SearchResult] = field(default_factory=list)
    summaries: Optional[SummaryBundle] = None
    report_markdown: str = ""
    logs: list[AgentLogEntry] = field(default_factory=list)
    llm_label: str = "Offline (Extractive Synthesis)"
    error: Optional[str] = None

    def add_log(self, agent: str, status: str, message: str) -> None:
        self.logs.append(
            AgentLogEntry(
                timestamp=datetime.now().strftime("%H:%M:%S"),
                agent=agent,
                status=status,
                message=message,
            )
        )


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [p.strip() for p in parts if len(p.strip()) >= 25]


def _extract_top_keywords(texts: list[str], top_n: int = 8) -> list[str]:
    counts: Counter[str] = Counter()
    for text in texts:
        words = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", text.lower())
        for w in words:
            if w not in STOPWORDS and not w.isdigit():
                counts[w] += 1
    return [word for word, _ in counts.most_common(top_n)]


def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc.replace("www.", "") or url
    except Exception:
        return url


class WebSearchAgent:
    """Agent 1: Plans search queries, searches the web, and optionally fetches page excerpts."""

    name = "Web Search Agent"

    def __init__(
        self,
        llm: Optional[LLMClient] = None,
        search_fn: Callable[[str, int], list[dict[str, str]]] = search_web,
        fetch_fn: Callable[[str], str] = fetch_page_excerpt,
    ) -> None:
        self.llm = llm
        self.search_fn = search_fn
        self.fetch_fn = fetch_fn

    def _plan_queries(self, topic: str, max_queries: int) -> list[str]:
        if self.llm and self.llm.is_llm_active:
            try:
                system_prompt = (
                    "You are a research query planner. Return concise, high-signal web search "
                    "queries, one per line, with no numbering, bullets, or commentary."
                )
                user_prompt = (
                    f"Research topic: {topic}\n"
                    f"Generate {max_queries} diverse search queries covering overview, "
                    "key evidence/trends, and challenges or trade-offs."
                )
                raw = self.llm.generate(system_prompt, user_prompt)
                lines = [
                    re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip().strip('"')
                    for line in raw.splitlines()
                ]
                queries = [q for q in lines if q][:max_queries]
                if queries:
                    return queries
            except Exception:
                pass
        return generate_search_queries(topic, max_queries=max_queries)

    def run(self, state: ResearchState) -> ResearchState:
        state.add_log(self.name, "running", f"Planning search queries for: {state.topic}")
        state.queries = self._plan_queries(state.topic, state.max_queries)
        state.add_log(
            self.name,
            "info",
            "Queries: " + " | ".join(f'"{q}"' for q in state.queries),
        )

        raw_hits: list[dict[str, str]] = []
        per_query = max(3, state.max_sources)
        for i, query in enumerate(state.queries):
            hits = self.search_fn(query, per_query)
            state.add_log(self.name, "info", f'Query "{query}" returned {len(hits)} result(s).')
            raw_hits.extend(hits)
            if i < len(state.queries) - 1:
                polite_delay(0.2)

        results = deduplicate_results(raw_hits, limit=state.max_sources)

        if state.fetch_pages and results:
            fetched_count = 0
            for res in results:
                excerpt = self.fetch_fn(res.url)
                if excerpt:
                    res.content = excerpt
                    fetched_count += 1
            state.add_log(
                self.name,
                "info",
                f"Extracted full page excerpts from {fetched_count}/{len(results)} source(s).",
            )

        state.search_results = results
        if results:
            state.add_log(
                self.name,
                "done",
                f"Collected {len(results)} unique source(s) ready for summarization.",
            )
        else:
            state.add_log(
                self.name,
                "warning",
                "No web sources could be retrieved. Check network connectivity or broaden the query.",
            )
        return state


class SummarizerAgent:
    """Agent 2: Distills search results into themes, key findings, and per-source summaries."""

    name = "Summarizer Agent"

    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm

    def _format_sources_for_prompt(self, results: list[SearchResult]) -> str:
        blocks: list[str] = []
        for r in results:
            body = (r.content or r.snippet or "").strip()
            if len(body) > 1500:
                body = body[:1500] + "..."
            blocks.append(f"[{r.index}] {r.title}\nURL: {r.url}\nContent: {body}")
        return "\n\n".join(blocks)

    def _extractive_summarize(self, topic: str, results: list[SearchResult]) -> SummaryBundle:
        source_summaries: list[SourceSummary] = []
        all_texts: list[str] = []

        for r in results:
            text = (r.content or r.snippet or "").strip()
            all_texts.append(f"{r.title} {text}")
            sentences = _split_sentences(text)
            if sentences:
                summary_text = " ".join(sentences[:2])
                key_points = sentences[:3]
            elif text:
                summary_text = text[:320] + ("..." if len(text) > 320 else "")
                key_points = [summary_text]
            else:
                summary_text = f"Source references {r.title} ({_domain(r.url)}), but no snippet text was returned."
                key_points = [summary_text]

            source_summaries.append(
                SourceSummary(
                    index=r.index,
                    title=r.title,
                    url=r.url,
                    summary=summary_text,
                    key_points=key_points,
                )
            )

        keywords = _extract_top_keywords([topic] + all_texts, top_n=8)
        topic_words = set(re.findall(r"[a-z]+", topic.lower()))
        themes = [kw.title() for kw in keywords if kw not in topic_words][:6]
        if not themes:
            themes = [kw.title() for kw in keywords[:6]]

        if source_summaries:
            lead = (
                f"Across {len(source_summaries)} unique source(s), research on **{topic}** "
                f"highlights recurring concepts including {', '.join(themes[:4]) or 'core domain fundamentals'}."
            )
            highlights = [
                f"- **[{s.index}] {s.title}**: {s.summary}"
                for s in source_summaries[:4]
            ]
            overall = lead + "\n\n" + "\n".join(highlights)
        else:
            overall = (
                f"No external sources were retrieved for **{topic}**. "
                "Add an LLM API key or ensure internet access is available to gather live evidence."
            )

        return SummaryBundle(
            overall_synthesis=overall,
            key_themes=themes,
            source_summaries=source_summaries,
            mode="extractive",
        )

    def run(self, state: ResearchState) -> ResearchState:
        state.add_log(
            self.name,
            "running",
            f"Summarizing {len(state.search_results)} source(s)...",
        )
        if not state.search_results:
            state.summaries = self._extractive_summarize(state.topic, [])
            state.add_log(self.name, "warning", "No sources to summarize; produced empty summary bundle.")
            return state

        if self.llm and self.llm.is_llm_active:
            try:
                system_prompt = (
                    "You are a rigorous research analyst and summarizer. Synthesize findings strictly "
                    "from the provided sources. Cite sources inline as [1], [2], etc. Never fabricate URLs "
                    "or statistics."
                )
                user_prompt = (
                    f"Research Topic: {state.topic}\n\n"
                    f"Sources:\n{self._format_sources_for_prompt(state.search_results)}\n\n"
                    "Produce a concise Markdown synthesis with:\n"
                    "1. Overall Cross-Source Synthesis (1-2 paragraphs)\n"
                    "2. Key Findings & Evidence (bulleted, citing [n])\n"
                    "3. Source-by-Source Summaries (one short bullet per source [1]..[N])\n"
                    "4. Open Questions & Discrepancies"
                )
                synthesis_md = self.llm.generate(system_prompt, user_prompt)
                fallback = self._extractive_summarize(state.topic, state.search_results)
                state.summaries = SummaryBundle(
                    overall_synthesis=synthesis_md,
                    key_themes=fallback.key_themes,
                    source_summaries=fallback.source_summaries,
                    mode="llm",
                )
                state.add_log(
                    self.name,
                    "done",
                    f"Synthesized {len(state.search_results)} source(s) using {self.llm.label}.",
                )
                return state
            except Exception as exc:
                state.add_log(
                    self.name,
                    "warning",
                    f"LLM summarization failed ({exc}). Falling back to extractive summarization.",
                )

        state.summaries = self._extractive_summarize(state.topic, state.search_results)
        state.add_log(
            self.name,
            "done",
            f"Completed extractive summary across {len(state.search_results)} source(s) "
            f"with {len(state.summaries.key_themes)} detected theme(s).",
        )
        return state


class ReportGeneratorAgent:
    """Agent 3: Transforms summarized findings into a polished, structured Markdown research report."""

    name = "Report Generator Agent"

    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm

    def _build_references_md(self, results: list[SearchResult]) -> str:
        if not results:
            return "_No external web references were collected during this run._"
        lines = []
        for r in results:
            lines.append(f"{r.index}. [{r.title}]({r.url}) — `{_domain(r.url)}` *(via {r.source})*")
        return "\n".join(lines)

    def _extractive_report(self, state: ResearchState) -> str:
        date_str = datetime.now().strftime("%B %d, %Y")
        summaries = state.summaries or SummaryBundle(
            overall_synthesis="No synthesis available.",
            key_themes=[],
            source_summaries=[],
            mode="extractive",
        )
        themes = summaries.key_themes or ["Core Concepts", "Current Landscape", "Implications"]
        refs_md = self._build_references_md(state.search_results)

        findings_lines: list[str] = []
        for s in summaries.source_summaries:
            findings_lines.append(f"- **[{s.index}] {s.title}:** {s.summary} [[{s.index}]]({s.url})")
        if not findings_lines:
            findings_lines.append("- No external findings were retrieved from the web.")

        detail_sections: list[str] = []
        limit = {"Brief": 2, "Standard": 4, "Comprehensive": len(summaries.source_summaries)}.get(
            state.report_depth, 4
        )
        for s in summaries.source_summaries[: max(limit, 1)]:
            bullets = "\n".join(f"  - {pt}" for pt in s.key_points[:3])
            detail_sections.append(
                f"### {s.index}. {s.title}\n"
                f"**Source:** [{_domain(s.url)}]({s.url})\n\n"
                f"{bullets}\n"
            )
        if not detail_sections:
            detail_sections.append(
                "No detailed source sections could be generated because no web results were returned."
            )

        theme_badges = ", ".join(f"`{t}`" for t in themes)
        mode_note = (
            "> *Generated in **Offline Extractive Mode** (no LLM API key configured). "
            "Add a Gemini, OpenAI, or Anthropic API key in the settings panel for full AI-authored synthesis.*\n\n"
        )

        return (
            f"# Research Report: {state.topic}\n\n"
            f"**Date:** {date_str} | **Depth:** {state.report_depth} | "
            f"**Sources Analyzed:** {len(state.search_results)} | **Mode:** Extractive Fallback\n\n"
            f"{mode_note}"
            "## 1. Executive Summary\n\n"
            f"This report synthesizes publicly available web information on **{state.topic}**. "
            f"The Web Search Agent executed **{len(state.queries)}** query variant(s) and collected "
            f"**{len(state.search_results)}** unique source(s). Recurring themes identified across the "
            f"corpus include {theme_badges}.\n\n"
            "## 2. Key Findings\n\n"
            + "\n".join(findings_lines)
            + "\n\n## 3. Detailed Source Analysis\n\n"
            + "\n".join(detail_sections)
            + "\n## 4. Key Themes & Synthesis\n\n"
            + "\n".join(f"- **{t}**: Appears repeatedly across the collected sources." for t in themes)
            + "\n\n## 5. Limitations & Next Steps\n\n"
            "- This draft uses extractive summarization directly from retrieved snippets and page excerpts.\n"
            "- Verify critical figures and dates against the primary sources linked in the References section.\n"
            "- Configure an LLM API key (Gemini, OpenAI, or Anthropic) to enable deeper cross-source reasoning, "
            "nuanced comparison, and executive prose polishing.\n\n"
            "## 6. Conclusion\n\n"
            f"The collected evidence provides an initial structured overview of **{state.topic}** across "
            f"{len(state.search_results)} reference(s). Use the source links below to inspect primary materials "
            "or refine the research query for deeper investigation.\n\n"
            "## 7. References\n\n"
            f"{refs_md}\n"
        )

    def run(self, state: ResearchState) -> ResearchState:
        state.add_log(
            self.name,
            "running",
            f"Generating {state.report_depth.lower()} structured research report...",
        )
        summaries = state.summaries
        refs_md = self._build_references_md(state.search_results)

        if self.llm and self.llm.is_llm_active and summaries is not None:
            try:
                depth_guidance = {
                    "Brief": "Keep it concise and executive (~500-700 words).",
                    "Standard": "Aim for thorough, balanced coverage (~900-1300 words).",
                    "Comprehensive": "Produce an in-depth, detailed report (~1400-2000 words) with structured tables or comparisons where helpful.",
                }.get(state.report_depth, "Aim for thorough, balanced coverage.")

                system_prompt = (
                    "You are a senior research editor writing publication-ready Markdown research reports. "
                    "Ground every claim in the provided summaries and sources, preserve inline citations [1], [2], "
                    "and never invent URLs or facts."
                )
                user_prompt = (
                    f"Topic: {state.topic}\n"
                    f"Target Length: {depth_guidance}\n"
                    f"Date: {datetime.now().strftime('%B %d, %Y')}\n\n"
                    f"Synthesized Findings from Summarizer Agent:\n{summaries.overall_synthesis}\n\n"
                    f"Verified Reference List:\n{refs_md}\n\n"
                    "Write a polished Markdown report with these exact sections:\n"
                    "# Research Report: <Topic>\n"
                    "## 1. Executive Summary\n"
                    "## 2. Key Findings\n"
                    "## 3. Detailed Analysis & Themes\n"
                    "## 4. Implications, Risks & Limitations\n"
                    "## 5. Conclusion & Recommendations\n"
                    "## 6. References\n\n"
                    "Use the exact verified URLs in section 6."
                )
                report_md = self.llm.generate(system_prompt, user_prompt)
                if "## 6. References" not in report_md and "References" not in report_md:
                    report_md += f"\n\n## 6. References\n\n{refs_md}\n"
                state.report_markdown = report_md
                state.add_log(
                    self.name,
                    "done",
                    f"Report generated successfully using {self.llm.label} ({len(report_md.split())} words).",
                )
                return state
            except Exception as exc:
                state.add_log(
                    self.name,
                    "warning",
                    f"LLM report generation failed ({exc}). Falling back to structured template report.",
                )

        state.report_markdown = self._extractive_report(state)
        state.add_log(
            self.name,
            "done",
            f"Structured report ready ({len(state.report_markdown.split())} words).",
        )
        return state


class ResearchOrchestrator:
    """Coordinates WebSearchAgent -> SummarizerAgent -> ReportGeneratorAgent."""

    def __init__(
        self,
        llm: Optional[LLMClient] = None,
        search_fn: Callable[[str, int], list[dict[str, str]]] = search_web,
        fetch_fn: Callable[[str], str] = fetch_page_excerpt,
    ) -> None:
        self.llm = llm or LLMClient()
        self.search_agent = WebSearchAgent(llm=self.llm, search_fn=search_fn, fetch_fn=fetch_fn)
        self.summarizer_agent = SummarizerAgent(llm=self.llm)
        self.report_agent = ReportGeneratorAgent(llm=self.llm)

    def stream_research(self, state: ResearchState) -> Iterator[tuple[str, ResearchState]]:
        """Yield (stage_label, state) updates as each agent runs."""
        start = time.time()
        state.llm_label = self.llm.label
        state.add_log(
            "Orchestrator",
            "info",
            f"Starting multi-agent workflow for '{state.topic}' using {self.llm.label}.",
        )

        # Stage 1: Web Search Agent
        yield ("Step 1/3: Web Search Agent is searching the web...", state)
        state = self.search_agent.run(state)
        yield ("Step 1/3 complete — handing sources to Summarizer Agent...", state)

        # Stage 2: Summarizer Agent
        yield ("Step 2/3: Summarizer Agent is analyzing and synthesizing sources...", state)
        state = self.summarizer_agent.run(state)
        yield ("Step 2/3 complete — handing synthesis to Report Generator Agent...", state)

        # Stage 3: Report Generator Agent
        yield ("Step 3/3: Report Generator Agent is composing the final report...", state)
        state = self.report_agent.run(state)

        elapsed = time.time() - start
        state.add_log("Orchestrator", "done", f"Pipeline completed in {elapsed:.1f}s.")
        yield (f"Complete in {elapsed:.1f}s — {len(state.search_results)} source(s) analyzed.", state)

    def run(self, state: ResearchState) -> ResearchState:
        """Run the full pipeline synchronously and return the final ResearchState."""
        final_state = state
        for _, updated in self.stream_research(state):
            final_state = updated
        return final_state
