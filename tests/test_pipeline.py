"""Unit and pipeline tests for the Multi-Agent AI Research Assistant."""

from __future__ import annotations

import unittest

from agents import (
    ReportGeneratorAgent,
    ResearchOrchestrator,
    ResearchState,
    SummarizerAgent,
    WebSearchAgent,
)
from llm_client import LLMClient, LLMConfig
from search_tools import deduplicate_results, generate_search_queries, _unwrap_ddg_url


def _mock_search(query: str, max_results: int) -> list[dict[str, str]]:
    return [
        {
            "title": "Solid-State Batteries Overview",
            "url": "https://example.org/solid-state-overview",
            "snippet": (
                "Solid-state batteries replace liquid electrolytes with solid materials. "
                "They promise higher energy density and improved thermal safety for electric vehicles."
            ),
            "source": "mock",
        },
        {
            "title": "Manufacturing Challenges in Solid-State Cells",
            "url": "https://example.org/manufacturing-challenges",
            "snippet": (
                "Scaling solid-state battery manufacturing remains costly due to interface resistance. "
                "Leading automakers are targeting pilot production lines before full commercialization."
            ),
            "source": "mock",
        },
        {
            "title": "Solid-State Batteries Overview",
            "url": "https://example.org/solid-state-overview/",  # duplicate with trailing slash
            "snippet": "Duplicate entry should be removed.",
            "source": "mock",
        },
    ][:max_results]


def _mock_fetch(url: str) -> str:
    if "overview" in url:
        return (
            "Solid-state batteries offer energy density exceeding 400 Wh/kg in laboratory prototypes. "
            "Eliminating flammable liquid electrolytes significantly lowers thermal runaway risk. "
            "Commercial adoption depends on cycle life stability and pack-level cost reductions."
        )
    return ""


class TestSearchTools(unittest.TestCase):
    def test_generate_search_queries(self) -> None:
        queries = generate_search_queries("solid-state batteries", max_queries=3)
        self.assertEqual(len(queries), 3)
        self.assertEqual(queries[0], "solid-state batteries")

    def test_unwrap_ddg_url(self) -> None:
        wrapped = "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Farticle"
        self.assertEqual(_unwrap_ddg_url(wrapped), "https://example.com/article")

    def test_deduplicate_results(self) -> None:
        raw = _mock_search("solid-state", 5)
        deduped = deduplicate_results(raw, limit=10)
        self.assertEqual(len(deduped), 2)
        self.assertEqual([r.index for r in deduped], [1, 2])


class TestLLMConfig(unittest.TestCase):
    def test_offline_resolution_when_forced(self) -> None:
        client = LLMClient(LLMConfig(provider="offline"))
        self.assertFalse(client.is_llm_active)
        self.assertEqual(client.provider, "offline")

    def test_explicit_gemini_key(self) -> None:
        client = LLMClient(LLMConfig(provider="auto", api_key="AIzaTestKey123"))
        self.assertTrue(client.is_llm_active)
        self.assertEqual(client.provider, "gemini")


class TestMultiAgentPipeline(unittest.TestCase):
    def test_full_orchestrator_stream(self) -> None:
        llm = LLMClient(LLMConfig(provider="offline"))
        orchestrator = ResearchOrchestrator(
            llm=llm,
            search_fn=_mock_search,
            fetch_fn=_mock_fetch,
        )
        state = ResearchState(
            topic="Solid-state batteries for electric vehicles",
            max_sources=4,
            max_queries=2,
            fetch_pages=True,
            report_depth="Standard",
        )
        stages = list(orchestrator.stream_research(state))
        self.assertGreaterEqual(len(stages), 4)

        final = stages[-1][1]
        self.assertEqual(len(final.search_results), 2)
        self.assertTrue(final.search_results[0].content.startswith("Solid-state batteries"))
        self.assertIsNotNone(final.summaries)
        self.assertEqual(len(final.summaries.source_summaries), 2)
        self.assertIn("# Research Report:", final.report_markdown)
        self.assertIn("## 1. Executive Summary", final.report_markdown)
        self.assertIn("## 7. References", final.report_markdown)
        self.assertIn("https://example.org/solid-state-overview", final.report_markdown)
        self.assertTrue(any(log.agent == WebSearchAgent.name for log in final.logs))
        self.assertTrue(any(log.agent == SummarizerAgent.name for log in final.logs))
        self.assertTrue(any(log.agent == ReportGeneratorAgent.name for log in final.logs))

    def test_empty_search_results_handled_gracefully(self) -> None:
        orchestrator = ResearchOrchestrator(
            llm=LLMClient(LLMConfig(provider="offline")),
            search_fn=lambda q, n: [],
            fetch_fn=lambda u: "",
        )
        state = orchestrator.run(ResearchState(topic="Nonexistent topic xyz"))
        self.assertEqual(len(state.search_results), 0)
        self.assertIn("# Research Report: Nonexistent topic xyz", state.report_markdown)


if __name__ == "__main__":
    unittest.main()
