"""Web search and page extraction tools for the AI Research Assistant."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, asdict
from typing import Any
from urllib.parse import quote_plus, unquote, urlparse

import requests
from bs4 import BeautifulSoup

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


@dataclass
class SearchResult:
    """Represents a single web search result."""

    index: int
    title: str
    url: str
    snippet: str
    source: str = "web"
    content: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_text(text: str) -> str:
    """Collapse excessive whitespace and strip control chars."""
    text = re.sub(r"\s+", " ", text or "").strip()
    return text


def _unwrap_ddg_url(url: str) -> str:
    """Extract the real destination URL from a DuckDuckGo redirect link."""
    if not url:
        return ""
    if "duckduckgo.com/l/?" in url and "uddg=" in url:
        match = re.search(r"uddg=([^&]+)", url)
        if match:
            return unquote(match.group(1))
    if url.startswith("//"):
        return "https:" + url
    return url


def _domain_of(url: str) -> str:
    try:
        return urlparse(url).netloc.replace("www.", "")
    except Exception:
        return ""


def _search_via_ddgs(query: str, max_results: int) -> list[dict[str, str]]:
    """Try searching via the `ddgs` or `duckduckgo_search` package if installed."""
    results: list[dict[str, str]] = []
    try:
        try:
            from ddgs import DDGS  # type: ignore
        except ImportError:
            from duckduckgo_search import DDGS  # type: ignore

        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                url = item.get("href") or item.get("url") or ""
                title = _clean_text(item.get("title", ""))
                snippet = _clean_text(item.get("body") or item.get("snippet") or "")
                if url and title:
                    results.append(
                        {
                            "title": title,
                            "url": url,
                            "snippet": snippet,
                            "source": "duckduckgo",
                        }
                    )
    except Exception:
        return []
    return results


def _search_via_ddg_html(query: str, max_results: int, timeout: int = 12) -> list[dict[str, str]]:
    """Fallback HTML scraper for DuckDuckGo lite/html endpoint."""
    results: list[dict[str, str]] = []
    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers=DEFAULT_HEADERS,
            timeout=timeout,
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for node in soup.select(".result"):
            a = node.select_one(".result__a")
            if not a:
                continue
            title = _clean_text(a.get_text(" ", strip=True))
            url = _unwrap_ddg_url(str(a.get("href", "")))
            snip_node = node.select_one(".result__snippet")
            snippet = _clean_text(snip_node.get_text(" ", strip=True)) if snip_node else ""
            if title and url.startswith("http"):
                results.append(
                    {
                        "title": title,
                        "url": url,
                        "snippet": snippet,
                        "source": "duckduckgo-html",
                    }
                )
            if len(results) >= max_results:
                break
    except Exception:
        return []
    return results


def _search_via_wikipedia(query: str, max_results: int, timeout: int = 10) -> list[dict[str, str]]:
    """Fallback search via the public Wikipedia API."""
    results: list[dict[str, str]] = []
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max_results,
                "format": "json",
            },
            headers=DEFAULT_HEADERS,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        for item in data.get("query", {}).get("search", []):
            title = _clean_text(item.get("title", ""))
            raw_snippet = item.get("snippet", "")
            snippet = _clean_text(BeautifulSoup(raw_snippet, "html.parser").get_text(" "))
            if not title:
                continue
            url = f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}"
            results.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "source": "wikipedia",
                }
            )
    except Exception:
        return []
    return results


def search_web(query: str, max_results: int = 6) -> list[dict[str, str]]:
    """Search the web using a tiered strategy: ddgs -> DDG HTML -> Wikipedia."""
    query = _clean_text(query)
    if not query:
        return []

    results = _search_via_ddgs(query, max_results)
    if not results:
        results = _search_via_ddg_html(query, max_results)
    if len(results) < max_results:
        wiki_results = _search_via_wikipedia(query, max_results - len(results))
        existing = {r["url"].rstrip("/").lower() for r in results}
        for item in wiki_results:
            if item["url"].rstrip("/").lower() not in existing:
                results.append(item)
                existing.add(item["url"].rstrip("/").lower())
    return results[:max_results]


def fetch_page_excerpt(url: str, max_chars: int = 2500, timeout: int = 8) -> str:
    """Fetch a webpage and extract clean body text up to `max_chars`."""
    if not url or not url.startswith(("http://", "https://")):
        return ""
    try:
        resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
        resp.raise_for_status()
        ctype = resp.headers.get("Content-Type", "").lower()
        if "text/html" not in ctype and "application/xhtml" not in ctype:
            return ""
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside", "svg"]):
            tag.decompose()
        # Prefer article or main content when available.
        container = soup.find("article") or soup.find("main") or soup.body or soup
        paragraphs = [
            _clean_text(p.get_text(" ", strip=True))
            for p in container.find_all(["p", "li"])
        ]
        paragraphs = [p for p in paragraphs if len(p) >= 40]
        text = " ".join(paragraphs) if paragraphs else _clean_text(container.get_text(" ", strip=True))
        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + "..."
        return text
    except Exception:
        return ""


def generate_search_queries(topic: str, max_queries: int = 3) -> list[str]:
    """Build complementary search queries for broader topic coverage."""
    clean_topic = _clean_text(topic)
    if not clean_topic:
        return []
    candidates = [
        clean_topic,
        f"{clean_topic} key findings trends analysis",
        f"{clean_topic} challenges benefits comparison",
        f"{clean_topic} latest research report",
    ]
    seen: set[str] = set()
    queries: list[str] = []
    for q in candidates:
        key = q.lower()
        if key not in seen:
            seen.add(key)
            queries.append(q)
        if len(queries) >= max_queries:
            break
    return queries


def deduplicate_results(raw_results: list[dict[str, str]], limit: int = 10) -> list[SearchResult]:
    """Deduplicate raw search hits by normalized URL and return numbered SearchResults."""
    seen_urls: set[str] = set()
    items: list[SearchResult] = []
    for raw in raw_results:
        url = (raw.get("url") or "").strip()
        norm = url.rstrip("/").lower()
        if not url or norm in seen_urls:
            continue
        seen_urls.add(norm)
        items.append(
            SearchResult(
                index=len(items) + 1,
                title=raw.get("title") or _domain_of(url) or f"Source {len(items) + 1}",
                url=url,
                snippet=raw.get("snippet") or "",
                source=raw.get("source") or "web",
            )
        )
        if len(items) >= limit:
            break
    return items


def polite_delay(seconds: float = 0.25) -> None:
    """Small pause between search calls to avoid triggering rate limits."""
    time.sleep(seconds)
