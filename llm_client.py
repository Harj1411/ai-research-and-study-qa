"""Provider-agnostic LLM client with Gemini, OpenAI-compatible, Anthropic, and offline modes."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import requests


@dataclass
class LLMConfig:
    """Configuration for the language model backend."""

    provider: str = "auto"  # auto | gemini | openai | anthropic | offline
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    temperature: float = 0.3
    max_tokens: int = 2048

    def resolve(self) -> tuple[str, str, str]:
        """Resolve (provider, model, api_key) using explicit config and environment vars."""
        provider = (self.provider or "auto").strip().lower()
        key = (self.api_key or "").strip()

        if provider == "auto":
            if key:
                # Default to Gemini if user supplied an unlabeled key starting with AIza, else OpenAI.
                provider = "gemini" if key.startswith("AIza") else "openai"
            elif os.getenv("GEMINI_API_KEY"):
                provider = "gemini"
                key = os.getenv("GEMINI_API_KEY", "").strip()
            elif os.getenv("GOOGLE_API_KEY"):
                provider = "gemini"
                key = os.getenv("GOOGLE_API_KEY", "").strip()
            elif os.getenv("OPENAI_API_KEY"):
                provider = "openai"
                key = os.getenv("OPENAI_API_KEY", "").strip()
            elif os.getenv("ANTHROPIC_API_KEY"):
                provider = "anthropic"
                key = os.getenv("ANTHROPIC_API_KEY", "").strip()
            else:
                provider = "offline"
        elif not key:
            env_map = {
                "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
                "openai": ["OPENAI_API_KEY"],
                "anthropic": ["ANTHROPIC_API_KEY"],
            }
            for env_name in env_map.get(provider, []):
                val = os.getenv(env_name, "").strip()
                if val:
                    key = val
                    break

        default_models = {
            "gemini": "gemini-3.5-flash-lite",
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-5-sonnet-latest",
            "offline": "extractive-fallback",
        }
        model = (self.model or "").strip() or default_models.get(provider, "extractive-fallback")
        if provider != "offline" and not key:
            return "offline", "extractive-fallback", ""
        return provider, model, key


class LLMClient:
    """Thin wrapper over LLM providers with graceful fallback signal."""

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig()
        self.provider, self.model, self.api_key = self.config.resolve()

    @property
    def is_llm_active(self) -> bool:
        return self.provider != "offline" and bool(self.api_key)

    @property
    def label(self) -> str:
        if not self.is_llm_active:
            return "Offline (Extractive Synthesis)"
        return f"{self.provider.title()} / {self.model}"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate text from the configured LLM. Raises RuntimeError on failure."""
        if not self.is_llm_active:
            raise RuntimeError("No LLM API key configured (running in offline mode).")

        if self.provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt)
        if self.provider == "openai":
            return self._call_openai(system_prompt, user_prompt)
        if self.provider == "anthropic":
            return self._call_anthropic(system_prompt, user_prompt)
        raise RuntimeError(f"Unsupported LLM provider: {self.provider}")

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        response = client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_tokens,
            ),
        )
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return text.strip()

    def _call_openai(self, system_prompt: str, user_prompt: str) -> str:
        base_url = (
            self.config.base_url
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("OpenAI-compatible endpoint returned no choices.")
        content = choices[0].get("message", {}).get("content", "")
        if not content:
            raise RuntimeError("OpenAI-compatible endpoint returned empty content.")
        return content.strip()

    def _call_anthropic(self, system_prompt: str, user_prompt: str) -> str:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content") or []
        text_parts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
        text = "\n".join(text_parts).strip()
        if not text:
            raise RuntimeError("Anthropic returned an empty response.")
        return text
