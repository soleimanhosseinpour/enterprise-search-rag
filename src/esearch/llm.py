"""Thin LLM wrapper. Default provider: Google Gemini (set GEMINI_API_KEY)."""
from __future__ import annotations

import json
import os
import re
import time


class LLM:
    def complete(self, prompt: str, system: str = "", json_mode: bool = False) -> str:
        raise NotImplementedError

    def complete_json(self, prompt: str, system: str = "") -> dict:
        return parse_json(self.complete(prompt, system=system, json_mode=True))


def parse_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(m.group(0) if m else text)


class GeminiLLM(LLM):
    def __init__(self, model: str | None = None, temperature: float = 0.0, max_retries: int = 4):
        from google import genai

        self.client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.temperature = temperature
        self.max_retries = max_retries

    def complete(self, prompt: str, system: str = "", json_mode: bool = False) -> str:
        from google.genai import types

        cfg = types.GenerateContentConfig(
            temperature=self.temperature,
            system_instruction=system or None,
            response_mime_type="application/json" if json_mode else None,
        )
        for attempt in range(self.max_retries):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=prompt, config=cfg)
                return resp.text or ""
            except Exception:  # rate limits / transient errors
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
        return ""


class ScriptedLLM(LLM):
    """Returns queued responses (or the output of a function). Used in tests."""

    def __init__(self, responses=None, fn=None):
        self.responses = list(responses or [])
        self.fn = fn
        self.calls: list[str] = []

    def complete(self, prompt: str, system: str = "", json_mode: bool = False) -> str:
        self.calls.append(prompt)
        if self.fn:
            return self.fn(prompt)
        return self.responses.pop(0)
