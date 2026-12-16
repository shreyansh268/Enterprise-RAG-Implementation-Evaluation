"""LLM client: the OpenAI Python SDK pointed at Hugging Face's OpenAI-compatible router.

gpt-oss is a *reasoning* model: it first writes hidden "thinking" (returned in a
separate `reasoning` / `reasoning_content` field), then the final answer in `content`.
We only show `content` to users. `reasoning_effort` (low|medium|high) trades latency for depth.
"""

from __future__ import annotations

from collections.abc import Iterator

from openai import OpenAI

from .config import Settings, get_settings


# gpt-oss was trained to cite with "【n】" brackets. Map them to plain [n], character by character,
# so this works on streamed tokens too.
_BRACKETS = str.maketrans({"【": "[", "】": "]"})


def normalize_text(text: str) -> str:
    return text.translate(_BRACKETS)


class LLM:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self.client = OpenAI(base_url=self.s.llm_base_url, api_key=self.s.hf_token)
        self.model = self.s.llm_model

    def _params(self) -> dict:
        return {
            "model": self.model,
            "temperature": self.s.llm_temperature,
            "max_tokens": self.s.llm_max_tokens,
            "extra_body": {"reasoning_effort": self.s.llm_reasoning_effort},
        }

    def complete(self, messages: list[dict]) -> str:
        resp = self.client.chat.completions.create(messages=messages, **self._params())
        return normalize_text(resp.choices[0].message.content or "").strip()

    def stream(self, messages: list[dict]) -> Iterator[str]:
        """Yield answer tokens as they arrive (reasoning tokens are skipped)."""
        stream = self.client.chat.completions.create(messages=messages, stream=True, **self._params())
        for event in stream:
            if not event.choices:
                continue
            delta = event.choices[0].delta
            if delta and delta.content:
                yield normalize_text(delta.content)
