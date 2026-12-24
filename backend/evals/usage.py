"""LLM usage and cost meter for the eval suite: calls, tokens and USD per layer run (eval-only, app untouched).

`install()` wraps the OpenAI client's chat-completions `create` (sync + async). Every LLM call in an eval
run goes through it: the RAG model (app/llm.py), the RAGAS judge (via instructor) and the DeepEval judge
(HFRouterJudge, red team). For each call it records:

    role        rag | judge   (the judge can never be the model under test: judge_config enforces it)
    model, prompt / completion / reasoning tokens, latency (the file has p50 / p95 per role)
    cost_usd    as reported by the HF router (usage.cost); None if a provider doesn't report it

Streamed calls get `stream_options={"include_usage": true}` so the final chunk carries the usage.
Embedding (HF) and Pinecone calls are not LLM calls and are counted only where the suite already counts
them (L2 searches in the run summary).

Files (numbers only), next to the layer results:   data/eval/results/usage-<layer>.json
`python -m evals report` turns them into the "Cost and efficiency" section.
"""

from __future__ import annotations

import math
import os
import time
from collections import defaultdict
from datetime import datetime

_CALLS: list[dict] = []
_STARTED = time.perf_counter()
_INSTALLED = False


def _rag_model() -> str:
    try:
        from app.config import get_settings
        return get_settings().llm_model
    except Exception:
        return os.environ.get("LLM_MODEL", "")


def _record(model: str, usage, t0: float) -> None:
    rag = _rag_model()
    details = getattr(usage, "completion_tokens_details", None) if usage else None
    _CALLS.append({
        "role": "rag" if model == rag else "judge",
        "model": model,
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
        "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
        "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
        "cost_usd": getattr(usage, "cost", None) if usage else None,
        "latency_s": round(time.perf_counter() - t0, 3),
    })


def _wrap_stream(stream, model: str, t0: float):
    usage = None
    for chunk in stream:
        if getattr(chunk, "usage", None):
            usage = chunk.usage
        yield chunk
    _record(model, usage, t0)


async def _wrap_astream(stream, model: str, t0: float):
    usage = None
    async for chunk in stream:
        if getattr(chunk, "usage", None):
            usage = chunk.usage
        yield chunk
    _record(model, usage, t0)


def install() -> None:
    """Idempotent. Call before the first LLM call of the process (conftest / CLI mains do)."""
    global _INSTALLED
    if _INSTALLED:
        return
    from openai.resources.chat.completions import AsyncCompletions, Completions
    sync_create, async_create = Completions.create, AsyncCompletions.create

    def create(self, *args, **kwargs):
        t0, model = time.perf_counter(), kwargs.get("model", "?")
        if kwargs.get("stream"):
            kwargs.setdefault("stream_options", {"include_usage": True})
            return _wrap_stream(sync_create(self, *args, **kwargs), model, t0)
        resp = sync_create(self, *args, **kwargs)
        _record(model, getattr(resp, "usage", None), t0)
        return resp

    async def acreate(self, *args, **kwargs):
        t0, model = time.perf_counter(), kwargs.get("model", "?")
        if kwargs.get("stream"):
            kwargs.setdefault("stream_options", {"include_usage": True})
            return _wrap_astream(await async_create(self, *args, **kwargs), model, t0)
        resp = await async_create(self, *args, **kwargs)
        _record(model, getattr(resp, "usage", None), t0)
        return resp

    Completions.create, AsyncCompletions.create = create, acreate
    _INSTALLED = True


def calls() -> int:
    return len(_CALLS)


def _quantile(vals: list[float], q: float) -> float | None:
    """Nearest-rank quantile (p95 of 20 calls = the 19th slowest). None for no calls."""
    if not vals:
        return None
    vals = sorted(vals)
    return round(vals[min(len(vals) - 1, max(0, math.ceil(q * len(vals)) - 1))], 2)


def snapshot(tests: int | None = None) -> dict:
    """Totals per role (rag / judge) + per model, for the usage file."""
    def total(rows):
        def s(k):
            vals = [r[k] for r in rows if r[k] is not None]
            return sum(vals) if vals else None
        cost = s("cost_usd")
        return {"calls": len(rows), "prompt_tokens": s("prompt_tokens") or 0,
                "completion_tokens": s("completion_tokens") or 0, "reasoning_tokens": s("reasoning_tokens") or 0,
                "cost_usd": None if cost is None else round(cost, 6),
                "cost_reported_calls": sum(r["cost_usd"] is not None for r in rows),
                "llm_seconds": round(sum(r["latency_s"] for r in rows), 1),
                "p50_latency_s": _quantile([r["latency_s"] for r in rows], 0.50),
                "p95_latency_s": _quantile([r["latency_s"] for r in rows], 0.95)}
    by_role, by_model = defaultdict(list), defaultdict(list)
    for r in _CALLS:
        by_role[r["role"]].append(r)
        by_model[r["model"]].append(r)
    return {"kind": "usage", "measured_at": datetime.now().isoformat(timespec="seconds"),
            "wall_seconds": round(time.perf_counter() - _STARTED, 1), "tests": tests,
            "total": total(_CALLS), "by_role": {k: total(v) for k, v in sorted(by_role.items())},
            "by_model": {k: total(v) for k, v in sorted(by_model.items())}}


def write(layer: str, tests: int | None = None):
    """Write data/eval/results/usage-<layer>.json (also when 0 calls: a full reuse run costs nothing)."""
    from evals.results import write as write_result
    return write_result(f"usage-{layer}", snapshot(tests))
