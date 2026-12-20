"""Which LLM judges L4, and how it is called. Everything goes through the HF router (OpenAI-compatible).

Pick a judge with --judge (pytest / python -m evals) or the EVAL_JUDGE env var:
    an alias          qwen72b, llama70b, gpt-oss-120b, qwen3-235b, gemma27b
    any router model  org/model            e.g. meta-llama/Llama-3.3-70B-Instruct
    with a provider   org/model:provider   e.g. openai/gpt-oss-120b:cerebras
                      (or a router policy:  :fastest / :cheapest)

Inference options (flag / env var, default):
    --judge-provider     EVAL_JUDGE_PROVIDER     (router default)  provider or policy, if not in --judge
    --judge-temperature  EVAL_JUDGE_TEMPERATURE  0.0
    --judge-max-tokens   EVAL_JUDGE_MAX_TOKENS   4096    raise it if replies get cut off (IncompleteOutputException)
    --judge-mode         EVAL_JUDGE_MODE         json    how structured output is requested: json | md_json | tools
    --judge-timeout      EVAL_JUDGE_TIMEOUT      180     seconds per judge call
    --judge-concurrency  EVAL_JUDGE_CONCURRENCY  4       judge calls in flight at once

Scores are cached per (answers file, judge config). The default judge (Qwen2.5-72B, default options)
keeps its old cache file name; any other model or option gets its own file, so scores from different
judges are never mixed or silently reused.

`python -m evals judges` lists the aliases and the judge config currently in effect.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass

import instructor

# Short names for judges available on the HF router (checked against GET /v1/models, 2026-12-20).
ALIASES = {
    "qwen72b": "Qwen/Qwen2.5-72B-Instruct",
    "llama70b": "meta-llama/Llama-3.3-70B-Instruct",
    "gpt-oss-120b": "openai/gpt-oss-120b",
    "qwen3-235b": "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "gemma27b": "google/gemma-3-27b-it",
}
DEFAULT_MODEL = ALIASES["qwen72b"]
MODES = {"json": instructor.Mode.JSON, "md_json": instructor.Mode.MD_JSON, "tools": instructor.Mode.TOOLS}
DEFAULTS = {"temperature": 0.0, "max_tokens": 4096, "mode": "json", "timeout_s": 180, "concurrency": 4}


@dataclass(frozen=True)
class JudgeConfig:
    model: str              # org/model on the HF router
    provider: str | None    # router provider (deepinfra, groq, cerebras...) or policy (fastest, cheapest)
    temperature: float
    max_tokens: int
    mode: str               # json | md_json | tools
    timeout_s: int
    concurrency: int

    @property
    def route(self) -> str:
        """Model string sent to the router: 'org/model' or 'org/model:provider'."""
        return f"{self.model}:{self.provider}" if self.provider else self.model

    @property
    def instructor_mode(self):
        return MODES[self.mode]

    def scoring_options(self) -> dict:
        """Options that can change the scores (timeout/concurrency can't, so they're not in the cache key)."""
        return {"model": self.model, "provider": self.provider, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "mode": self.mode}

    def tag(self) -> str:
        """Cache-file tag. The default judge keeps the old name, so existing scores stay reusable."""
        short = self.model.split("/")[-1] + (f"-{self.provider}" if self.provider else "")
        default = JudgeConfig(DEFAULT_MODEL, None, **DEFAULTS).scoring_options()
        if self.scoring_options() == default:
            return short
        digest = hashlib.sha1(json.dumps(self.scoring_options(), sort_keys=True).encode()).hexdigest()[:6]
        return f"{short}_{digest}"

    def describe(self) -> str:
        return (f"{self.route}  temperature={self.temperature} max_tokens={self.max_tokens} mode={self.mode} "
                f"timeout={self.timeout_s}s concurrency={self.concurrency}")

    def as_dict(self) -> dict:
        return dict(asdict(self), route=self.route)


def resolve_model(name: str) -> tuple[str, str | None]:
    """'llama70b' / 'org/model' / 'org/model:provider' -> (model, provider)."""
    model, _, provider = name.strip().partition(":")
    model = ALIASES.get(model.lower(), model)
    if "/" not in model:
        raise ValueError(f"unknown judge {name!r}: use an alias ({', '.join(ALIASES)}) or org/model[:provider]")
    return model, provider or None


def judge_config() -> JudgeConfig:
    """Read the judge config from the environment (pytest flags are copied into it by conftest)."""
    env = os.environ.get
    model, provider = resolve_model(env("EVAL_JUDGE") or env("EVAL_JUDGE_MODEL") or DEFAULT_MODEL)
    provider = env("EVAL_JUDGE_PROVIDER") or provider
    mode = (env("EVAL_JUDGE_MODE") or DEFAULTS["mode"]).lower()
    if mode not in MODES:
        raise ValueError(f"EVAL_JUDGE_MODE={mode!r}: use one of {', '.join(MODES)}")
    return JudgeConfig(
        model=model,
        provider=provider,
        temperature=float(env("EVAL_JUDGE_TEMPERATURE") or DEFAULTS["temperature"]),
        max_tokens=int(env("EVAL_JUDGE_MAX_TOKENS") or DEFAULTS["max_tokens"]),
        mode=mode,
        timeout_s=int(env("EVAL_JUDGE_TIMEOUT") or DEFAULTS["timeout_s"]),
        concurrency=int(env("EVAL_JUDGE_CONCURRENCY") or DEFAULTS["concurrency"]),
    )


def check_not_model_under_test(cfg: JudgeConfig, llm_model: str) -> None:
    """A model judging its own answers tends to rate them higher."""
    if cfg.model.lower() == llm_model.split(":")[0].lower():
        raise ValueError(f"judge {cfg.model} is the model under test (LLM_MODEL); pick a different judge")


# pytest flag -> env var (copied in conftest.pytest_configure, before ragas_judge is imported)
PYTEST_FLAGS = {
    "--judge": "EVAL_JUDGE",
    "--judge-provider": "EVAL_JUDGE_PROVIDER",
    "--judge-temperature": "EVAL_JUDGE_TEMPERATURE",
    "--judge-max-tokens": "EVAL_JUDGE_MAX_TOKENS",
    "--judge-mode": "EVAL_JUDGE_MODE",
    "--judge-timeout": "EVAL_JUDGE_TIMEOUT",
    "--judge-concurrency": "EVAL_JUDGE_CONCURRENCY",
}


def print_judges() -> None:
    cfg = judge_config()
    print("Judge aliases (HF router):")
    for alias, model in ALIASES.items():
        print(f"  {alias:<14} {model}{'   (default)' if model == DEFAULT_MODEL else ''}")
    print("\nAny other router model works too: --judge org/model[:provider]  (provider or :fastest / :cheapest)")
    print(f"\nIn effect now: {cfg.describe()}")
    print(f"Scores cache tag: {cfg.tag()}")
