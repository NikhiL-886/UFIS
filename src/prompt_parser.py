"""Natural-language prompt parsing and Grounding DINO formatting for UFIS."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Iterable


_LEADING_COMMANDS = (
    r"^(?:please|kindly|can you|could you|would you|i want to|help me|try to)\s+",
    r"^(?:segment|track|find|show me|show|highlight|detect|locate|extract|cut\s+out|isolate|mask|identify|select|get)\s+",
)

_LEADING_FILLERS = (
    r"^(?:all\s+of\s+|all\s+|every\s+|each\s+|both\s+)+",
    r"^(?:the|a|an|this|that|these|those|some|any|my|our)\s+",
)

_TRAILING_FILLERS = (
    r"\s+(?:in\s+(?:the|this)\s+(?:video|clip|footage|scene|image|frame))$",
    r"\s+(?:please|thanks|thank you)$",
)

_SPLIT_RE = re.compile(r"\s*(?:,|;|\band\b|\bor\b|&|\+)\s*", flags=re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")

GROUNDING_DINO_MAX_TOKENS = 256


def _strip_clause(clause: str) -> str:
    """Clean one candidate phrase while preserving descriptive adjectives."""
    s = clause.strip().strip(".?!\"'").lower()
    s = _SPACE_RE.sub(" ", s)

    changed = True
    while changed and s:
        changed = False
        for pat in _LEADING_COMMANDS + _LEADING_FILLERS + _TRAILING_FILLERS:
            updated = re.sub(pat, "", s, flags=re.IGNORECASE).strip()
            if updated != s:
                s = updated
                changed = True
    return s.strip(" .?!\"'")


def _estimate_token_count(text: str) -> int:
    """Estimate BERT wordpiece token count offline without requiring network access."""
    # Punctuation + subword split factor gives a conservative upper-bound check offline.
    words = re.findall(r"[A-Za-z0-9]+|[^\w\s]", text)
    return len(words) + 2


def validate_prompt_limits(
    prompt: str,
    phrases: list[str] | None = None,
    max_chars: int = 500,
    max_tokens: int = GROUNDING_DINO_MAX_TOKENS,
) -> None:
    """Validate non-empty prompt, character length, and Grounding DINO 256-token budget."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(
            "Prompt cannot be empty. Enter an object description such as 'red car' or 'person and bicycle'."
        )
    if len(prompt.strip()) > max_chars:
        raise ValueError(
            f"Prompt is too long ({len(prompt.strip())} chars > max {max_chars}). "
            "Use concise noun phrases separated by commas or 'and'."
        )
    check_text = format_for_grounding(phrases) if phrases else prompt.strip().lower()
    est_tokens = _estimate_token_count(check_text)
    if est_tokens > max_tokens:
        raise ValueError(
            f"Prompt exceeds Grounding DINO's {max_tokens}-token limit (estimated {est_tokens} tokens). "
            "Shorten your prompt."
        )


def _parse_with_rules(prompt: str) -> list[str]:
    text = _SPACE_RE.sub(" ", prompt.strip().lower())
    # Strip outer command wrapper once before splitting clauses (e.g. "segment the red car and the person").
    changed = True
    while changed and text:
        changed = False
        for pat in _LEADING_COMMANDS + _TRAILING_FILLERS:
            updated = re.sub(pat, "", text, flags=re.IGNORECASE).strip()
            if updated != text:
                text = updated
                changed = True

    raw_parts = _SPLIT_RE.split(text)
    phrases: list[str] = []
    seen: set[str] = set()
    for part in raw_parts:
        cleaned = _strip_clause(part)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            phrases.append(cleaned)
    return phrases


def _parse_with_llm(prompt: str) -> list[str]:
    """Optional OpenAI-compatible LLM parser configured solely via environment variables."""
    api_key = os.environ.get("UFIS_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "LLM parser requested (--parser llm) but no API key was found in "
            "UFIS_LLM_API_KEY or OPENAI_API_KEY environment variables. "
            "Use the default offline '--parser rules' mode or export an API key."
        )
    base_url = os.environ.get("UFIS_LLM_BASE_URL", "https://api.openai.com/v1/chat/completions")
    model = os.environ.get("UFIS_LLM_MODEL", "gpt-4o-mini")

    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Extract short, lowercase visual object noun phrases (preserving color/size adjectives) "
                    "from the user's video segmentation prompt. Respond strictly as a JSON array of strings."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"].strip()
    parsed = json.loads(content)
    if not isinstance(parsed, list):
        raise ValueError(f"Unexpected LLM parser response: {content}")
    phrases: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        cleaned = _strip_clause(str(item))
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            phrases.append(cleaned)
    return phrases


def parse(
    prompt: str,
    parser: str = "rules",
    max_chars: int = 500,
    max_tokens: int = GROUNDING_DINO_MAX_TOKENS,
) -> list[str]:
    """Parse a natural-language user prompt into clean target object phrases."""
    validate_prompt_limits(prompt, max_chars=max_chars, max_tokens=max_tokens)

    mode = parser.strip().lower()
    if mode == "rules":
        phrases = _parse_with_rules(prompt)
    elif mode == "llm":
        phrases = _parse_with_llm(prompt)
    else:
        raise ValueError(f"Unsupported parser '{parser}'. Choose 'rules' or 'llm'.")

    if not phrases:
        raise ValueError(
            f"Could not extract any target object phrases from '{prompt}'. "
            "Try naming concrete objects such as 'brown dog' or 'red car and person'."
        )
    validate_prompt_limits(prompt, phrases=phrases, max_chars=max_chars, max_tokens=max_tokens)
    return phrases


def format_for_grounding(phrases: Iterable[str]) -> str:
    """Format target phrases for Grounding DINO (lowercase, period-separated)."""
    cleaned = [p.strip().lower().rstrip(".") for p in phrases if p and p.strip()]
    if not cleaned:
        raise ValueError("Cannot format empty phrase list for Grounding DINO.")
    return " ".join(f"{p}." for p in cleaned)
