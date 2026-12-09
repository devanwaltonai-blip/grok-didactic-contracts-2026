"""Configuration loading, environment resolution, and Decisions API codebook validation."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

QUESTION_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
VALID_QUESTION_TYPES = {"noul", "choice", "score"}
VALID_RESOLUTIONS = {"low", "medium", "high", "ultra_high"}


@dataclass(frozen=True)
class AuditPolicy:
    default_confidence_threshold: float = 0.72
    high_entropy_choice_threshold: float = 0.85
    priority_breach_prob_threshold: float = 0.55


@dataclass(frozen=True)
class Codebook:
    name: str
    version: str
    description: str
    model: str
    thread_questions: dict[str, dict[str, Any]]
    turn_questions: dict[str, dict[str, Any]]
    audit_policy: AuditPolicy
    sha256: str
    source_path: str

    def questions_for_unit(self, unit_type: str) -> dict[str, dict[str, Any]]:
        if unit_type == "thread":
            return self.thread_questions
        if unit_type == "turn":
            return self.turn_questions
        raise ValueError(f"Unsupported unit_type: {unit_type!r} (expected 'thread' or 'turn')")


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None
    twitterapi_io_key: str | None
    db_path: Path
    openai_api_key: str | None = None
    typesafe_api_key: str | None = None
    decisions_model: str = "gemini-decision-1"
    image_resolution: str = "low"
    twitter_base_url: str = "https://api.twitterapi.io"

    @classmethod
    def from_env(cls, db_override: str | Path | None = None) -> "Settings":
        load_dotenv()
        resolution = os.getenv("GROK_IMAGE_RESOLUTION", "low").strip().lower()
        if resolution not in VALID_RESOLUTIONS:
            raise ValueError(
                f"GROK_IMAGE_RESOLUTION={resolution!r} must be one of {sorted(VALID_RESOLUTIONS)}"
            )
        db_raw = db_override or os.getenv("GROK_STUDY_DB", "data/study.sqlite")
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            twitterapi_io_key=os.getenv("TWITTERAPI_IO_KEY") or None,
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            typesafe_api_key=os.getenv("TYPESAFE_API_KEY") or None,
            db_path=Path(db_raw),
            decisions_model=os.getenv("GROK_DECISIONS_MODEL", "gemini-decision-1").strip(),
            image_resolution=resolution,
        )


def validate_questions_map(questions: dict[str, dict[str, Any]], section: str) -> list[str]:
    """Validate a question dictionary against Gemini Decisions API constraints.

    Returns a list of non-fatal warning strings and raises ValueError on schema errors.
    """
    warnings: list[str] = []
    if not isinstance(questions, dict):
        raise ValueError(f"{section} must be a mapping of question_key -> spec")
    if len(questions) > 1000:
        raise ValueError(f"{section} has {len(questions)} questions; Decisions API limit is 1000")

    for key, spec in questions.items():
        if not QUESTION_KEY_RE.match(key):
            raise ValueError(
                f"{section}.{key}: question key must match {QUESTION_KEY_RE.pattern}"
            )
        if not isinstance(spec, dict):
            raise ValueError(f"{section}.{key}: specification must be a mapping")

        qtype = spec.get("type")
        if qtype not in VALID_QUESTION_TYPES:
            raise ValueError(
                f"{section}.{key}: type={qtype!r} must be one of {sorted(VALID_QUESTION_TYPES)}"
            )

        instructions = spec.get("instructions")
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError(f"{section}.{key}: non-empty text 'instructions' is required")

        criteria = spec.get("criteria")
        if qtype == "noul":
            if criteria is not None:
                if not isinstance(criteria, dict):
                    raise ValueError(f"{section}.{key}: noul criteria must be a mapping")
                allowed = {"true_description", "false_description"}
                unknown = set(criteria.keys()) - allowed
                if unknown:
                    raise ValueError(
                        f"{section}.{key}: unknown noul criteria keys {sorted(unknown)}"
                    )
        elif qtype == "choice":
            if not isinstance(criteria, dict) or not (2 <= len(criteria) <= 255):
                raise ValueError(
                    f"{section}.{key}: choice criteria must be a mapping with 2..255 options"
                )
            for opt_key, opt_desc in criteria.items():
                if not isinstance(opt_key, str) or not (1 <= len(opt_key) <= 128):
                    raise ValueError(
                        f"{section}.{key}: choice option key {opt_key!r} must be 1..128 chars"
                    )
                if opt_key != opt_key.strip():
                    raise ValueError(
                        f"{section}.{key}: choice option key {opt_key!r} cannot have leading/trailing spaces"
                    )
                if len(opt_key.encode("utf-8")) > 512:
                    raise ValueError(
                        f"{section}.{key}: choice option key {opt_key!r} exceeds 512 UTF-8 bytes"
                    )
                if not isinstance(opt_desc, str):
                    raise ValueError(
                        f"{section}.{key}: choice option {opt_key!r} description must be a string"
                    )
                if "none_of_the_above" in opt_key.lower():
                    warnings.append(
                        f"{section}.{key}: avoid positional key {opt_key!r}; Decisions API sorts choice keys alphabetically (prefer 'other')."
                    )
        elif qtype == "score":
            if not isinstance(criteria, list) or not (2 <= len(criteria) <= 255):
                raise ValueError(
                    f"{section}.{key}: score criteria must be a list of 2..255 non-empty strings"
                )
            for idx, level_desc in enumerate(criteria):
                if not isinstance(level_desc, str) or not level_desc.strip():
                    raise ValueError(
                        f"{section}.{key}: score level {idx} must be a non-empty string"
                    )
    return warnings


def load_codebook(path: str | Path) -> tuple[Codebook, list[str]]:
    """Load, validate, and hash a YAML codebook for Gemini Decisions API."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Codebook {p} must contain a top-level YAML mapping")

    thread_q = raw.get("thread_questions") or {}
    turn_q = raw.get("turn_questions") or {}
    warnings = validate_questions_map(thread_q, "thread_questions")
    warnings.extend(validate_questions_map(turn_q, "turn_questions"))

    if not thread_q and not turn_q:
        raise ValueError(f"Codebook {p} defines neither thread_questions nor turn_questions")

    ap_raw = raw.get("audit_policy") or {}
    audit_policy = AuditPolicy(
        default_confidence_threshold=float(ap_raw.get("default_confidence_threshold", 0.72)),
        high_entropy_choice_threshold=float(ap_raw.get("high_entropy_choice_threshold", 0.85)),
        priority_breach_prob_threshold=float(ap_raw.get("priority_breach_prob_threshold", 0.55)),
    )

    canonical_payload = {
        "name": raw.get("name", p.stem),
        "version": str(raw.get("version", "0.1.0")),
        "thread_questions": thread_q,
        "turn_questions": turn_q,
    }
    sha = hashlib.sha256(
        json.dumps(canonical_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    codebook = Codebook(
        name=str(raw.get("name", p.stem)),
        version=str(raw.get("version", "0.1.0")),
        description=str(raw.get("description", "")).strip(),
        model=str(raw.get("model", "gemini-decision-1")).strip(),
        thread_questions=thread_q,
        turn_questions=turn_q,
        audit_policy=audit_policy,
        sha256=sha,
        source_path=str(p),
    )
    return codebook, warnings


@dataclass(frozen=True)
class SamplingStratum:
    name: str
    description: str
    query: str
    query_type: str = "Latest"
    max_pages: int = 3
    target_threads: int = 30
    epoch: str = "unspecified"
    domain: str = "general"
    sampling_mode: str = "targeted"


@dataclass(frozen=True)
class SamplingPlan:
    strata: list[SamplingStratum]
    max_replies_per_thread: int = 60
    max_reply_pages_per_thread: int = 3
    min_turns_per_thread: int = 3
    require_grok_reply: bool = True
    min_age_days: int = 0
    include_quoted_tweets: bool = True
    request_delay_seconds: float = 0.35


def load_sampling_plan(path: str | Path) -> SamplingPlan:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw.get("strata"):
        raise ValueError(f"Sampling plan {p} must define a non-empty 'strata' list")

    strata = [
        SamplingStratum(
            name=str(item["name"]),
            description=str(item.get("description", "")),
            query=str(item["query"]),
            query_type=str(item.get("query_type", "Latest")),
            max_pages=int(item.get("max_pages", 3)),
            target_threads=int(item.get("target_threads", 30)),
            epoch=str(item.get("epoch", "unspecified")),
            domain=str(item.get("domain", "general")),
            sampling_mode=str(item.get("sampling_mode", "targeted")),
        )
        for item in raw["strata"]
    ]
    limits = raw.get("collection_limits") or {}
    return SamplingPlan(
        strata=strata,
        max_replies_per_thread=int(limits.get("max_replies_per_thread", 60)),
        max_reply_pages_per_thread=int(limits.get("max_reply_pages_per_thread", 3)),
        min_turns_per_thread=int(limits.get("min_turns_per_thread", 3)),
        require_grok_reply=bool(limits.get("require_grok_reply", True)),
        min_age_days=int(limits.get("min_age_days", 0)),
        include_quoted_tweets=bool(limits.get("include_quoted_tweets", True)),
        request_delay_seconds=float(limits.get("request_delay_seconds", 0.35)),
    )
