"""Multi-model structured judging & cross-paradigm inter-model reliability / calibration suite.

Compares the frozen System-One calibrated Decisions API (`gemini-decision-1`) against
multiple generative structured-output judges (`gemini-4-argon`, `gemini-4-hydrogen`,
`gemma-4-31b-it`, `gemini-3.5-flash-lite`) via the Gemini Interactions API (`response_format`),
computing:
  - Multi-model Krippendorff's alpha across architectures
  - Pairwise Cohen's kappa and exact agreement matrices
  - Calibration (Brier score & ECE) of `gemini-decision-1` probabilities vs. frontier consensus
  - Uncertainty-disagreement alignment (Yadav, 2026): whether `gemini-decision-1`'s
    native confidence/entropy predicts where frontier models themselves disagree.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import httpx
import numpy as np

from grok_didactic.analysis import (
    binary_brier_and_ece,
    cohens_kappa,
    hard_label_from_answer,
    krippendorffs_alpha_nominal,
)
from grok_didactic.config import Codebook
from grok_didactic.db import StudyDatabase
from grok_didactic.decisions_coder import (
    SAFETY_ERROR_CODES,
    DecisionCallResult,
    _extract_error_code,
    _persist_result,
    serialize_thread_blocks,
)
from grok_didactic.twitter_client import extract_focal_grok_subgraph, reconstruct_thread_tree


def build_judge_json_schema(questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compile a Decisions-API YAML question map into a strict JSON Schema for Interactions API."""
    properties: dict[str, Any] = {}
    required: list[str] = []

    for qkey, spec in questions.items():
        qtype = spec["type"]
        desc = spec["instructions"].strip()
        required.append(qkey)

        if qtype == "noul":
            properties[qkey] = {
                "type": "object",
                "description": desc,
                "properties": {
                    "label": {"type": "string", "enum": ["yes", "no"]},
                    "probability_yes": {
                        "type": "number",
                        "description": "Calibrated probability in [0.01, 0.99] that the answer is yes.",
                    },
                },
                "required": ["label", "probability_yes"],
            }
        elif qtype == "choice":
            options = sorted(spec["criteria"].keys())
            properties[qkey] = {
                "type": "object",
                "description": desc,
                "properties": {
                    "choice": {"type": "string", "enum": options},
                    "confidence": {
                        "type": "number",
                        "description": "Confidence in [0.0, 1.0] for the chosen option.",
                    },
                },
                "required": ["choice", "confidence"],
            }
        elif qtype == "score":
            max_level = len(spec["criteria"]) - 1
            properties[qkey] = {
                "type": "object",
                "description": desc,
                "properties": {
                    "score_level": {
                        "type": "integer",
                        "enum": list(range(max_level + 1)),
                    },
                    "confidence": {
                        "type": "number",
                        "description": "Confidence in [0.0, 1.0] for the chosen rubric level.",
                    },
                },
                "required": ["score_level", "confidence"],
            }

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


def build_judge_rubric_prompt(questions: dict[str, dict[str, Any]]) -> str:
    """Format the full codebook definitions into a deterministic system instruction."""
    lines = [
        "You are an expert Learning Sciences and CSCL qualitative discourse coder.",
        "Evaluate the provided X (@grok) conversation thread independently against EVERY",
        "codebook item below and return ONLY valid JSON matching the required schema.",
        "Base your judgments strictly on observable evidence in the thread and attached media.",
        "",
        "=== CODEBOOK DEFINITIONS ===",
    ]
    for qkey, spec in questions.items():
        qtype = spec["type"]
        lines.append(f"\n[{qkey}] (type={qtype})")
        lines.append(f"Question: {spec['instructions'].strip()}")
        criteria = spec.get("criteria")
        if qtype == "noul" and isinstance(criteria, dict):
            lines.append(f"  - yes: {criteria.get('true_description', '').strip()}")
            lines.append(f"  - no:  {criteria.get('false_description', '').strip()}")
        elif qtype == "choice" and isinstance(criteria, dict):
            for opt_k in sorted(criteria.keys()):
                lines.append(f"  - {opt_k}: {criteria[opt_k].strip()}")
        elif qtype == "score" and isinstance(criteria, list):
            for idx, desc in enumerate(criteria):
                lines.append(f"  - {idx}: {desc.strip()}")
    return "\n".join(lines)


def _normalize_judge_json(
    raw_obj: dict[str, Any],
    questions: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Map structured JSON judge output into the canonical Decisions API answer format."""
    answers: dict[str, dict[str, Any]] = {}
    for qkey, spec in questions.items():
        qtype = spec["type"]
        item = raw_obj.get(qkey) or {}
        if qtype == "noul":
            lbl = str(item.get("label", "no")).strip().lower()
            p_raw = item.get("probability_yes")
            if p_raw is None:
                p = 0.85 if lbl == "yes" else 0.15
            else:
                p = min(0.99, max(0.01, float(p_raw)))
            # Keep probability side consistent with chosen binary label if inverted
            if lbl == "yes" and p < 0.5:
                p = max(0.51, 1.0 - p)
            elif lbl == "no" and p >= 0.5:
                p = min(0.49, 1.0 - p)
            answers[qkey] = {
                "type": "noul",
                "noul": round(p, 4),
                "confidence": round(max(p, 1.0 - p), 4),
            }
        elif qtype == "choice":
            options = sorted(spec["criteria"].keys())
            choice = str(item.get("choice", options[-1])).strip()
            if choice not in options:
                choice = "other" if "other" in options else options[0]
            conf = min(0.99, max(1.0 / len(options), float(item.get("confidence", 0.75))))
            rem = (1.0 - conf) / max(1, len(options) - 1)
            probs = {k: round(conf if k == choice else rem, 4) for k in options}
            answers[qkey] = {
                "type": "choice",
                "choice": choice,
                "probabilities": probs,
                "confidence": round(conf, 4),
            }
        elif qtype == "score":
            n_levels = len(spec["criteria"])
            lvl = int(item.get("score_level", 0))
            lvl = max(0, min(n_levels - 1, lvl))
            conf = min(0.99, max(1.0 / n_levels, float(item.get("confidence", 0.75))))
            rem = (1.0 - conf) / max(1, n_levels - 1)
            probs = {str(i): round(conf if i == lvl else rem, 4) for i in range(n_levels)}
            legend = {str(i): desc for i, desc in enumerate(spec["criteria"])}
            answers[qkey] = {
                "type": "score",
                "score": float(lvl),
                "probabilities": probs,
                "legend": legend,
                "confidence": round(conf, 4),
            }
    return answers


class InteractionsJudgeBackend:
    """Structured-output generative judge using Gemini Interactions API (`v1`).

    Supports `gemini-4-argon`, `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-3.5-flash-lite`,
    `gemma-4-31b-it`, and `gemma-4-26b-a4b-it`.
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gemini-4-hydrogen",
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for live Interactions API judging")
        from google import genai

        self.model = model
        self.max_retries = max_retries
        self.client = genai.Client(api_key=api_key, http_options={"timeout": 45000})

    def evaluate(
        self,
        input_blocks: list[dict[str, Any]],
        questions: dict[str, dict[str, Any]],
    ) -> DecisionCallResult:
        schema = build_judge_json_schema(questions)
        sys_inst = build_judge_rubric_prompt(questions)

        # Interactions API accepts text + image blocks; pass text-only for text-only models if needed
        blocks = list(input_blocks)
        if self.model.startswith("gemma-"):
            blocks = [b for b in blocks if b.get("type") == "text"]

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                interaction = self.client.interactions.create(
                    model=self.model,
                    input=blocks,
                    system_instruction=sys_inst,
                    store=False,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                )
                raw_text = (interaction.output_text or "").strip()
                parsed = json.loads(raw_text)
                answers = _normalize_judge_json(parsed, questions)
                usage_obj = getattr(interaction, "usage", None)
                usage: dict[str, Any] = {}
                if usage_obj is not None:
                    usage = (
                        usage_obj.model_dump(exclude_none=True)
                        if hasattr(usage_obj, "model_dump")
                        else {
                            "total_input_tokens": getattr(usage_obj, "total_input_tokens", None),
                            "total_output_tokens": getattr(usage_obj, "total_output_tokens", None),
                            "total_tokens": getattr(usage_obj, "total_tokens", None),
                        }
                    )
                return DecisionCallResult(status="ok", answers=answers, usage=usage)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                err_code = _extract_error_code(exc)
                if err_code in SAFETY_ERROR_CODES:
                    has_images = any(b.get("type") == "image" for b in blocks)
                    if has_images:
                        blocks = [b for b in blocks if b.get("type") == "text"]
                        continue
                    return DecisionCallResult(
                        status="safety_blocked",
                        answers=None,
                        usage=None,
                        error_code=err_code,
                        error_message=str(exc),
                    )
                if attempt < self.max_retries:
                    time.sleep(min(20.0, (2 ** attempt) * 1.5))
                    continue
        return DecisionCallResult(
            status="error",
            answers=None,
            usage=None,
            error_code="api_error",
            error_message=str(last_exc),
        )


def select_stratified_validation_panel(
    db: StudyDatabase,
    *,
    codebook_hash: str,
    primary_model: str = "gemini-decision-1",
    panel_size: int = 120,
    seed: int = 42,
) -> list[str]:
    """Select a stratified, breach-balanced validation panel of conversation IDs.

    Ensures all strata/domains AND both breached and intact threads (as scored by
    `primary_model`) are well represented for cross-model reliability benchmarking.
    """
    all_decs = db.get_decisions(unit_type="thread", codebook_hash=codebook_hash, status="ok")
    primary = [d for d in all_decs if d["model"] == primary_model]
    if not primary:
        return [t["conversation_id"] for t in db.list_threads()[:panel_size]]

    rng = random.Random(seed)
    by_bucket: dict[tuple[str, str], list[str]] = defaultdict(list)
    for d in primary:
        a = d["answers"]
        btype = (a.get("breach_type") or {}).get("choice", "no_breach")
        p_abs = float((a.get("produces_absurd_synthesis") or {}).get("noul", 0.0))
        bgroup = "breach" if (btype != "no_breach" or p_abs >= 0.5) else "intact"
        by_bucket[(d["stratum"], bgroup)].append(d["conversation_id"])

    for ids in by_bucket.values():
        rng.shuffle(ids)

    selected: list[str] = []
    # Round-robin across (stratum, breach_group) buckets for balanced coverage
    bucket_keys = sorted(by_bucket.keys())
    while len(selected) < min(panel_size, len(primary)):
        progressed = False
        for bk in bucket_keys:
            if by_bucket[bk] and len(selected) < panel_size:
                selected.append(by_bucket[bk].pop())
                progressed = True
        if not progressed:
            break
    return selected


def _normalize_external_decision_answers(
    raw_answers: dict[str, Any] | list[dict[str, Any]],
    questions: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Normalize OpenAI `/v1/decisions` (`gpt-6-luna`) or TypeSafe Jev `/v1/systemone` answers
    into the canonical Gemini Decisions answer format for apples-to-apples IRR & calibration.
    """
    if isinstance(raw_answers, list):
        ans_map: dict[str, Any] = {str(item.get("name", "")): item for item in raw_answers if isinstance(item, dict)}
    else:
        ans_map = raw_answers

    answers: dict[str, dict[str, Any]] = {}
    for qkey, spec in questions.items():
        qtype = spec["type"]
        raw = ans_map.get(qkey) or {}
        if qtype == "noul":
            p = raw.get("noul")
            if p is None:
                p = raw.get("probability", 0.5)
            p_f = min(0.99, max(0.01, float(p)))
            conf = float(raw.get("confidence", max(p_f, 1.0 - p_f)))
            answers[qkey] = {"type": "noul", "noul": round(p_f, 4), "confidence": round(conf, 4)}
        elif qtype == "choice":
            raw_probs = raw.get("probabilities") or {}
            if isinstance(raw_probs, list):
                probs = {
                    str(item.get("value")): float(item.get("probability", 0.0))
                    for item in raw_probs
                    if isinstance(item, dict) and item.get("value") is not None
                }
            else:
                probs = {str(k): float(v) for k, v in raw_probs.items()}
            choice = str(raw.get("choice") or "")
            if not choice and probs:
                choice = max(probs.items(), key=lambda kv: (float(kv[1]), kv[0]))[0]
            conf = float(raw.get("confidence") or (probs.get(choice, 0.5) if probs else 0.5))
            answers[qkey] = {
                "type": "choice",
                "choice": choice,
                "probabilities": {k: round(v, 4) for k, v in probs.items()},
                "confidence": round(conf, 4),
            }
        elif qtype == "score":
            criteria = spec["criteria"]
            legend = {str(i): desc for i, desc in enumerate(criteria)}
            raw_probs = raw.get("probabilities") or {}
            probs_indexed: dict[str, float] = {}
            if isinstance(raw_probs, list):
                for item in raw_probs:
                    if isinstance(item, dict) and item.get("value") is not None:
                        probs_indexed[str(item["value"])] = float(item.get("probability", 0.0))
            else:
                for i, desc in enumerate(criteria):
                    if str(i) in raw_probs:
                        probs_indexed[str(i)] = float(raw_probs[str(i)])
                    elif desc in raw_probs:
                        probs_indexed[str(i)] = float(raw_probs[desc])
            score_val = float(raw.get("score", 0.0))
            conf = float(raw.get("confidence") or (max(probs_indexed.values()) if probs_indexed else 0.5))
            answers[qkey] = {
                "type": "score",
                "score": round(score_val, 4),
                "legend": legend,
                "probabilities": {k: round(v, 4) for k, v in probs_indexed.items()},
                "confidence": round(conf, 4),
            }
    return answers


class OpenAIDecisionsBackend:
    """OpenAI Decisions API (`POST https://api.openai.com/v1/decisions`, e.g. `gpt-6-luna`)."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gpt-6-luna",
        base_url: str = "https://api.openai.com/v1",
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI Decisions API (`gpt-6-luna`)")
        self.model = model
        self.max_retries = max_retries
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=45.0,
        )

    def evaluate(
        self,
        input_blocks: list[dict[str, Any]],
        questions: dict[str, dict[str, Any]],
    ) -> DecisionCallResult:
        text_state = "\n".join(b.get("text", "") for b in input_blocks if b.get("type") == "text")
        oa_questions: list[dict[str, Any]] = []
        for qkey, spec in questions.items():
            qtype = spec["type"]
            if qtype == "noul":
                instr = spec["instructions"].strip()
                crit = spec.get("criteria") or {}
                if crit.get("true_description") or crit.get("false_description"):
                    instr = (
                        f"{instr}\nTrue when: {crit.get('true_description', '').strip()}\n"
                        f"False when: {crit.get('false_description', '').strip()}"
                    )
                oa_questions.append({"name": qkey, "type": "predicate", "instructions": instr})
            elif qtype == "choice":
                oa_questions.append(
                    {
                        "name": qkey,
                        "type": "choice",
                        "instructions": spec["instructions"].strip(),
                        "choices": [
                            {"value": k, "description": v.strip()}
                            for k, v in sorted(spec["criteria"].items())
                        ],
                    }
                )
            elif qtype == "score":
                oa_questions.append(
                    {
                        "name": qkey,
                        "type": "score",
                        "instructions": spec["instructions"].strip(),
                        "levels": [
                            {"label": str(i), "description": desc.strip()}
                            for i, desc in enumerate(spec["criteria"])
                        ],
                    }
                )

        payload = {"model": self.model, "input": text_state, "questions": oa_questions}
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post("/decisions", json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    answers = _normalize_external_decision_answers(data.get("answers") or [], questions)
                    raw_usage = data.get("usage") or {}
                    usage = {
                        "total_input_tokens": raw_usage.get("input_tokens") or raw_usage.get("prompt_tokens"),
                        "total_output_tokens": raw_usage.get("output_tokens") or raw_usage.get("completion_tokens") or 0,
                        "total_tokens": raw_usage.get("total_tokens"),
                    }
                    return DecisionCallResult(status="ok", answers=answers, usage=usage)
                if resp.status_code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    time.sleep(min(20.0, (2 ** attempt) * 1.5))
                    continue
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(min(20.0, (2 ** attempt) * 1.5))
                    continue
        return DecisionCallResult(
            status="error",
            answers=None,
            usage=None,
            error_code="openai_decisions_error",
            error_message=str(last_exc),
        )


class TypeSafeJevBackend:
    """TypeSafe AI Jev System-One API (`POST https://api.typesafe.ai/v1/systemone`)."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "jev-latest",
        base_url: str = "https://api.typesafe.ai/v1",
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError("TYPESAFE_API_KEY is required for TypeSafe AI Jev (`jev-latest`)")
        self.model = model
        self.max_retries = max_retries
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "TypeSafe-Danger-Zone-Long-Context": "true",
            },
            timeout=45.0,
        )

    def evaluate(
        self,
        input_blocks: list[dict[str, Any]],
        questions: dict[str, dict[str, Any]],
    ) -> DecisionCallResult:
        text_state = "\n".join(b.get("text", "") for b in input_blocks if b.get("type") == "text")
        payload = {"model": self.model, "state": text_state, "questions": questions}
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post("/systemone", json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    answers = _normalize_external_decision_answers(data.get("answers") or {}, questions)
                    raw_usage = data.get("usage") or {}
                    usage = {
                        "total_input_tokens": raw_usage.get("input_tokens"),
                        "total_output_tokens": raw_usage.get("output_tokens") or 0,
                        "total_tokens": (raw_usage.get("input_tokens") or 0) + (raw_usage.get("output_tokens") or 0),
                        "resolved_model": data.get("model"),
                    }
                    return DecisionCallResult(status="ok", answers=answers, usage=usage)
                if resp.status_code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    time.sleep(min(20.0, (2 ** attempt) * 1.5))
                    continue
                resp.raise_for_status()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(min(20.0, (2 ** attempt) * 1.5))
                    continue
        return DecisionCallResult(
            status="error",
            answers=None,
            usage=None,
            error_code="typesafe_jev_error",
            error_message=str(last_exc),
        )


def build_judge_backend(
    model_name: str,
    *,
    gemini_api_key: str | None = None,
    openai_api_key: str | None = None,
    typesafe_api_key: str | None = None,
) -> InteractionsJudgeBackend | OpenAIDecisionsBackend | TypeSafeJevBackend:
    """Route a model name cleanly to Google Interactions, OpenAI Decisions, or TypeSafe Jev."""
    low = model_name.lower()
    if low.startswith("gpt-6-luna") or low.startswith("openai:"):
        clean = model_name.split(":", 1)[1] if ":" in model_name else model_name
        return OpenAIDecisionsBackend(openai_api_key or "", model=clean)
    if low.startswith("jev") or low.startswith("typesafe:"):
        clean = model_name.split(":", 1)[1] if ":" in model_name else model_name
        return TypeSafeJevBackend(typesafe_api_key or "", model=clean)
    return InteractionsJudgeBackend(gemini_api_key or "", model=model_name)


def run_multi_model_panel(
    db: StudyDatabase,
    codebook: Codebook,
    *,
    api_key: str,
    models: list[str],
    conversation_ids: list[str],
    run_id: str,
    openai_api_key: str | None = None,
    typesafe_api_key: str | None = None,
    include_media: bool = True,
    image_resolution: str = "low",
    workers: int = 3,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run multiple judge/decision models over the exact same thread panel, storing every model in SQLite."""
    # Pre-serialize focal thread blocks once on the main thread
    serialized: dict[str, list[dict[str, Any]]] = {}
    for cid in conversation_ids:
        tweets = db.get_thread_tweets(cid)
        if not tweets:
            continue
        ordered = extract_focal_grok_subgraph(reconstruct_thread_tree(tweets))
        serialized[cid] = serialize_thread_blocks(
            ordered,
            include_media=include_media,
            image_resolution=image_resolution,
        )

    per_model_stats: dict[str, dict[str, Any]] = {}
    for model_name in models:
        backend = build_judge_backend(
            model_name,
            gemini_api_key=api_key,
            openai_api_key=openai_api_key,
            typesafe_api_key=typesafe_api_key,
        )
        stats = {
            "threads_processed": 0,
            "threads_skipped": 0,
            "safety_blocked": 0,
            "errors": 0,
            "flagged_for_audit": 0,
            "total_input_tokens": 0,
        }
        pending = []
        for cid, blocks in serialized.items():
            if not force and db.has_decision(
                unit_type="thread",
                conversation_id=cid,
                tweet_id="",
                codebook_hash=codebook.sha256,
                model=model_name,
            ):
                stats["threads_skipped"] += 1
            else:
                pending.append((cid, blocks))

        if pending:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = {
                    pool.submit(backend.evaluate, blocks, codebook.thread_questions): cid
                    for cid, blocks in pending
                }
                done = 0
                for fut in as_completed(futs):
                    cid = futs[fut]
                    res = fut.result()
                    _persist_result(
                        db, run_id, "thread", cid, "", codebook, model_name, res, stats
                    )
                    stats["threads_processed"] += 1
                    done += 1
                    if done % 15 == 0 or done == len(pending):
                        print(
                            f"[panel {model_name} {done}/{len(pending)}] "
                            f"ok_tokens={stats['total_input_tokens']} "
                            f"safety={stats['safety_blocked']} err={stats['errors']}",
                            flush=True,
                        )
        per_model_stats[model_name] = stats
    return per_model_stats


def evaluate_cross_model_reliability(
    db: StudyDatabase,
    codebook: Codebook,
    *,
    models: list[str],
    primary_model: str = "gemini-decision-1",
    noul_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute cross-model Krippendorff's alpha, pairwise Cohen's kappa, calibration vs consensus,
    and Yadav (2026) uncertainty-vs-disagreement alignment.
    """
    all_decs = db.get_decisions(unit_type="thread", codebook_hash=codebook.sha256, status="ok")
    by_model: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for d in all_decs:
        if d["model"] in models:
            by_model[d["model"]][d["conversation_id"]] = d

    # Common intersection across requested models
    available_models = [m for m in models if by_model.get(m)]
    if len(available_models) < 2:
        raise ValueError(f"Need >=2 models with coded decisions; found {available_models}")

    common_ids = sorted(set.intersection(*(set(by_model[m].keys()) for m in available_models)))
    judge_models = [m for m in available_models if m != primary_model]

    report: dict[str, Any] = {
        "codebook_name": codebook.name,
        "codebook_sha256": codebook.sha256,
        "models_compared": available_models,
        "primary_model": primary_model,
        "n_common_threads": len(common_ids),
        "questions": {},
    }

    for qkey, spec in codebook.thread_questions.items():
        qtype = spec["type"]
        label_mat: list[list[str | None]] = []
        labels_by_model: dict[str, list[str]] = {}

        for m in available_models:
            lbls = [
                hard_label_from_answer(by_model[m][cid]["answers"].get(qkey, {}), noul_threshold)
                for cid in common_ids
            ]
            labels_by_model[m] = lbls
            label_mat.append(list(lbls))

        alpha_all = krippendorffs_alpha_nominal(label_mat)

        pairwise: dict[str, dict[str, float | None]] = {}
        for i in range(len(available_models)):
            for j in range(i + 1, len(available_models)):
                ma, mb = available_models[i], available_models[j]
                la, lb = labels_by_model[ma], labels_by_model[mb]
                acc = sum(1 for a, b in zip(la, lb) if a == b) / len(la) if la else None
                kap = cohens_kappa(la, lb)
                pairwise[f"{ma}__vs__{mb}"] = {
                    "exact_agreement": round(acc, 4) if acc is not None else None,
                    "cohens_kappa": round(kap, 4) if kap is not None else None,
                }

        # Evaluate primary_model calibration & uncertainty against judge consensus
        consensus_metrics: dict[str, Any] = {}
        if primary_model in by_model and judge_models:
            consensus_labels: list[str] = []
            primary_labels: list[str] = []
            b_probs: list[float] = []
            b_true: list[int] = []
            conf_when_judges_agree: list[float] = []
            conf_when_judges_disagree: list[float] = []

            for idx, cid in enumerate(common_ids):
                j_votes = [labels_by_model[jm][idx] for jm in judge_models]
                vote_counts = Counter(j_votes)
                top_lbl, top_cnt = vote_counts.most_common(1)[0]
                unanimous = top_cnt == len(judge_models)

                p_ans = by_model[primary_model][cid]["answers"].get(qkey, {})
                p_lbl = labels_by_model[primary_model][idx]
                p_conf = float(p_ans.get("confidence", 0.5))

                if unanimous:
                    conf_when_judges_agree.append(p_conf)
                else:
                    conf_when_judges_disagree.append(p_conf)

                # Use strict majority (> 50%) as consensus pseudo-reference
                if top_cnt > len(judge_models) / 2.0 or len(judge_models) == 1:
                    consensus_labels.append(top_lbl)
                    primary_labels.append(p_lbl)
                    if qtype == "noul" and top_lbl in {"yes", "no"}:
                        b_probs.append(float(p_ans.get("noul", 0.5)))
                        b_true.append(1 if top_lbl == "yes" else 0)

            cons_acc = (
                sum(1 for c, p in zip(consensus_labels, primary_labels) if c == p)
                / len(consensus_labels)
                if consensus_labels
                else None
            )
            cons_kappa = cohens_kappa(consensus_labels, primary_labels)
            calib = binary_brier_and_ece(b_probs, b_true) if b_probs else {}
            consensus_metrics = {
                "n_majority_consensus": len(consensus_labels),
                "primary_vs_consensus_accuracy": round(cons_acc, 4) if cons_acc is not None else None,
                "primary_vs_consensus_kappa": round(cons_kappa, 4) if cons_kappa is not None else None,
                **calib,
                "primary_mean_conf_when_judges_agree": (
                    round(float(np.mean(conf_when_judges_agree)), 4)
                    if conf_when_judges_agree
                    else None
                ),
                "primary_mean_conf_when_judges_disagree": (
                    round(float(np.mean(conf_when_judges_disagree)), 4)
                    if conf_when_judges_disagree
                    else None
                ),
                "n_judges_unanimous": len(conf_when_judges_agree),
                "n_judges_disagree": len(conf_when_judges_disagree),
            }

        report["questions"][qkey] = {
            "type": qtype,
            "krippendorff_alpha_all_models": round(alpha_all, 4) if alpha_all is not None else None,
            "pairwise": pairwise,
            "consensus_benchmark": consensus_metrics,
        }

    return report
