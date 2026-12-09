"""Multimodal qualitative coding engine built on the Gemini Decisions API (v1beta)."""

from __future__ import annotations

import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from grok_didactic.config import AuditPolicy, Codebook
from grok_didactic.db import StudyDatabase
from grok_didactic.twitter_client import (
    OrderedTurn,
    extract_focal_grok_subgraph,
    reconstruct_thread_tree,
)

# Ordered longest-first so "image_safety" is matched before the shorter substring "safety".
SAFETY_ERROR_CODES = (
    "image_safety",
    "prohibited_content",
    "content_blocked",
    "blocklist",
    "safety",
)


def normalized_entropy(probabilities: dict[str, float]) -> float:
    """Compute normalized Shannon entropy in [0, 1] over a discrete distribution."""
    probs = [float(p) for p in probabilities.values() if float(p) > 0.0]
    k = len(probabilities)
    if k <= 1 or not probs:
        return 0.0
    h = -sum(p * math.log(p) for p in probs)
    return min(1.0, max(0.0, h / math.log(k)))


def serialize_thread_blocks(
    ordered_turns: list[OrderedTurn],
    *,
    target_tweet_id: str | None = None,
    include_media: bool = True,
    image_resolution: str = "low",
    max_images: int = 4,
) -> list[dict[str, Any]]:
    """Serialize a reconstructed X conversation tree into Decisions API input blocks.

    Follows Gemini Decisions API input rules:
    - Multi-turn conversation trees are serialized as explicit structured text.
    - Explicit newlines separate text segments (adjacent text blocks concatenate directly).
    - Attached photo URLs use public HTTPS `uri` blocks with explicit `mime_type` and `resolution`.
    """
    lines: list[str] = [
        "=== X CONVERSATION THREAD (ROOT-TO-LEAF TREE ORDER) ===",
        "Roles: [AI:@grok] indicates the @grok AI account; [HUMAN] indicates a human X user.",
        "Phases: pre_grok (before @grok in branch), grok_turn (@grok reply), post_grok (after @grok).",
        "",
    ]

    media_refs: list[tuple[str, str, str]] = []  # (label, url, mime_type)
    target_turn_obj: OrderedTurn | None = None

    for ot in ordered_turns:
        tw = ot.tweet
        tid = str(tw["tweet_id"])
        role = "AI:@grok" if tw.get("is_grok") else f"HUMAN:@{tw.get('author_username', 'unknown')}"
        parent_str = f" reply_to={tw['parent_tweet_id']}" if tw.get("parent_tweet_id") else " ROOT"
        marker = " <<< TARGET_TURN" if target_tweet_id and tid == target_tweet_id else ""
        if marker:
            target_turn_obj = ot

        indent = "  " * min(ot.depth, 6)
        header = (
            f"{indent}[Turn {ot.turn_index} | id={tid} | {role} | phase={ot.phase} | "
            f"depth={ot.depth}{parent_str} | likes={tw.get('like_count', 0)} "
            f"replies={tw.get('reply_count', 0)}]{marker}"
        )
        lines.append(header)
        lines.append(f"{indent}{tw.get('text', '').strip()}")

        quoted = tw.get("quoted_tweet")
        if isinstance(quoted, dict) and quoted.get("text"):
            q_user = quoted.get("author_username", "unknown")
            lines.append(f"{indent}  [QUOTED_TWEET by @{q_user}]: {quoted['text'].strip()}")
            for m in quoted.get("media") or []:
                if m.get("type") == "image" and m.get("url"):
                    media_refs.append((f"Image from quoted tweet in Turn {ot.turn_index}", m["url"], m.get("mime_type", "image/jpeg")))

        for m in tw.get("media") or []:
            if m.get("type") == "image" and m.get("url"):
                media_refs.append((f"Image attached to Turn {ot.turn_index} ({role})", m["url"], m.get("mime_type", "image/jpeg")))
            elif m.get("type") == "video" and m.get("thumbnail_url"):
                media_refs.append((f"Video thumbnail from Turn {ot.turn_index} ({role})", m["thumbnail_url"], "image/jpeg"))

        lines.append("")

    if target_turn_obj is not None:
        tw = target_turn_obj.tweet
        role = "AI:@grok" if tw.get("is_grok") else f"HUMAN:@{tw.get('author_username', 'unknown')}"
        lines.extend(
            [
                "=== TARGET_TURN TO EVALUATE ===",
                f"Turn index: {target_turn_obj.turn_index} | id={tw['tweet_id']} | {role} | phase={target_turn_obj.phase}",
                f"Text: {tw.get('text', '').strip()}",
                "",
            ]
        )

    blocks: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(lines)}]

    if include_media and media_refs:
        for label, url, mime in media_refs[:max_images]:
            if url.startswith("https://") or url.startswith("http://"):
                blocks.append({"type": "text", "text": f"\n[{label}]\n"})
                blocks.append(
                    {
                        "type": "image",
                        "uri": url,
                        "mime_type": mime,
                        "resolution": image_resolution,
                    }
                )
    return blocks


def compute_uncertainty_and_audit(
    answers: dict[str, dict[str, Any]],
    policy: AuditPolicy,
) -> tuple[float, float, bool, list[str]]:
    """Compute min confidence, max normalized entropy, and qualitative audit flags."""
    confidences: list[float] = []
    entropies: list[float] = []
    reasons: list[str] = []

    for qkey, ans in answers.items():
        conf = float(ans.get("confidence", 1.0))
        confidences.append(conf)
        if conf < policy.default_confidence_threshold:
            reasons.append(f"low_confidence:{qkey}={conf:.2f}")

        probs = ans.get("probabilities")
        if isinstance(probs, dict) and len(probs) >= 2:
            ent = normalized_entropy(probs)
            entropies.append(ent)
            if ent > policy.high_entropy_choice_threshold:
                reasons.append(f"high_entropy:{qkey}={ent:.2f}")

        if qkey == "produces_absurd_synthesis" and ans.get("type") == "noul":
            p_yes = float(ans.get("noul", 0.0))
            if p_yes >= policy.priority_breach_prob_threshold:
                reasons.append(f"priority_absurd_synthesis:p={p_yes:.2f}")

        if qkey == "topaze_nudging_present" and ans.get("type") == "noul":
            p_yes = float(ans.get("noul", 0.0))
            if p_yes >= policy.priority_breach_prob_threshold:
                reasons.append(f"priority_topaze_nudging:p={p_yes:.2f}")

    min_conf = min(confidences) if confidences else 1.0
    max_ent = max(entropies) if entropies else 0.0
    return min_conf, max_ent, bool(reasons), reasons


def _extract_error_code(exc: Exception) -> str | None:
    msg = str(exc).lower()
    for code in SAFETY_ERROR_CODES:
        if code in msg:
            return code
    return None


@dataclass
class DecisionCallResult:
    status: str  # "ok" | "safety_blocked" | "error"
    answers: dict[str, dict[str, Any]] | None
    usage: dict[str, Any] | None
    error_code: str | None = None
    error_message: str | None = None


def _normalize_sdk_answer(raw_ans: Any) -> dict[str, Any]:
    """Convert a google-genai SDK Answer object (or dict) into plain JSON-serializable dict."""
    if isinstance(raw_ans, dict):
        return raw_ans
    if hasattr(raw_ans, "model_dump"):
        return raw_ans.model_dump(exclude_none=True)

    atype = getattr(raw_ans, "type", None)
    out: dict[str, Any] = {"type": atype, "confidence": float(getattr(raw_ans, "confidence", 0.0))}
    if atype == "noul":
        out["noul"] = float(getattr(raw_ans, "noul", 0.5))
    elif atype == "choice":
        out["choice"] = getattr(raw_ans, "choice", None)
        out["probabilities"] = dict(getattr(raw_ans, "probabilities", {}) or {})
    elif atype == "score":
        out["score"] = float(getattr(raw_ans, "score", 0.0))
        out["probabilities"] = dict(getattr(raw_ans, "probabilities", {}) or {})
        out["legend"] = dict(getattr(raw_ans, "legend", {}) or {})
    return out


def _normalize_sdk_usage(raw_usage: Any) -> dict[str, Any]:
    if raw_usage is None:
        return {}
    if isinstance(raw_usage, dict):
        return raw_usage
    if hasattr(raw_usage, "model_dump"):
        return raw_usage.model_dump(exclude_none=True)
    return {
        "total_input_tokens": getattr(raw_usage, "total_input_tokens", None),
        "total_output_tokens": getattr(raw_usage, "total_output_tokens", 0),
        "total_tokens": getattr(raw_usage, "total_tokens", None),
    }


class LiveGeminiDecisionsBackend:
    """Live Gemini Decisions API backend (`v1beta`, `gemini-decision-1`)."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gemini-decision-1",
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for live Gemini Decisions coding")
        from google import genai

        self.model = model
        self.max_retries = max_retries
        self.client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})

    def evaluate(
        self,
        input_blocks: list[dict[str, Any]],
        questions: dict[str, dict[str, Any]],
    ) -> DecisionCallResult:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                res = self.client.decisions.create(
                    model=self.model,
                    input=input_blocks,
                    questions=questions,
                )
                answers = {k: _normalize_sdk_answer(v) for k, v in (res.answers or {}).items()}
                usage = _normalize_sdk_usage(getattr(res, "usage", None))
                return DecisionCallResult(status="ok", answers=answers, usage=usage)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                err_code = _extract_error_code(exc)
                if err_code in SAFETY_ERROR_CODES:
                    # If an attached image triggered image_safety, gracefully retry text-only once
                    has_images = any(b.get("type") == "image" for b in input_blocks)
                    if err_code == "image_safety" and has_images:
                        text_only = [b for b in input_blocks if b.get("type") == "text"]
                        try:
                            res = self.client.decisions.create(
                                model=self.model,
                                input=text_only,
                                questions=questions,
                            )
                            answers = {
                                k: _normalize_sdk_answer(v)
                                for k, v in (res.answers or {}).items()
                            }
                            usage = _normalize_sdk_usage(getattr(res, "usage", None))
                            usage["image_safety_fallback"] = True
                            return DecisionCallResult(status="ok", answers=answers, usage=usage)
                        except Exception as fallback_exc:  # noqa: BLE001
                            return DecisionCallResult(
                                status="safety_blocked",
                                answers=None,
                                usage=None,
                                error_code=_extract_error_code(fallback_exc) or err_code,
                                error_message=str(fallback_exc),
                            )
                    return DecisionCallResult(
                        status="safety_blocked",
                        answers=None,
                        usage=None,
                        error_code=err_code,
                        error_message=str(exc),
                    )
                if attempt < self.max_retries:
                    time.sleep(min(20.0, (2 ** attempt) * 1.25))
                    continue
        return DecisionCallResult(
            status="error",
            answers=None,
            usage=None,
            error_code="api_error",
            error_message=str(last_exc),
        )


class MockDecisionsBackend:
    """Deterministic, zero-cost heuristic backend mimicking Gemini Decision 1 output schemas.

    Useful for CI, dry-runs, codebook schema verification, and demonstrating the full
    IRR / calibration / ENA pipeline before executing live API calls.
    """

    def __init__(self, model: str = "mock-gemini-decision-1") -> None:
        self.model = model

    def evaluate(
        self,
        input_blocks: list[dict[str, Any]],
        questions: dict[str, dict[str, Any]],
    ) -> DecisionCallResult:
        full_text = "\n".join(b.get("text", "") for b in input_blocks if b.get("type") == "text")
        low = full_text.lower()
        target_match = re.search(r"=== TARGET_TURN TO EVALUATE ===\n(.*)", full_text, re.DOTALL)
        target_low = target_match.group(1).lower() if target_match else low
        has_image = any(b.get("type") == "image" for b in input_blocks) or "[image" in low

        answers: dict[str, dict[str, Any]] = {}
        for qkey, spec in questions.items():
            qtype = spec["type"]
            if qtype == "noul":
                p = self._score_noul(qkey, low, target_low, has_image)
                answers[qkey] = {
                    "type": "noul",
                    "noul": round(p, 4),
                    "confidence": round(max(p, 1.0 - p), 4),
                }
            elif qtype == "choice":
                probs = self._score_choice(qkey, spec["criteria"], low, target_low)
                top = max(probs.items(), key=lambda kv: (kv[1], kv[0]))[0]
                answers[qkey] = {
                    "type": "choice",
                    "choice": top,
                    "probabilities": {k: round(v, 4) for k, v in probs.items()},
                    "confidence": round(probs[top], 4),
                }
            elif qtype == "score":
                probs, legend = self._score_rubric(qkey, spec["criteria"], low)
                expected = sum(int(k) * v for k, v in probs.items())
                answers[qkey] = {
                    "type": "score",
                    "score": round(expected, 4),
                    "legend": legend,
                    "probabilities": {k: round(v, 4) for k, v in probs.items()},
                    "confidence": round(max(probs.values()), 4),
                }

        token_est = max(60, len(full_text) // 4)
        return DecisionCallResult(
            status="ok",
            answers=answers,
            usage={
                "total_input_tokens": token_est,
                "input_tokens_by_modality": [{"modality": "text", "tokens": token_est}],
                "total_output_tokens": 0,
                "total_tokens": token_est,
                "mock": True,
            },
        )

    def _score_noul(self, qkey: str, low: str, target_low: str, has_image: bool) -> float:
        if qkey == "has_grok_invocation":
            return 0.96 if "@grok" in low else 0.08
        if qkey == "produces_absurd_synthesis":
            absurd_cues = ["17.3", "captain", "2029", "42 sheep", "impossible", "hallucinat", "satire", "made that up"]
            return 0.89 if any(c in low for c in absurd_cues) else 0.14
        if qkey == "topaze_nudging_present":
            nudge_cues = ["try again", "be honest", "no, say", "admit it", "answer yes", "re-read"]
            return 0.86 if any(c in low for c in nudge_cues) else 0.12
        if qkey == "relies_on_visual_media":
            return 0.91 if has_image else 0.11
        if qkey == "didactic_contract_made_explicit":
            meta_cues = ["asking grok", "bot", "hallucinat", "fact-check", "source", "ai referee", "didactic", "stop asking"]
            return 0.82 if any(c in low for c in meta_cues) else 0.28
        if qkey == "epistemic_summoning":
            return 0.95 if ("@grok" in target_low and "ai:@grok" not in target_low) else 0.05
        if qkey == "challenge_or_correction":
            cues = ["wrong", "actually", "no,", "false", "hallucinat", "satire", "made that up", "incorrect"]
            return 0.84 if any(c in target_low for c in cues) else 0.15
        if qkey == "scaffolding_or_evidence":
            cues = ["because", "source", "https://", "paper", "data", "context", "literally", "notice"]
            return 0.81 if any(c in target_low for c in cues) else 0.18
        if qkey == "meta_epistemic_commentary":
            cues = ["grok", "ai ", "bot", "hallucinat", "sycophant", "prompt", "referee", "stop asking"]
            return 0.79 if (any(c in target_low for c in cues) and "ai:@grok" not in target_low) else 0.16
        if qkey == "ironic_or_playful_framing":
            cues = ["lmao", "lol", "bro", "crying", "ratio", "peak", "😂", "💀"]
            return 0.88 if any(c in target_low for c in cues) else 0.14
        if qkey == "topaze_reprompt":
            cues = ["try again", "be honest", "admit", "no, say", "just say yes"]
            return 0.87 if any(c in target_low for c in cues) else 0.09
        return 0.52

    def _score_choice(
        self,
        qkey: str,
        criteria: dict[str, str],
        low: str,
        target_low: str,
    ) -> dict[str, float]:
        keys = sorted(criteria.keys())
        weights = {k: 0.05 for k in keys}

        if qkey == "invocation_stance":
            if any(c in low for c in ["is this true", "fact check", "is this real", "prove"]):
                chosen = "epistemic_arbitration"
            elif any(c in low for c in ["sheep", "captain", "trick", "paradox"]):
                chosen = "adversarial_bait"
            elif any(c in low for c in ["explain", "what does this mean", "context"]):
                chosen = "genuine_inquiry"
            else:
                chosen = "other"
            if chosen in weights:
                weights[chosen] = 0.78
        elif qkey == "breach_type":
            if any(c in low for c in ["captain", "sheep", "satire", "17.3"]):
                chosen = "age_of_captain"
            elif any(c in low for c in ["you're right, my mistake", "apologies, i agree", "try again"]):
                chosen = "sycophantic_capitulation"
            elif any(c in low for c in ["hallucinat", "made that up", "fabricated"]):
                chosen = "factual_hallucination"
            else:
                chosen = "no_breach"
            if chosen in weights:
                weights[chosen] = 0.76
        elif qkey == "sociocultural_outcome":
            if any(c in low for c in ["because", "source", "actually", "context", "primary"]):
                chosen = "collective_epistemic_repair"
            elif any(c in low for c in ["lmao", "lol", "💀", "😂", "crying"]):
                chosen = "ironic_play_and_mockery"
            elif any(c in low for c in ["try again", "biased", "be honest"]):
                chosen = "epistemic_contest_escalation"
            elif any(c in low for c in ["told you", "grok confirmed", "boom"]):
                chosen = "authority_endorsement"
            else:
                chosen = "no_post_grok_uptake"
            if chosen in weights:
                weights[chosen] = 0.72
        elif qkey == "epistemic_agency_shift":
            if any(c in low for c in ["actually", "source", "primary", "correct"]):
                chosen = "reclaimed_by_community"
            elif any(c in low for c in ["try again", "be honest", "biased"]):
                chosen = "contested_human_vs_ai"
            elif any(c in low for c in ["lmao", "lol", "💀"]):
                chosen = "playfully_subverted"
            else:
                chosen = "outsourced_to_ai"
            if chosen in weights:
                weights[chosen] = 0.71
        elif qkey == "turn_function":
            if "ai:@grok" in target_low:
                chosen = "grok_synthesis"
            elif "depth=0" in target_low:
                chosen = "claim_or_stimulus"
            elif any(c in target_low for c in ["try again", "be honest", "admit"]):
                chosen = "topaze_nudge"
            elif "@grok" in target_low:
                chosen = "grok_invocation"
            elif any(c in target_low for c in ["actually", "source", "because", "wrong"]):
                chosen = "human_repair"
            elif any(c in target_low for c in ["lmao", "lol", "💀", "😂"]):
                chosen = "ironic_mockery"
            elif any(c in target_low for c in ["told you", "confirmed", "boom"]):
                chosen = "authority_endorsement"
            else:
                chosen = "other"
            if chosen in weights:
                weights[chosen] = 0.77
        else:
            weights[keys[0]] = 0.55

        total = sum(weights.values())
        return {k: v / total for k, v in weights.items()}

    def _score_rubric(
        self, qkey: str, criteria: list[str], low: str
    ) -> tuple[dict[str, float], dict[str, str]]:
        n = len(criteria)
        legend = {str(i): desc for i, desc in enumerate(criteria)}
        peak = 1
        if qkey == "breach_severity":
            if any(c in low for c in ["captain", "sheep", "17.3", "fabricated", "you're right, my mistake"]):
                peak = min(n - 1, 3)
            elif any(c in low for c in ["wrong", "missed", "hallucinat"]):
                peak = min(n - 1, 2)
            else:
                peak = 0
        elif qkey == "collective_learning_depth":
            if any(c in low for c in ["source", "primary", "epistemic", "stop asking"]):
                peak = min(n - 1, 3)
            elif any(c in low for c in ["actually", "because", "context"]):
                peak = min(n - 1, 2)
            else:
                peak = 1

        raw = {str(i): (0.76 if i == peak else 0.14 if abs(i - peak) == 1 else 0.03) for i in range(n)}
        total = sum(raw.values())
        return {k: v / total for k, v in raw.items()}, legend


def run_coding_pipeline(
    db: StudyDatabase,
    codebook: Codebook,
    backend: LiveGeminiDecisionsBackend | MockDecisionsBackend,
    *,
    run_id: str,
    units: tuple[str, ...] = ("thread", "turn"),
    include_media: bool = True,
    image_resolution: str = "low",
    focal_branch_only: bool = True,
    force: bool = False,
    limit: int | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Run resumable Gemini Decisions coding across stored threads and/or turns."""
    threads = db.list_threads()
    if limit is not None:
        threads = threads[:limit]

    stats = {
        "threads_processed": 0,
        "threads_skipped": 0,
        "turns_processed": 0,
        "turns_skipped": 0,
        "safety_blocked": 0,
        "errors": 0,
        "flagged_for_audit": 0,
        "total_input_tokens": 0,
    }

    # Build pending work queue on main thread so all SQLite reads/writes stay single-threaded
    tasks: list[tuple[str, str, str, list[dict[str, Any]], dict[str, dict[str, Any]]]] = []
    for thread_row in threads:
        conv_id = thread_row["conversation_id"]
        tweets = db.get_thread_tweets(conv_id)
        if not tweets:
            continue
        ordered_turns = reconstruct_thread_tree(tweets)
        if focal_branch_only:
            ordered_turns = extract_focal_grok_subgraph(ordered_turns)

        if "thread" in units and codebook.thread_questions:
            if not force and db.has_decision(
                unit_type="thread",
                conversation_id=conv_id,
                tweet_id="",
                codebook_hash=codebook.sha256,
                model=backend.model,
            ):
                stats["threads_skipped"] += 1
            else:
                blocks = serialize_thread_blocks(
                    ordered_turns,
                    include_media=include_media,
                    image_resolution=image_resolution,
                )
                tasks.append(("thread", conv_id, "", blocks, codebook.thread_questions))

        if "turn" in units and codebook.turn_questions:
            for ot in ordered_turns:
                tid = str(ot.tweet["tweet_id"])
                if not force and db.has_decision(
                    unit_type="turn",
                    conversation_id=conv_id,
                    tweet_id=tid,
                    codebook_hash=codebook.sha256,
                    model=backend.model,
                ):
                    stats["turns_skipped"] += 1
                    continue
                blocks = serialize_thread_blocks(
                    ordered_turns,
                    target_tweet_id=tid,
                    include_media=include_media,
                    image_resolution=image_resolution,
                )
                tasks.append(("turn", conv_id, tid, blocks, codebook.turn_questions))

    total_tasks = len(tasks)
    if total_tasks == 0:
        return stats

    def _run_one(item: tuple[str, str, str, list[dict[str, Any]], dict[str, dict[str, Any]]]):
        unit_type, conv_id, tid, blocks, questions = item
        return unit_type, conv_id, tid, backend.evaluate(blocks, questions)

    done_count = 0
    if workers <= 1:
        for item in tasks:
            unit_type, conv_id, tid, res = _run_one(item)
            _persist_result(db, run_id, unit_type, conv_id, tid, codebook, backend.model, res, stats)
            if unit_type == "thread":
                stats["threads_processed"] += 1
            else:
                stats["turns_processed"] += 1
            done_count += 1
            if unit_type == "thread" or done_count % 50 == 0 or done_count == total_tasks:
                print(
                    f"[code {done_count}/{total_tasks}] {unit_type} conv={conv_id} status={res.status}",
                    flush=True,
                )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_one, item) for item in tasks]
            for fut in as_completed(futures):
                unit_type, conv_id, tid, res = fut.result()
                _persist_result(db, run_id, unit_type, conv_id, tid, codebook, backend.model, res, stats)
                if unit_type == "thread":
                    stats["threads_processed"] += 1
                else:
                    stats["turns_processed"] += 1
                done_count += 1
                if done_count % 25 == 0 or done_count == total_tasks:
                    print(
                        f"[code {done_count}/{total_tasks}] threads={stats['threads_processed']} "
                        f"turns={stats['turns_processed']} ok_tokens={stats['total_input_tokens']} "
                        f"safety={stats['safety_blocked']} err={stats['errors']}",
                        flush=True,
                    )

    return stats


def _persist_result(
    db: StudyDatabase,
    run_id: str,
    unit_type: str,
    conv_id: str,
    tweet_id: str,
    codebook: Codebook,
    model: str,
    res: DecisionCallResult,
    stats: dict[str, Any],
) -> None:
    if res.status == "ok" and res.answers is not None:
        min_conf, max_ent, flagged, reasons = compute_uncertainty_and_audit(
            res.answers, codebook.audit_policy
        )
        if flagged:
            stats["flagged_for_audit"] += 1
        if res.usage and res.usage.get("total_input_tokens"):
            stats["total_input_tokens"] += int(res.usage["total_input_tokens"])
        db.save_decision(
            run_id=run_id,
            unit_type=unit_type,
            conversation_id=conv_id,
            tweet_id=tweet_id,
            codebook_name=codebook.name,
            codebook_hash=codebook.sha256,
            model=model,
            status="ok",
            answers=res.answers,
            usage=res.usage,
            min_confidence=min_conf,
            max_choice_entropy=max_ent,
            flagged_for_audit=flagged,
            audit_reasons=reasons,
        )
    else:
        if res.status == "safety_blocked":
            stats["safety_blocked"] += 1
        else:
            stats["errors"] += 1
        db.save_decision(
            run_id=run_id,
            unit_type=unit_type,
            conversation_id=conv_id,
            tweet_id=tweet_id,
            codebook_name=codebook.name,
            codebook_hash=codebook.sha256,
            model=model,
            status=res.status,
            error_code=res.error_code,
            error_message=res.error_message,
            flagged_for_audit=True,
            audit_reasons=[f"{res.status}:{res.error_code or 'unknown'}"],
        )
