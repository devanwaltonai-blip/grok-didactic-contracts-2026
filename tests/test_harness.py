"""End-to-end and unit test suite for the grok-didactic study harness."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from grok_didactic.analysis import (
    binary_brier_and_ece,
    cohens_kappa,
    evaluate_irr_and_calibration,
    export_human_audit_sheet,
    export_study_artifacts,
    import_human_coding_csv,
    krippendorffs_alpha_nominal,
)
from grok_didactic.config import load_codebook, load_sampling_plan, validate_questions_map
from grok_didactic.db import StudyDatabase
from grok_didactic.decisions_coder import (
    LiveGeminiDecisionsBackend,
    MockDecisionsBackend,
    compute_uncertainty_and_audit,
    normalized_entropy,
    run_coding_pipeline,
    serialize_thread_blocks,
)
from grok_didactic.twitter_client import (
    build_matured_query,
    normalize_tweet,
    reconstruct_thread_tree,
)

ROOT = Path(__file__).resolve().parents[1]
CODEBOOK_PATH = ROOT / "codebooks" / "didactic_contract_v2.yaml"
CODEBOOK_V1_PATH = ROOT / "codebooks" / "didactic_contract_v1.yaml"
PLAN_PATH = ROOT / "config" / "sampling_queries.yaml"
FIXTURES_PATH = ROOT / "tests" / "fixtures" / "sample_threads.json"


def test_codebook_and_sampling_plan_validate() -> None:
    cb, warnings = load_codebook(CODEBOOK_PATH)
    assert cb.name == "didactic_contract_v2"
    assert cb.model == "gemini-decision-1"
    assert warnings == []
    assert "grok_responded" in cb.thread_questions
    assert "arbiter_authority_management" in cb.thread_questions
    assert "produces_absurd_synthesis" in cb.thread_questions
    assert "epistemic_agency_shift" in cb.thread_questions
    assert "didactic_contract_made_explicit" in cb.thread_questions
    assert "transactive_challenge" in cb.turn_questions
    assert "crowd_corroboration" in cb.turn_questions
    assert "turn_function" in cb.turn_questions

    cb_v1, warnings_v1 = load_codebook(CODEBOOK_V1_PATH)
    assert cb_v1.name == "didactic_contract_v1"
    assert warnings_v1 == []

    plan = load_sampling_plan(PLAN_PATH)
    assert len(plan.strata) == 4
    assert plan.require_grok_reply is True
    assert plan.min_age_days >= 2
    assert any(s.name == "grok_replies_baseline" for s in plan.strata)
    assert "until:" in build_matured_query("from:grok lang:en", 2)


def test_disconnected_post_grok_phase_fallback() -> None:
    tweets = [
        normalize_tweet(
            {
                "id": "10",
                "conversationId": "10",
                "createdAt": "2026-11-10T10:00:00Z",
                "author": {"userName": "alice"},
                "text": "@grok is down",
            }
        ),
        normalize_tweet(
            {
                "id": "11",
                "conversationId": "10",
                "inReplyToId": "10",
                "createdAt": "2026-11-10T10:01:00Z",
                "author": {"userName": "grok"},
                "text": "All systems operational!",
            }
        ),
        normalize_tweet(
            {
                "id": "12",
                "conversationId": "10",
                "inReplyToId": "999999",
                "inReplyToUsername": "grok",
                "createdAt": "2026-11-10T10:03:00Z",
                "author": {"userName": "bob"},
                "text": "Definitely down in Victoria BC.",
            }
        ),
    ]
    ordered = reconstruct_thread_tree(tweets)
    phases = {ot.tweet["tweet_id"]: ot.phase for ot in ordered}
    assert phases == {"10": "pre_grok", "11": "grok_turn", "12": "post_grok"}


def test_codebook_validator_catches_invalid_decisions_api_rules() -> None:
    with pytest.raises(ValueError, match="question key"):
        validate_questions_map({"bad key!": {"type": "noul", "instructions": "Test?"}}, "t")

    with pytest.raises(ValueError, match="2..255"):
        validate_questions_map(
            {"q": {"type": "choice", "instructions": "Pick", "criteria": {"only_one": "desc"}}},
            "t",
        )

    warnings = validate_questions_map(
        {
            "q": {
                "type": "choice",
                "instructions": "Pick",
                "criteria": {"alpha": "A", "none_of_the_above": "Other"},
            }
        },
        "t",
    )
    assert len(warnings) == 1
    assert "alphabetically" in warnings[0]


def test_thread_tree_reconstruction_and_multimodal_serialization() -> None:
    raw_threads = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    viz_thread = raw_threads[2]
    tweets = [normalize_tweet(t, fallback_conversation_id=viz_thread["conversation_id"]) for t in viz_thread["tweets"]]
    ordered = reconstruct_thread_tree(tweets)

    assert [ot.phase for ot in ordered] == ["pre_grok", "pre_grok", "grok_turn", "post_grok"]
    assert ordered[0].depth == 0
    assert ordered[2].tweet["is_grok"] is True
    assert ordered[3].ancestor_ids == [
        "1900000000000000300",
        "1900000000000000301",
        "1900000000000000302",
    ]

    blocks = serialize_thread_blocks(
        ordered,
        target_tweet_id="1900000000000000302",
        include_media=True,
        image_resolution="low",
    )
    assert blocks[0]["type"] == "text"
    assert "TARGET_TURN" in blocks[0]["text"]
    image_blocks = [b for b in blocks if b["type"] == "image"]
    assert len(image_blocks) == 1
    assert image_blocks[0]["mime_type"] == "image/png"
    assert image_blocks[0]["resolution"] == "low"


def test_live_backend_image_safety_fallback() -> None:
    """Verify that an image_safety error gracefully retries with text-only blocks."""
    calls: list[list[dict]] = []

    class FakeDecisions:
        def create(self, *, model: str, input: list[dict], questions: dict):
            calls.append(input)
            if any(b.get("type") == "image" for b in input):
                raise RuntimeError("400 Bad Request: image_safety violation")
            return SimpleNamespace(
                answers={"q": SimpleNamespace(type="noul", noul=0.91, confidence=0.91)},
                usage=SimpleNamespace(total_input_tokens=120, total_output_tokens=0, total_tokens=120),
            )

    backend = LiveGeminiDecisionsBackend.__new__(LiveGeminiDecisionsBackend)
    backend.model = "gemini-decision-1"
    backend.max_retries = 1
    backend.client = SimpleNamespace(decisions=FakeDecisions())

    res = backend.evaluate(
        [
            {"type": "text", "text": "Sample thread"},
            {"type": "image", "uri": "https://example.org/x.jpg", "mime_type": "image/jpeg", "resolution": "low"},
        ],
        {"q": {"type": "noul", "instructions": "Test?"}},
    )
    assert res.status == "ok"
    assert len(calls) == 2
    assert res.usage is not None and res.usage.get("image_safety_fallback") is True
    assert res.answers is not None and res.answers["q"]["noul"] == 0.91


def test_irr_and_calibration_math() -> None:
    assert cohens_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == pytest.approx(1.0)
    assert krippendorffs_alpha_nominal([["a", "b", "a", None], ["a", "b", "a", "b"]]) == pytest.approx(1.0)
    cal = binary_brier_and_ece([0.9, 0.1, 0.8, 0.2], [1, 0, 1, 0])
    assert cal["brier_score"] == pytest.approx(0.025, abs=1e-4)
    assert cal["ece"] is not None and cal["ece"] <= 0.2
    assert normalized_entropy({"a": 0.5, "b": 0.5}) == pytest.approx(1.0)


def test_end_to_end_pipeline_audit_irr_and_exports(tmp_path: Path) -> None:
    cb, _ = load_codebook(CODEBOOK_PATH)
    raw_threads = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    db_path = tmp_path / "study.sqlite"
    export_dir = tmp_path / "exports"

    with StudyDatabase(db_path) as db:
        for item in raw_threads:
            conv_id = str(item["conversation_id"])
            tweets = [normalize_tweet(t, fallback_conversation_id=conv_id) for t in item["tweets"]]
            ordered = reconstruct_thread_tree(tweets)
            db.upsert_thread(
                conversation_id=conv_id,
                stratum=item["stratum"],
                seed_tweet_id=ordered[0].tweet["tweet_id"],
                root_tweet_id=ordered[0].tweet["tweet_id"],
                tweets=[ot.tweet for ot in ordered],
            )

        backend = MockDecisionsBackend()
        db.start_run("run-1", "code", codebook_name=cb.name, codebook_hash=cb.sha256, model=backend.model, mode="mock")
        stats = run_coding_pipeline(db, cb, backend, run_id="run-1", units=("thread", "turn"))
        assert stats["threads_processed"] == 4
        assert stats["turns_processed"] == 19
        assert stats["errors"] == 0

        # Second run without force should skip all cached units
        stats2 = run_coding_pipeline(db, cb, backend, run_id="run-1", units=("thread", "turn"))
        assert stats2["threads_skipped"] == 4
        assert stats2["turns_skipped"] == 19

        # Blind human audit sheet export
        audit_csv = export_dir / "blind_audit.csv"
        audit_info = export_human_audit_sheet(db, cb, audit_csv, sample_size=4)
        assert audit_info["total_sampled"] == 4
        assert audit_csv.exists()

        # Simulate two blind human coders filling out the sheet
        filled_csv = export_dir / "human_coded.csv"
        with audit_csv.open("r", encoding="utf-8", newline="") as fin:
            rows = list(csv.DictReader(fin))
            fieldnames = list(rows[0].keys())

        with filled_csv.open("w", encoding="utf-8", newline="") as fout:
            writer = csv.DictWriter(fout, fieldnames=fieldnames)
            writer.writeheader()
            for coder in ("coder_A", "coder_B"):
                for r in rows:
                    copy_r = dict(r)
                    copy_r["coder_id"] = coder
                    conv = r["conversation_id"]
                    copy_r["human_produces_absurd_synthesis"] = (
                        "yes" if conv in {"1900000000000000100", "1900000000000000400"} else "no"
                    )
                    copy_r["human_topaze_nudging_present"] = (
                        "yes" if conv == "1900000000000000200" else "no"
                    )
                    writer.writerow(copy_r)

        imported = import_human_coding_csv(db, filled_csv)
        assert imported == 16
        irr = evaluate_irr_and_calibration(db, cb, unit_type="thread")
        assert irr["questions"]["produces_absurd_synthesis"]["human_human_krippendorff_alpha"] == 1.0
        assert irr["questions"]["produces_absurd_synthesis"]["model_human_cohens_kappa"] == 1.0
        assert irr["questions"]["produces_absurd_synthesis"]["brier_score"] < 0.05

        # Export ENA, thread CSV, transitions, and summary JSON
        summary = export_study_artifacts(db, cb, export_dir)
        assert summary["threads_coded"] == 4
        assert summary["turns_coded"] == 19
        assert Path(summary["artifacts"]["threads_coded_csv"]).exists()
        assert Path(summary["artifacts"]["turns_ena_csv"]).exists()
        assert Path(summary["artifacts"]["phase_transitions_csv"]).exists()
        assert Path(summary["artifacts"]["study_summary_json"]).exists()


def test_cross_vendor_decision_backends_normalize_schemas() -> None:
    from grok_didactic.multi_model import (
        OpenAIDecisionsBackend,
        TypeSafeJevBackend,
        _normalize_external_decision_answers,
        build_judge_backend,
    )

    cb, _ = load_codebook(CODEBOOK_PATH)
    # Test routing
    assert isinstance(build_judge_backend("gpt-6-luna", openai_api_key="sk-test"), OpenAIDecisionsBackend)
    assert isinstance(build_judge_backend("jev-latest", typesafe_api_key="ts-test"), TypeSafeJevBackend)

    # Test normalization from OpenAI / TypeSafe Jev response shapes
    raw = {
        "produces_absurd_synthesis": {"type": "noul", "noul": 0.87},
        "breach_type": {
            "type": "choice",
            "choice": "age_of_captain",
            "confidence": 0.82,
            "probabilities": {"age_of_captain": 0.82, "no_breach": 0.18},
        },
        "breach_severity": {
            "type": "score",
            "score": 2.4,
            "confidence": 0.71,
            "probabilities": {"0": 0.05, "1": 0.10, "2": 0.71, "3": 0.14},
        },
    }
    norm = _normalize_external_decision_answers(
        raw,
        {k: cb.thread_questions[k] for k in raw},
    )
    assert norm["produces_absurd_synthesis"]["confidence"] == pytest.approx(0.87)
    assert norm["breach_type"]["choice"] == "age_of_captain"
    assert norm["breach_severity"]["score"] == pytest.approx(2.4)
    assert "0" in norm["breach_severity"]["legend"]

    # Validate Wave 3 full-year 2026 sampling matrix loads cleanly
    plan_fy = load_sampling_plan(ROOT / "config" / "sampling_full_year_2026.yaml")
    assert len(plan_fy.strata) == 50
    assert sum(s.target_threads for s in plan_fy.strata) == 1230
