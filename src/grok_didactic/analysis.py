"""Validation, IRR, probability calibration, active sampling, and ENA / Markov exports."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from grok_didactic.config import Codebook
from grok_didactic.db import StudyDatabase
from grok_didactic.twitter_client import extract_focal_grok_subgraph, reconstruct_thread_tree


def hard_label_from_answer(ans: dict[str, Any], noul_threshold: float = 0.5) -> str:
    """Convert a Decisions API answer object into a discrete categorical/ordinal label."""
    atype = ans.get("type")
    if atype == "noul":
        return "yes" if float(ans.get("noul", 0.0)) >= noul_threshold else "no"
    if atype == "choice":
        return str(ans.get("choice", ""))
    if atype == "score":
        probs = ans.get("probabilities") or {}
        if probs:
            return str(max(probs.items(), key=lambda kv: (float(kv[1]), kv[0]))[0])
        return str(int(round(float(ans.get("score", 0.0)))))
    return ""


# -- Reliability & Calibration Statistics --


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float | None:
    """Compute unweighted Cohen's kappa between two aligned categorical label lists."""
    if len(labels_a) != len(labels_b) or not labels_a:
        return None
    n = len(labels_a)
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    categories = set(ca.keys()) | set(cb.keys())
    pe = sum((ca[c] / n) * (cb[c] / n) for c in categories)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def krippendorffs_alpha_nominal(reliability_matrix: list[list[str | None]]) -> float | None:
    """Compute Krippendorff's alpha (nominal metric) across >=2 coders with missing data support.

    `reliability_matrix` has shape (n_coders, n_units), where None marks uncoded entries.
    """
    if not reliability_matrix or not reliability_matrix[0]:
        return None
    n_coders = len(reliability_matrix)
    n_units = len(reliability_matrix[0])

    # Pairable units must have >= 2 non-null annotations
    unit_values: list[list[str]] = []
    all_values: list[str] = []
    for u in range(n_units):
        vals = [
            reliability_matrix[c][u]
            for c in range(n_coders)
            if reliability_matrix[c][u] is not None
        ]
        if len(vals) >= 2:
            unit_values.append(vals)
            all_values.extend(vals)

    total_n = len(all_values)
    if total_n < 2:
        return None

    # Observed disagreement Do
    do_num = 0.0
    for vals in unit_values:
        m = len(vals)
        disagreements = 0
        for i in range(m):
            for j in range(m):
                if i != j and vals[i] != vals[j]:
                    disagreements += 1
        do_num += disagreements / (m - 1)
    do = do_num / total_n

    # Expected disagreement De
    counts = Counter(all_values)
    de_num = sum(c * (total_n - c) for c in counts.values())
    de = de_num / (total_n * (total_n - 1))

    if de < 1e-12:
        return 1.0 if do < 1e-12 else 0.0
    return 1.0 - (do / de)


def binary_brier_and_ece(
    probs: list[float],
    y_true: list[int],
    *,
    n_bins: int = 10,
) -> dict[str, float | None]:
    """Compute Brier score and Expected Calibration Error (ECE) for binary probabilities."""
    if not probs or len(probs) != len(y_true):
        return {"brier_score": None, "ece": None}
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y_true, dtype=float)
    brier = float(np.mean((p - y) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return {"brier_score": round(brier, 4), "ece": round(float(ece), 4)}


# -- Blind Human Audit Sampling & IRR Evaluation --


def export_human_audit_sheet(
    db: StudyDatabase,
    codebook: Codebook,
    output_csv: str | Path,
    *,
    unit_type: str = "thread",
    sample_size: int = 40,
    uncertain_fraction: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Export a BLIND coding spreadsheet combining uncertainty-sampled & random baseline units.

    Model predictions are intentionally omitted from the CSV so human coders can rate
    independently for valid IRR and calibration benchmarking.
    """
    decisions = db.get_decisions(unit_type=unit_type, codebook_hash=codebook.sha256, status="ok")
    if not decisions:
        decisions = db.get_decisions(unit_type=unit_type, status="ok")
    if not decisions:
        raise ValueError(f"No coded {unit_type} decisions found in database to sample.")

    rng = random.Random(seed)
    n_target = min(sample_size, len(decisions))
    n_uncertain = min(int(round(n_target * uncertain_fraction)), n_target)

    # Sort by lowest confidence / highest entropy first for active qualitative sampling
    by_uncertainty = sorted(
        decisions,
        key=lambda d: (
            0 if d.get("flagged_for_audit") else 1,
            float(d.get("min_confidence") if d.get("min_confidence") is not None else 1.0),
            -float(d.get("max_choice_entropy") or 0.0),
        ),
    )

    selected: list[tuple[dict[str, Any], str]] = []
    seen_keys: set[tuple[str, str]] = set()
    for d in by_uncertainty[:n_uncertain]:
        key = (d["conversation_id"], d["tweet_id"])
        selected.append((d, "active_uncertainty_or_breach"))
        seen_keys.add(key)

    remaining = [d for d in decisions if (d["conversation_id"], d["tweet_id"]) not in seen_keys]
    rng.shuffle(remaining)
    for d in remaining[: max(0, n_target - len(selected))]:
        selected.append((d, "stratified_random_baseline"))

    # Shuffle final sheet order so coders cannot infer which items were flagged
    rng.shuffle(selected)

    questions = codebook.questions_for_unit(unit_type)
    q_keys = list(questions.keys())
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "unit_type",
        "conversation_id",
        "tweet_id",
        "stratum",
        "sampling_bucket_blind_id",
        "thread_transcript",
        "coder_id",
        *[f"human_{k}" for k in q_keys],
        "qualitative_notes",
    ]

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, (d, bucket) in enumerate(selected, start=1):
            tweets = db.get_thread_tweets(d["conversation_id"])
            ordered = extract_focal_grok_subgraph(reconstruct_thread_tree(tweets))
            transcript = "\n".join(
                f"[{ot.turn_index} | {'@grok' if ot.tweet['is_grok'] else '@' + ot.tweet['author_username']} | {ot.phase}] "
                f"{ot.tweet['text']}"
                for ot in ordered
            )
            row: dict[str, Any] = {
                "unit_type": unit_type,
                "conversation_id": d["conversation_id"],
                "tweet_id": d["tweet_id"],
                "stratum": d["stratum"],
                "sampling_bucket_blind_id": f"ITEM-{idx:04d}",
                "thread_transcript": transcript,
                "coder_id": "",
                "qualitative_notes": "",
            }
            for k in q_keys:
                row[f"human_{k}"] = ""
            writer.writerow(row)

    # Save a private key mapping (for the study lead only) alongside the blind sheet
    key_path = out_path.with_suffix(".key.json")
    key_path.write_text(
        json.dumps(
            [
                {
                    "item_id": f"ITEM-{idx:04d}",
                    "conversation_id": d["conversation_id"],
                    "tweet_id": d["tweet_id"],
                    "sampling_bucket": bucket,
                    "audit_reasons": d["audit_reasons"],
                }
                for idx, (d, bucket) in enumerate(selected, start=1)
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "audit_csv": str(out_path),
        "sampling_key_json": str(key_path),
        "total_sampled": len(selected),
        "uncertain_or_priority": n_uncertain,
        "random_baseline": len(selected) - n_uncertain,
    }


def import_human_coding_csv(db: StudyDatabase, csv_path: str | Path) -> int:
    """Import completed human coding CSV (from export_human_audit_sheet) into SQLite."""
    rows_to_insert: list[dict[str, Any]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            coder_id = (row.get("coder_id") or "").strip()
            if not coder_id:
                continue
            unit_type = (row.get("unit_type") or "thread").strip()
            conv_id = str(row["conversation_id"]).strip()
            tweet_id = str(row.get("tweet_id") or "").strip()
            notes = str(row.get("qualitative_notes") or "").strip()
            for col, val in row.items():
                if col.startswith("human_") and val is not None and str(val).strip() != "":
                    rows_to_insert.append(
                        {
                            "unit_type": unit_type,
                            "conversation_id": conv_id,
                            "tweet_id": tweet_id,
                            "coder_id": coder_id,
                            "question_key": col[len("human_") :],
                            "label": str(val).strip().lower(),
                            "notes": notes,
                        }
                    )
    return db.upsert_human_annotations(rows_to_insert)


def evaluate_irr_and_calibration(
    db: StudyDatabase,
    codebook: Codebook,
    *,
    unit_type: str = "thread",
    noul_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate human-human IRR, model-human IRR, and Decisions API probability calibration."""
    decisions = db.get_decisions(unit_type=unit_type, codebook_hash=codebook.sha256, status="ok")
    if not decisions:
        decisions = db.get_decisions(unit_type=unit_type, status="ok")
    dec_by_unit = {(d["conversation_id"], d["tweet_id"]): d for d in decisions}

    annots = db.get_human_annotations(unit_type=unit_type)
    by_q: dict[str, dict[tuple[str, str], dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
    for a in annots:
        by_q[a["question_key"]][(a["conversation_id"], a["tweet_id"])][a["coder_id"]] = a["label"]

    questions = codebook.questions_for_unit(unit_type)
    report: dict[str, Any] = {"unit_type": unit_type, "questions": {}}

    for qkey, spec in questions.items():
        unit_map = by_q.get(qkey, {})
        if not unit_map:
            continue

        coders = sorted({c for cmap in unit_map.values() for c in cmap.keys()})
        units = sorted(unit_map.keys())

        # Human-human Krippendorff's alpha
        hh_alpha = None
        if len(coders) >= 2:
            mat = [[unit_map[u].get(c) for u in units] for c in coders]
            hh_alpha = krippendorffs_alpha_nominal(mat)

        # Majority-vote human consensus vs Gemini Decisions
        human_labels: list[str] = []
        model_labels: list[str] = []
        binary_probs: list[float] = []
        binary_true: list[int] = []

        for u in units:
            dec = dec_by_unit.get(u)
            if not dec or qkey not in dec["answers"]:
                continue
            votes = Counter(unit_map[u].values())
            top_label, _ = votes.most_common(1)[0]
            ans = dec["answers"][qkey]
            m_label = hard_label_from_answer(ans, noul_threshold=noul_threshold).lower()

            human_labels.append(top_label.lower())
            model_labels.append(m_label)

            if spec["type"] == "noul" and top_label.lower() in {"yes", "no", "1", "0", "true", "false"}:
                y_val = 1 if top_label.lower() in {"yes", "1", "true"} else 0
                binary_probs.append(float(ans.get("noul", 0.5)))
                binary_true.append(y_val)

        exact_acc = (
            sum(1 for h, m in zip(human_labels, model_labels) if h == m) / len(human_labels)
            if human_labels
            else None
        )
        mh_kappa = cohens_kappa(human_labels, model_labels)
        mh_alpha = (
            krippendorffs_alpha_nominal([human_labels, model_labels])
            if len(human_labels) >= 2
            else None
        )
        calib = binary_brier_and_ece(binary_probs, binary_true) if binary_probs else {}

        report["questions"][qkey] = {
            "question_type": spec["type"],
            "n_units_compared": len(human_labels),
            "human_coders": coders,
            "human_human_krippendorff_alpha": round(hh_alpha, 4) if hh_alpha is not None else None,
            "model_human_accuracy": round(exact_acc, 4) if exact_acc is not None else None,
            "model_human_cohens_kappa": round(mh_kappa, 4) if mh_kappa is not None else None,
            "model_human_krippendorff_alpha": round(mh_alpha, 4) if mh_alpha is not None else None,
            **calib,
        }

    return report


# -- Quantitative Ethnography (ENA), Markov Transitions & Summary Exports --


def export_study_artifacts(
    db: StudyDatabase,
    codebook: Codebook,
    out_dir: str | Path,
    *,
    noul_threshold: float = 0.5,
    model_filter: str | None = None,
) -> dict[str, Any]:
    """Export publication-ready CSVs for thread regression, ENA, Markov transitions, and summary JSON."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    thread_decs = db.get_decisions(unit_type="thread", codebook_hash=codebook.sha256, status="ok")
    if not thread_decs:
        thread_decs = db.get_decisions(unit_type="thread", status="ok")
    if model_filter:
        thread_decs = [d for d in thread_decs if d["model"] == model_filter]

    turn_decs = db.get_decisions(unit_type="turn", codebook_hash=codebook.sha256, status="ok")
    if not turn_decs:
        turn_decs = db.get_decisions(unit_type="turn", status="ok")
    if model_filter:
        turn_decs = [d for d in turn_decs if d["model"] == model_filter]

    # 1. Thread-level wide table
    thread_csv = out / "threads_coded.csv"
    t_qkeys = list(codebook.thread_questions.keys())
    thread_breach_lookup: dict[str, str] = {}

    thread_fields = [
        "conversation_id",
        "stratum",
        "epoch",
        "domain",
        "sampling_mode",
        "turn_count",
        "grok_turn_count",
        "has_media",
        "model",
        "min_confidence",
        "max_choice_entropy",
        "flagged_for_audit",
    ]
    for qk in t_qkeys:
        qtype = codebook.thread_questions[qk]["type"]
        thread_fields.append(f"{qk}_label")
        if qtype == "noul":
            thread_fields.append(f"{qk}_prob")
        elif qtype == "score":
            thread_fields.append(f"{qk}_expected_score")
        thread_fields.append(f"{qk}_confidence")

    outcome_by_breach: dict[str, Counter[str]] = defaultdict(Counter)
    agency_by_breach: dict[str, Counter[str]] = defaultdict(Counter)
    stratum_counts: Counter[str] = Counter()
    total_tokens = 0

    with thread_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=thread_fields)
        writer.writeheader()
        for d in thread_decs:
            ans_map = d["answers"]
            stratum_counts[d["stratum"]] += 1
            total_tokens += int((d.get("usage") or {}).get("total_input_tokens") or 0)

            is_breach = (
                hard_label_from_answer(ans_map.get("produces_absurd_synthesis", {}), noul_threshold) == "yes"
                or hard_label_from_answer(ans_map.get("breach_type", {}), noul_threshold) not in {"no_breach", ""}
            )
            breach_group = "breach" if is_breach else "intact"
            thread_breach_lookup[d["conversation_id"]] = breach_group

            if "sociocultural_outcome" in ans_map:
                outcome_by_breach[breach_group][hard_label_from_answer(ans_map["sociocultural_outcome"])] += 1
            if "epistemic_agency_shift" in ans_map:
                agency_by_breach[breach_group][hard_label_from_answer(ans_map["epistemic_agency_shift"])] += 1

            tmeta = d.get("thread_metadata") or {}
            row: dict[str, Any] = {
                "conversation_id": d["conversation_id"],
                "stratum": d["stratum"],
                "epoch": tmeta.get("epoch", "2026-11"),
                "domain": tmeta.get("domain", d["stratum"]),
                "sampling_mode": tmeta.get("sampling_mode", "wave1_wave2"),
                "turn_count": d["turn_count"],
                "grok_turn_count": d["grok_turn_count"],
                "has_media": d["has_media"],
                "model": d["model"],
                "min_confidence": d["min_confidence"],
                "max_choice_entropy": d["max_choice_entropy"],
                "flagged_for_audit": int(d["flagged_for_audit"]),
            }
            for qk in t_qkeys:
                a = ans_map.get(qk, {})
                qtype = codebook.thread_questions[qk]["type"]
                row[f"{qk}_label"] = hard_label_from_answer(a, noul_threshold)
                if qtype == "noul":
                    row[f"{qk}_prob"] = a.get("noul")
                elif qtype == "score":
                    row[f"{qk}_expected_score"] = a.get("score")
                row[f"{qk}_confidence"] = a.get("confidence")
            writer.writerow(row)

    # 2. Turn-level ENA table + Markov transitions
    ena_csv = out / "turns_ena.csv"
    trans_csv = out / "phase_transitions.csv"
    turn_qkeys = list(codebook.turn_questions.keys())

    turn_dec_lookup = {(d["conversation_id"], d["tweet_id"]): d for d in turn_decs}
    for d in turn_decs:
        total_tokens += int((d.get("usage") or {}).get("total_input_tokens") or 0)

    ena_fields = [
        "conversation_id",
        "stratum",
        "breach_group",
        "turn_index",
        "tweet_id",
        "parent_tweet_id",
        "depth",
        "phase",
        "speaker_role",
        "author_username",
        "text",
    ]
    for qk in turn_qkeys:
        qtype = codebook.turn_questions[qk]["type"]
        if qtype == "noul":
            ena_fields.extend([qk, f"{qk}_prob"])
        else:
            ena_fields.extend([qk, f"{qk}_confidence"])

    transition_counts: dict[tuple[str, str, str], int] = Counter()

    with ena_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ena_fields)
        writer.writeheader()

        for thread_row in db.list_threads():
            conv_id = thread_row["conversation_id"]
            tweets = db.get_thread_tweets(conv_id)
            ordered = extract_focal_grok_subgraph(reconstruct_thread_tree(tweets))
            breach_group = thread_breach_lookup.get(conv_id, "unknown")

            prev_move: str | None = None
            for ot in ordered:
                tid = str(ot.tweet["tweet_id"])
                tdec = turn_dec_lookup.get((conv_id, tid))
                ans_map = tdec["answers"] if tdec else {}

                row = {
                    "conversation_id": conv_id,
                    "stratum": thread_row["stratum"],
                    "breach_group": breach_group,
                    "turn_index": ot.turn_index,
                    "tweet_id": tid,
                    "parent_tweet_id": ot.tweet.get("parent_tweet_id") or "",
                    "depth": ot.depth,
                    "phase": ot.phase,
                    "speaker_role": "grok" if ot.tweet["is_grok"] else "human",
                    "author_username": ot.tweet["author_username"],
                    "text": ot.tweet["text"],
                }
                for qk in turn_qkeys:
                    a = ans_map.get(qk, {})
                    qtype = codebook.turn_questions[qk]["type"]
                    if qtype == "noul":
                        row[qk] = 1 if hard_label_from_answer(a, noul_threshold) == "yes" else 0
                        row[f"{qk}_prob"] = a.get("noul")
                    else:
                        row[qk] = hard_label_from_answer(a, noul_threshold)
                        row[f"{qk}_confidence"] = a.get("confidence")
                writer.writerow(row)

                cur_move = row.get("turn_function") or ""
                if prev_move and cur_move:
                    transition_counts[(breach_group, prev_move, cur_move)] += 1
                if cur_move:
                    prev_move = cur_move

    # Normalize transition probabilities per (breach_group, from_move)
    outgoing_totals: Counter[tuple[str, str]] = Counter()
    for (bg, src, _dst), cnt in transition_counts.items():
        outgoing_totals[(bg, src)] += cnt

    with trans_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["breach_group", "from_move", "to_move", "count", "transition_prob"],
        )
        writer.writeheader()
        for (bg, src, dst), cnt in sorted(transition_counts.items()):
            prob = cnt / outgoing_totals[(bg, src)] if outgoing_totals[(bg, src)] else 0.0
            writer.writerow(
                {
                    "breach_group": bg,
                    "from_move": src,
                    "to_move": dst,
                    "count": cnt,
                    "transition_prob": round(prob, 4),
                }
            )

    summary = {
        "codebook_name": codebook.name,
        "codebook_version": codebook.version,
        "codebook_sha256": codebook.sha256,
        "threads_coded": len(thread_decs),
        "turns_coded": len(turn_decs),
        "threads_by_stratum": dict(stratum_counts),
        "sociocultural_outcome_by_breach": {k: dict(v) for k, v in outcome_by_breach.items()},
        "epistemic_agency_shift_by_breach": {k: dict(v) for k, v in agency_by_breach.items()},
        "total_input_tokens": total_tokens,
        "estimated_paid_cost_usd": round((total_tokens / 1_000_000) * 0.10, 6),
        "artifacts": {
            "threads_coded_csv": str(thread_csv),
            "turns_ena_csv": str(ena_csv),
            "phase_transitions_csv": str(trans_csv),
        },
    }
    summary_path = out / "study_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["artifacts"]["study_summary_json"] = str(summary_path)
    return summary
