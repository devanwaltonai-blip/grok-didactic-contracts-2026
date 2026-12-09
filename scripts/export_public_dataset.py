"""Export a clean, ethically de-identified public research dataset release into `dataset/`.

Follows standard X/Twitter academic data-sharing norms:
- Thread-level coded annotations (`threads_3vendor_ensemble.csv`, N = 1,627): retains
  conversation_id, sampling metadata, and all 3 vendors' calibrated predictions + ensemble
  labels (no raw tweet text, no user handles).
- Turn-level ENA/Markov annotations (`turns_ena_200threads_deidentified.csv`, N = 2,459 turns):
  replaces non-@grok handles with salted/hashed pseudonymous IDs (`user_<8hex>`), strips raw
  tweet text, and retains all 7 ENA binary codes, probabilities, and 8-way turn_function.
- Dehydrated corpus manifest (`corpus_manifest_tweet_ids.csv`, N = 33,564 tweets across 1,743
  threads): tweet_id, conversation_id, parent_tweet_id, stratum, domain, epoch, is_grok,
  has_media, created_at — enables external re-hydration via X API / twitterapi.io.
- Reliability, calibration, statistical, and ENA/Markov JSON summaries.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EXPORTS = DATA_DIR / "exports"
OUT = ROOT / "dataset"
OUT.mkdir(parents=True, exist_ok=True)


def hash_user(username: str, is_grok: bool) -> str:
    if is_grok or (username or "").strip().lower() == "grok":
        return "@grok"
    digest = hashlib.sha256(f"grok-didactic-2026::{username.strip().lower()}".encode("utf-8")).hexdigest()[:10]
    return f"user_{digest}"


def main() -> None:
    # 1. Thread-level 3-vendor ensemble CSV (already handle-free & text-free — verify columns!)
    src_threads = EXPORTS / "ensemble_3vendor_threads.csv"
    dst_threads = OUT / "threads_3vendor_ensemble.csv"
    with open(src_threads, encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        cols = [c for c in (reader.fieldnames or []) if c not in ("author_username", "text", "raw_json")]
        rows_threads = list(reader)
    with open(dst_threads, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=cols)
        writer.writeheader()
        for r in rows_threads:
            writer.writerow({k: r[k] for k in cols})
    print(f"Wrote {dst_threads.name}: {len(rows_threads)} rows, {len(cols)} cols")

    # 2. De-identified turn-level ENA/Markov CSV (strip raw text & hash author handles)
    src_turns = EXPORTS / "turns_ena_200threads.csv"
    dst_turns = OUT / "turns_ena_200threads_deidentified.csv"
    with open(src_turns, encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        in_cols = reader.fieldnames or []
        out_cols = []
        for c in in_cols:
            if c == "text":
                continue
            elif c == "author_username":
                out_cols.append("author_anon_id")
            else:
                out_cols.append(c)
        turn_rows = list(reader)
    with open(dst_turns, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=out_cols)
        writer.writeheader()
        for r in turn_rows:
            is_g = r.get("speaker_role") == "grok"
            out_r = {}
            for c in in_cols:
                if c == "text":
                    continue
                elif c == "author_username":
                    out_r["author_anon_id"] = hash_user(r.get("author_username", ""), is_g)
                else:
                    out_r[c] = r[c]
            writer.writerow(out_r)
    print(f"Wrote {dst_turns.name}: {len(turn_rows)} rows, {len(out_cols)} cols")

    # 3. Dehydrated corpus manifest (33,564 tweets across 1,743 threads — IDs + structural metadata only)
    conn = sqlite3.connect(DATA_DIR / "study.sqlite")
    st_to_meta = {r["stratum"]: (r["domain"], r["epoch"]) for r in rows_threads}

    def infer_domain(st: str) -> str:
        if st in st_to_meta:
            return st_to_meta[st][0]
        for k in [
            "unfiltered_baseline",
            "cross_domain_pushback",
            "satire_memes_absurdity",
            "health_medicine",
            "stem_science",
            "sports_entertainment_pop",
            "history_law_culture",
            "tech_ai_economics",
            "explanation_and_sensemaking",
            "public_arbitration_factcheck",
        ]:
            if k in (st or ""):
                return k
        return st or "unknown"

    dst_manifest = OUT / "corpus_manifest_tweet_ids.csv"
    manifest_cols = [
        "tweet_id",
        "conversation_id",
        "parent_tweet_id",
        "stratum",
        "domain",
        "created_at",
        "is_grok",
        "has_media",
        "author_anon_id",
    ]
    cur = conn.execute(
        """
        SELECT tw.tweet_id, tw.conversation_id, tw.parent_tweet_id, th.stratum,
               tw.created_at, tw.is_grok, tw.media_json, tw.author_username
        FROM tweets tw
        JOIN threads th ON tw.conversation_id = th.conversation_id
        ORDER BY tw.conversation_id, tw.tweet_id
        """
    )
    m_count = 0
    with open(dst_manifest, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=manifest_cols)
        writer.writeheader()
        for tid, cid, pid, st, cat, is_g, mjson, uname in cur:
            has_m = 1 if (mjson and mjson not in ("[]", "null", "")) else 0
            writer.writerow(
                {
                    "tweet_id": tid,
                    "conversation_id": cid,
                    "parent_tweet_id": pid or "",
                    "stratum": st or "",
                    "domain": infer_domain(st or ""),
                    "created_at": cat or "",
                    "is_grok": int(bool(is_g)),
                    "has_media": has_m,
                    "author_anon_id": hash_user(uname or "", bool(is_g)),
                }
            )
            m_count += 1
    conn.close()
    print(f"Wrote {dst_manifest.name}: {m_count} tweet IDs")

    # 4. Copy clean JSON benchmark & statistical reports
    json_copies = [
        ("cross_model_reliability_8models.json", "benchmark_8models_panel_n99.json"),
        ("system_one_trio_full_corpus.json", "system_one_trio_calibration_N1627.json"),
        ("full_study_statistical_report.json", "statistical_report_full_study.json"),
        ("ena_markov_report.json", "ena_markov_report.json"),
    ]
    for src_name, dst_name in json_copies:
        shutil.copy2(EXPORTS / src_name, OUT / dst_name)
        print(f"Copied {dst_name}")

    # 5. Export compact web-ready JSON payload for the GitHub Pages interactive explorer
    # (30 balanced anonymized thread rows + domain stats + calibration + ENA stats)
    web_dir = ROOT / "docs" / "data"
    web_dir.mkdir(parents=True, exist_ok=True)
    sample_rows = []
    seen_dom = {}
    for r in rows_threads:
        d = r["domain"]
        seen_dom[d] = seen_dom.get(d, 0) + 1
        if seen_dom[d] <= 4:
            sample_rows.append(
                {
                    "conversation_id": r["conversation_id"],
                    "domain": d,
                    "epoch": r["epoch"],
                    "turns": int(r["turn_count"]),
                    "media": r["has_media"] in ("1", "True", "true"),
                    "stance": r["invocation_stance_ens"],
                    "breach": r["is_breach_ens"] == "1",
                    "breach_type": r["breach_type_ens"],
                    "severity": int(r["breach_severity_ens"]),
                    "topaze": r["topaze_nudging_present_ens"] == "yes",
                    "authority": r["arbiter_authority_management_ens"],
                    "outcome": r["sociocultural_outcome_ens"],
                    "agency": r["epistemic_agency_shift_ens"],
                    "depth": int(r["collective_learning_depth_ens"]),
                    "explicit": r["didactic_contract_made_explicit_ens"] == "yes",
                    "unanimous_outcome": r.get("sociocultural_outcome_unanimous") in ("1", "True", "true"),
                }
            )
    web_payload = {
        "stats": json.load(open(EXPORTS / "full_study_statistical_report.json", encoding="utf-8")),
        "ena": json.load(open(EXPORTS / "ena_markov_report.json", encoding="utf-8")),
        "calibration": json.load(open(EXPORTS / "system_one_trio_full_corpus.json", encoding="utf-8")),
        "sample_threads": sample_rows,
    }
    with open(web_dir / "explorer_data.json", "w", encoding="utf-8") as f:
        json.dump(web_payload, f, indent=2)
    print(f"Wrote docs/data/explorer_data.json ({len(sample_rows)} interactive sample threads)")


if __name__ == "__main__":
    main()
