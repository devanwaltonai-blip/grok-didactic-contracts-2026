"""Select a stratified 200-thread active multi-turn ENA sub-corpus (100 breach + 100 intact)
and code every focal turn with `gemini-decision-1` (plus `gpt-6-luna` cross-vendor turn check).
"""

from __future__ import annotations

import csv
import json
import random
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from grok_didactic.config import Settings, load_codebook
from grok_didactic.db import StudyDatabase
from grok_didactic.decisions_coder import (
    LiveGeminiDecisionsBackend,
    _persist_result,
    serialize_thread_blocks,
)
from grok_didactic.multi_model import OpenAIDecisionsBackend
from grok_didactic.twitter_client import extract_focal_grok_subgraph, reconstruct_thread_tree

OUT_DIR = Path("data/exports")
PANEL_JSON = OUT_DIR / "ena_200_panel.json"


def select_ena_200_panel(db: StudyDatabase, seed: int = 42) -> list[dict[str, Any]]:
    """Select 100 breached + 100 intact active threads with >=2 post_grok turns, balanced by domain."""
    ens_path = OUT_DIR / "ensemble_3vendor_threads.csv"
    with ens_path.open("r", encoding="utf-8", newline="") as f:
        ens_rows = list(csv.DictReader(f))

    rng = random.Random(seed)
    eligible: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)

    for row in ens_rows:
        cid = row["conversation_id"]
        tweets = db.get_thread_tweets(cid)
        focal = extract_focal_grok_subgraph(reconstruct_thread_tree(tweets))
        n_focal = len(focal)
        n_post = sum(1 for ot in focal if ot.phase == "post_grok")
        if n_post < 2 or not (4 <= n_focal <= 22):
            continue
        is_br = int(row["is_breach_ens"])
        eligible[(is_br, row["domain"])].append(
            {
                "conversation_id": cid,
                "domain": row["domain"],
                "epoch": row["epoch"],
                "is_breach_ens": is_br,
                "n_focal": n_focal,
                "n_post_grok": n_post,
                "sociocultural_outcome_ens": row["sociocultural_outcome_ens"],
                "epistemic_agency_shift_ens": row["epistemic_agency_shift_ens"],
            }
        )

    for items in eligible.values():
        rng.shuffle(items)

    selected: list[dict[str, Any]] = []
    for br_flag in (1, 0):
        dom_keys = sorted(k for k in eligible if k[0] == br_flag)
        picked = 0
        while picked < 100:
            progressed = False
            for dk in dom_keys:
                if eligible[dk] and picked < 100:
                    selected.append(eligible[dk].pop())
                    picked += 1
                    progressed = True
            if not progressed:
                break
    return selected


def run_turn_coding(
    db: StudyDatabase,
    panel: list[dict[str, Any]],
    *,
    backend: LiveGeminiDecisionsBackend | OpenAIDecisionsBackend,
    cb_path: str = "codebooks/didactic_contract_v2.yaml",
    workers: int = 12,
    include_media: bool = True,
    image_resolution: str = "low",
    max_threads: int | None = None,
) -> dict[str, Any]:
    cb, _ = load_codebook(cb_path)
    run_id = f"ena-turns-{backend.model}-{uuid.uuid4().hex[:8]}"
    db.start_run(
        run_id,
        "code_turns_ena",
        codebook_name=cb.name,
        codebook_hash=cb.sha256,
        model=backend.model,
        mode="live",
        params={"panel_threads": len(panel[:max_threads] if max_threads else panel)},
    )

    stats = {
        "turns_processed": 0,
        "turns_skipped": 0,
        "safety_blocked": 0,
        "errors": 0,
        "flagged_for_audit": 0,
        "total_input_tokens": 0,
    }

    target_panel = panel[:max_threads] if max_threads else panel
    tasks: list[tuple[str, str, list[dict[str, Any]]]] = []
    for item in target_panel:
        cid = item["conversation_id"]
        focal = extract_focal_grok_subgraph(reconstruct_thread_tree(db.get_thread_tweets(cid)))
        for ot in focal:
            tid = str(ot.tweet["tweet_id"])
            if db.has_decision(
                unit_type="turn",
                conversation_id=cid,
                tweet_id=tid,
                codebook_hash=cb.sha256,
                model=backend.model,
            ):
                stats["turns_skipped"] += 1
                continue
            blocks = serialize_thread_blocks(
                focal,
                target_tweet_id=tid,
                include_media=include_media,
                image_resolution=image_resolution,
            )
            tasks.append((cid, tid, blocks))

    print(
        f"[{backend.model}] Pending turns: {len(tasks)} (skipped cached: {stats['turns_skipped']})",
        flush=True,
    )

    if tasks:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(backend.evaluate, blocks, cb.turn_questions): (cid, tid)
                for cid, tid, blocks in tasks
            }
            done = 0
            for fut in as_completed(futs):
                cid, tid = futs[fut]
                res = fut.result()
                _persist_result(db, run_id, "turn", cid, tid, cb, backend.model, res, stats)
                stats["turns_processed"] += 1
                done += 1
                if done % 100 == 0 or done == len(tasks):
                    print(
                        f"[{backend.model} turns {done}/{len(tasks)}] "
                        f"ok_tokens={stats['total_input_tokens']} "
                        f"safety={stats['safety_blocked']} err={stats['errors']}",
                        flush=True,
                    )

    db.finish_run(run_id)
    return stats


def main() -> None:
    settings = Settings.from_env()
    with StudyDatabase(settings.db_path) as db:
        if PANEL_JSON.exists():
            panel = json.loads(PANEL_JSON.read_text(encoding="utf-8"))
        else:
            panel = select_ena_200_panel(db, seed=42)
            PANEL_JSON.write_text(json.dumps(panel, indent=2), encoding="utf-8")

        br_cnt = sum(p["is_breach_ens"] for p in panel)
        tot_turns = sum(p["n_focal"] for p in panel)
        print(
            f"ENA Panel: {len(panel)} threads (breach={br_cnt}, intact={len(panel)-br_cnt}) "
            f"| total focal turns={tot_turns}",
            flush=True,
        )

        # 1. Code ALL focal turns across the 200-thread panel with Google gemini-decision-1 (multimodal)
        g_backend = LiveGeminiDecisionsBackend(settings.gemini_api_key or "", model="gemini-decision-1")
        g_stats = run_turn_coding(db, panel, backend=g_backend, workers=12, include_media=True)
        print("Gemini Decision 1 turn stats:", json.dumps(g_stats), flush=True)

        # 2. Code ALL focal turns across the exact same 200-thread panel with OpenAI gpt-6-luna
        o_backend = OpenAIDecisionsBackend(settings.openai_api_key or "", model="gpt-6-luna")
        o_stats = run_turn_coding(db, panel, backend=o_backend, workers=12, include_media=False)
        print("OpenAI gpt-6-luna turn stats:", json.dumps(o_stats), flush=True)


if __name__ == "__main__":
    main()
