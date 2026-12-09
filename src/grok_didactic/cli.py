"""Unified command-line interface for the @grok didactic contract study harness."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import click

from grok_didactic.analysis import (
    evaluate_irr_and_calibration,
    export_human_audit_sheet,
    export_study_artifacts,
    import_human_coding_csv,
)
from grok_didactic.config import Settings, load_codebook, load_sampling_plan
from grok_didactic.db import StudyDatabase
from grok_didactic.decisions_coder import (
    LiveGeminiDecisionsBackend,
    MockDecisionsBackend,
    run_coding_pipeline,
)
from grok_didactic.multi_model import (
    evaluate_cross_model_reliability,
    run_multi_model_panel,
    select_stratified_validation_panel,
)
from grok_didactic.twitter_client import (
    TwitterApiIOClient,
    normalize_tweet,
    reconstruct_thread_tree,
    run_stratified_harvest,
)


@click.group()
def main() -> None:
    """Automated Learning Sciences & EDM harness for human-@grok studies on X."""


@main.command("validate-codebook")
@click.option(
    "--codebook",
    default="codebooks/didactic_contract_v2.yaml",
    show_default=True,
    help="Path to the YAML codebook.",
)
def validate_codebook_cmd(codebook: str) -> None:
    """Validate a codebook against Gemini Decisions API limits and best practices."""
    cb, warnings = load_codebook(codebook)
    click.echo(f"Codebook OK: {cb.name} v{cb.version}")
    click.echo(f"SHA-256:     {cb.sha256}")
    click.echo(f"Model:       {cb.model}")
    click.echo(
        f"Questions:   {len(cb.thread_questions)} thread-level, {len(cb.turn_questions)} turn-level"
    )
    for w in warnings:
        click.echo(f"WARNING: {w}", err=True)


@main.command("harvest")
@click.option("--plan", default="config/sampling_queries.yaml", show_default=True)
@click.option("--db", "db_path", default=None, help="Override SQLite DB path.")
@click.option("--stratum", default=None, help="Harvest only a single named stratum.")
@click.option("--workers", default=4, show_default=True, type=int, help="Concurrent thread expansion workers.")
def harvest_cmd(plan: str, db_path: str | None, stratum: str | None, workers: int) -> None:
    """Harvest stratified @grok conversation trees via twitterapi.io."""
    settings = Settings.from_env(db_override=db_path)
    sampling_plan = load_sampling_plan(plan)
    run_id = f"harvest-{uuid.uuid4().hex[:10]}"

    with StudyDatabase(settings.db_path) as db:
        db.start_run(
            run_id,
            "harvest",
            mode="live",
            params={"plan": plan, "stratum": stratum, "workers": workers},
        )
        with TwitterApiIOClient(
            settings.twitterapi_io_key or "",
            base_url=settings.twitter_base_url,
            request_delay_seconds=sampling_plan.request_delay_seconds,
        ) as client:
            summary = run_stratified_harvest(
                db, client, sampling_plan, stratum_filter=stratum, workers=workers
            )
        db.finish_run(run_id)

    click.echo(json.dumps({"run_id": run_id, "threads_added": summary}, indent=2))


@main.command("ingest-fixtures")
@click.option("--fixtures", default="tests/fixtures/sample_threads.json", show_default=True)
@click.option("--db", "db_path", default=None, help="Override SQLite DB path.")
def ingest_fixtures_cmd(fixtures: str, db_path: str | None) -> None:
    """Load local JSON thread fixtures into the SQLite study database for dry-runs."""
    settings = Settings.from_env(db_override=db_path)
    raw = json.loads(Path(fixtures).read_text(encoding="utf-8"))
    count = 0
    with StudyDatabase(settings.db_path) as db:
        for item in raw:
            conv_id = str(item["conversation_id"])
            tweets = [normalize_tweet(t, fallback_conversation_id=conv_id) for t in item["tweets"]]
            ordered = reconstruct_thread_tree(tweets)
            root_id = ordered[0].tweet["tweet_id"] if ordered else conv_id
            db.upsert_thread(
                conversation_id=conv_id,
                stratum=str(item.get("stratum", "fixture")),
                seed_tweet_id=item.get("seed_tweet_id") or root_id,
                root_tweet_id=root_id,
                tweets=[ot.tweet for ot in ordered],
                metadata={"source": fixtures, "label": item.get("archetype", "")},
            )
            count += 1
    click.echo(f"Ingested {count} fixture threads into {settings.db_path}")


@main.command("code")
@click.option("--codebook", default="codebooks/didactic_contract_v2.yaml", show_default=True)
@click.option("--db", "db_path", default=None, help="Override SQLite DB path.")
@click.option(
    "--units",
    default="thread,turn",
    show_default=True,
    help="Comma-separated units to code: thread, turn, or thread,turn.",
)
@click.option("--mock", is_flag=True, help="Use deterministic mock backend (no API calls).")
@click.option("--no-media", is_flag=True, help="Disable image/media attachment blocks.")
@click.option("--force", is_flag=True, help="Re-code units even if cached for this codebook hash.")
@click.option("--limit", type=int, default=None, help="Max threads to process.")
@click.option("--workers", type=int, default=6, show_default=True, help="Concurrent Decisions API worker threads.")
def code_cmd(
    codebook: str,
    db_path: str | None,
    units: str,
    mock: bool,
    no_media: bool,
    force: bool,
    limit: int | None,
    workers: int,
) -> None:
    """Run Gemini Decisions API (`gemini-decision-1`) coding over collected threads/turns."""
    settings = Settings.from_env(db_override=db_path)
    cb, warnings = load_codebook(codebook)
    for w in warnings:
        click.echo(f"WARNING: {w}", err=True)

    unit_tuple = tuple(u.strip() for u in units.split(",") if u.strip())
    if mock:
        backend: LiveGeminiDecisionsBackend | MockDecisionsBackend = MockDecisionsBackend()
        mode = "mock"
    else:
        backend = LiveGeminiDecisionsBackend(
            settings.gemini_api_key or "",
            model=settings.decisions_model or cb.model,
        )
        mode = "live"

    run_id = f"code-{uuid.uuid4().hex[:10]}"
    with StudyDatabase(settings.db_path) as db:
        db.start_run(
            run_id,
            "code",
            codebook_name=cb.name,
            codebook_hash=cb.sha256,
            model=backend.model,
            mode=mode,
            params={"units": list(unit_tuple), "include_media": not no_media, "force": force},
        )
        stats = run_coding_pipeline(
            db,
            cb,
            backend,
            run_id=run_id,
            units=unit_tuple,
            include_media=not no_media,
            image_resolution=settings.image_resolution,
            force=force,
            limit=limit,
            workers=1 if mock else workers,
        )
        db.finish_run(run_id)

    click.echo(json.dumps({"run_id": run_id, "mode": mode, "stats": stats}, indent=2))


@main.command("sample-audit")
@click.option("--codebook", default="codebooks/didactic_contract_v2.yaml", show_default=True)
@click.option("--db", "db_path", default=None)
@click.option("--out", default="data/exports/blind_audit_sheet.csv", show_default=True)
@click.option("--unit-type", default="thread", type=click.Choice(["thread", "turn"]))
@click.option("--sample-size", default=40, show_default=True, type=int)
@click.option("--uncertain-fraction", default=0.5, show_default=True, type=float)
def sample_audit_cmd(
    codebook: str,
    db_path: str | None,
    out: str,
    unit_type: str,
    sample_size: int,
    uncertain_fraction: float,
) -> None:
    """Export a blind human-coding CSV prioritizing low-confidence & breach threads."""
    settings = Settings.from_env(db_override=db_path)
    cb, _ = load_codebook(codebook)
    with StudyDatabase(settings.db_path) as db:
        info = export_human_audit_sheet(
            db,
            cb,
            out,
            unit_type=unit_type,
            sample_size=sample_size,
            uncertain_fraction=uncertain_fraction,
        )
    click.echo(json.dumps(info, indent=2))


@main.command("evaluate-irr")
@click.option("--codebook", default="codebooks/didactic_contract_v2.yaml", show_default=True)
@click.option("--db", "db_path", default=None)
@click.option("--csv", "csv_paths", multiple=True, help="Completed human coding CSV file(s) to import.")
@click.option("--unit-type", default="thread", type=click.Choice(["thread", "turn"]))
@click.option("--threshold", default=0.5, show_default=True, type=float)
def evaluate_irr_cmd(
    codebook: str,
    db_path: str | None,
    csv_paths: tuple[str, ...],
    unit_type: str,
    threshold: float,
) -> None:
    """Import human annotations and compute IRR (kappa, Krippendorff alpha) & calibration (Brier, ECE)."""
    settings = Settings.from_env(db_override=db_path)
    cb, _ = load_codebook(codebook)
    with StudyDatabase(settings.db_path) as db:
        imported = 0
        for p in csv_paths:
            imported += import_human_coding_csv(db, p)
        report = evaluate_irr_and_calibration(db, cb, unit_type=unit_type, noul_threshold=threshold)
    click.echo(json.dumps({"annotations_imported": imported, "report": report}, indent=2))


@main.command("benchmark-models")
@click.option("--codebook", default="codebooks/didactic_contract_v2.yaml", show_default=True)
@click.option("--db", "db_path", default=None)
@click.option(
    "--judges",
    default="gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemma-4-26b-a4b-it,gemma-4-31b-it",
    show_default=True,
    help="Comma-separated generative judge models to run against gemini-decision-1.",
)
@click.option("--panel-size", default=120, show_default=True, type=int)
@click.option("--workers", default=3, show_default=True, type=int)
@click.option("--out", default="data/exports/cross_model_reliability.json", show_default=True)
@click.option("--eval-only", is_flag=True, help="Skip API calls and only evaluate already-saved models.")
def benchmark_models_cmd(
    codebook: str,
    db_path: str | None,
    judges: str,
    panel_size: int,
    workers: int,
    out: str,
    eval_only: bool,
) -> None:
    """Run cross-paradigm multi-model coding & compute inter-model IRR and calibration."""
    settings = Settings.from_env(db_override=db_path)
    cb, _ = load_codebook(codebook)
    judge_list = [m.strip() for m in judges.split(",") if m.strip()]
    primary_model = settings.decisions_model or cb.model
    run_id = f"bench-{uuid.uuid4().hex[:10]}"

    with StudyDatabase(settings.db_path) as db:
        panel_stats: dict[str, Any] = {}
        if not eval_only:
            panel_ids = select_stratified_validation_panel(
                db,
                codebook_hash=cb.sha256,
                primary_model=primary_model,
                panel_size=panel_size,
            )
            db.start_run(
                run_id,
                "benchmark_models",
                codebook_name=cb.name,
                codebook_hash=cb.sha256,
                model=",".join(judge_list),
                mode="live",
                params={"panel_size": len(panel_ids), "judges": judge_list},
            )
            panel_stats = run_multi_model_panel(
                db,
                cb,
                api_key=settings.gemini_api_key or "",
                openai_api_key=settings.openai_api_key,
                typesafe_api_key=settings.typesafe_api_key,
                models=judge_list,
                conversation_ids=panel_ids,
                run_id=run_id,
                image_resolution=settings.image_resolution,
                workers=workers,
            )
            db.finish_run(run_id)

        report = evaluate_cross_model_reliability(
            db,
            cb,
            models=[primary_model, *judge_list],
            primary_model=primary_model,
        )

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    click.echo(json.dumps({"run_id": run_id, "panel_stats": panel_stats, "report_path": str(out_path)}, indent=2))


@main.command("export")
@click.option("--codebook", default="codebooks/didactic_contract_v2.yaml", show_default=True)
@click.option("--db", "db_path", default=None)
@click.option("--out-dir", default="data/exports", show_default=True)
@click.option("--threshold", default=0.5, show_default=True, type=float)
@click.option("--model", "model_filter", default="gemini-decision-1", show_default=True, help="Model to export to primary CSVs.")
def export_cmd(codebook: str, db_path: str | None, out_dir: str, threshold: float, model_filter: str) -> None:
    """Export thread regression CSV, ENA turn matrix, Markov transitions, and summary JSON."""
    settings = Settings.from_env(db_override=db_path)
    cb, _ = load_codebook(codebook)
    with StudyDatabase(settings.db_path) as db:
        summary = export_study_artifacts(
            db, cb, out_dir, noul_threshold=threshold, model_filter=model_filter or None
        )
    click.echo(json.dumps(summary, indent=2))


@main.command("demo")
@click.option("--db", "db_path", default="data/demo_study.sqlite", show_default=True)
@click.option("--out-dir", default="data/demo_exports", show_default=True)
@click.option("--codebook", default="codebooks/didactic_contract_v2.yaml", show_default=True)
@click.option("--fixtures", default="tests/fixtures/sample_threads.json", show_default=True)
def demo_cmd(db_path: str, out_dir: str, codebook: str, fixtures: str) -> None:
    """Run a complete offline dry-run: ingest fixtures -> mock code -> blind audit -> export."""
    cb, _ = load_codebook(codebook)
    raw = json.loads(Path(fixtures).read_text(encoding="utf-8"))
    backend = MockDecisionsBackend()
    run_id = f"demo-{uuid.uuid4().hex[:8]}"

    with StudyDatabase(db_path) as db:
        for item in raw:
            conv_id = str(item["conversation_id"])
            tweets = [normalize_tweet(t, fallback_conversation_id=conv_id) for t in item["tweets"]]
            ordered = reconstruct_thread_tree(tweets)
            root_id = ordered[0].tweet["tweet_id"] if ordered else conv_id
            db.upsert_thread(
                conversation_id=conv_id,
                stratum=str(item.get("stratum", "fixture")),
                seed_tweet_id=root_id,
                root_tweet_id=root_id,
                tweets=[ot.tweet for ot in ordered],
                metadata={"archetype": item.get("archetype", "")},
            )

        db.start_run(run_id, "demo", codebook_name=cb.name, codebook_hash=cb.sha256, model=backend.model, mode="mock")
        code_stats = run_coding_pipeline(db, cb, backend, run_id=run_id, units=("thread", "turn"), force=True)
        audit_info = export_human_audit_sheet(db, cb, Path(out_dir) / "blind_audit_sheet.csv", sample_size=10)
        export_summary = export_study_artifacts(db, cb, out_dir)
        db.finish_run(run_id)

    click.echo(
        json.dumps(
            {
                "run_id": run_id,
                "coding": code_stats,
                "audit_sheet": audit_info,
                "exports": export_summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
