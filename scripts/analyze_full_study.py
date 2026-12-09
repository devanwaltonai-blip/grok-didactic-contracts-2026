"""Full-Study Statistical Analysis, 3-Vendor Ensemble Export, and Publication Figures.

Analyzes the 12-month (Jan-Dec 2026) multi-domain @grok corpus (N = 1,627 threads)
independently coded by all three System-One Decision Models:
  - Google `gemini-decision-1`
  - OpenAI `gpt-6-luna`
  - TypeSafe AI `jev-latest` (jev-1.14.0)
plus the 8-model cross-paradigm benchmark panel.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from grok_didactic.analysis import cohens_kappa, hard_label_from_answer
from grok_didactic.config import load_codebook
from grok_didactic.db import StudyDatabase

SYSTEM_ONE_MODELS = ["gemini-decision-1", "gpt-6-luna", "jev-latest"]
OUT_DIR = Path("data/exports")
FIG_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _chi2_sf(x: float, df: int) -> float:
    if x <= 0:
        return 1.0
    a = df / 2.0
    z = x / 2.0
    if z < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(300):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) < abs(total) * 1e-12:
                break
        p_lower = total * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p_lower))
    b = z + 1.0 - a
    c = 1e30
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return max(0.0, min(1.0, math.exp(-z + a * math.log(z) - math.lgamma(a)) * h))


def chi2_test(mat: np.ndarray) -> tuple[float, int, float, float]:
    n = mat.sum()
    rs = mat.sum(axis=1, keepdims=True)
    cs = mat.sum(axis=0, keepdims=True)
    exp = (rs @ cs) / n
    mask = exp > 0
    chi2 = float(np.sum(((mat[mask] - exp[mask]) ** 2) / exp[mask]))
    r, c = mat.shape
    df = (r - 1) * (c - 1)
    p = _chi2_sf(chi2, df) if df > 0 else 1.0
    k = min(r - 1, c - 1)
    v = math.sqrt(chi2 / (n * k)) if (n > 0 and k > 0) else 0.0
    return chi2, df, p, v


def welch_t_and_d(x: list[float], y: list[float]) -> tuple[float, float, float]:
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return 0.0, 1.0, 0.0
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se = math.sqrt(va / len(a) + vb / len(b))
    t = float((np.mean(a) - np.mean(b)) / se) if se > 0 else 0.0
    p = math.erfc(abs(t) / math.sqrt(2.0))
    pooled = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(1, len(a) + len(b) - 2))
    d = float((np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else 0.0
    return t, p, d


def spearman_rho(x: list[float], y: list[float]) -> tuple[float, float]:
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(xa)
    if n < 3:
        return 0.0, 1.0
    rx = np.argsort(np.argsort(xa)).astype(float)
    ry = np.argsort(np.argsort(ya)).astype(float)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    if abs(rho) >= 1.0:
        return rho, 0.0
    t_stat = rho * math.sqrt((n - 2) / (1.0 - rho * rho))
    p = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return rho, p


def canonical_domain(stratum: str, meta_domain: str | None) -> str:
    if meta_domain and meta_domain not in {"general", "unspecified"}:
        return meta_domain
    if stratum in {"grok_replies_baseline"} or stratum.startswith("baseline_"):
        return "unfiltered_baseline"
    if stratum in {"satire_absurdity_and_meme_bait"} or stratum.startswith("satire_"):
        return "satire_memes_absurdity"
    if stratum in {"breach_and_pushback_enriched"} or stratum.startswith("pushback_"):
        return "cross_domain_pushback"
    return stratum


def canonical_epoch(stratum: str, meta_epoch: str | None) -> str:
    if meta_epoch and meta_epoch != "unspecified":
        return meta_epoch
    for m in [f"{i:02d}" for i in range(1, 13)]:
        if f"2026_{m}" in stratum:
            return f"2026-{m}"
    return "2026-11"


def main() -> None:
    cb, _ = load_codebook("codebooks/didactic_contract_v2.yaml")
    with StudyDatabase("data/study.sqlite") as db:
        all_decs = db.get_decisions(unit_type="thread", codebook_hash=cb.sha256, status="ok")

    by_model: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for d in all_decs:
        if d["model"] in SYSTEM_ONE_MODELS:
            by_model[d["model"]][d["conversation_id"]] = d

    common_ids = sorted(set.intersection(*(set(by_model[m].keys()) for m in SYSTEM_ONE_MODELS)))
    print(f"=== UNIFIED 3-VENDOR SYSTEM-ONE CORPUS: N_common = {len(common_ids)} threads ===")

    # Build unified ensemble records
    qkeys = list(cb.thread_questions.keys())
    records: list[dict[str, Any]] = []

    for cid in common_ids:
        base = by_model["gemini-decision-1"][cid]
        meta = base.get("thread_metadata") or {}
        rec: dict[str, Any] = {
            "conversation_id": cid,
            "stratum": base["stratum"],
            "epoch": canonical_epoch(base["stratum"], meta.get("epoch")),
            "domain": canonical_domain(base["stratum"], meta.get("domain")),
            "sampling_mode": meta.get("sampling_mode", "wave1_wave2"),
            "turn_count": base["turn_count"],
            "grok_turn_count": base["grok_turn_count"],
            "has_media": base["has_media"],
        }

        for qk in qkeys:
            qtype = cb.thread_questions[qk]["type"]
            votes: list[str] = []
            probs: list[float] = []
            scores: list[float] = []
            confs: list[float] = []
            for m in SYSTEM_ONE_MODELS:
                ans = by_model[m][cid]["answers"].get(qk, {})
                lbl = hard_label_from_answer(ans)
                votes.append(lbl)
                confs.append(float(ans.get("confidence", 0.5)))
                rec[f"{qk}__{m}"] = lbl
                if qtype == "noul":
                    probs.append(float(ans.get("noul", 0.5)))
                elif qtype == "score":
                    scores.append(float(ans.get("score", 0.0)))

            vc = Counter(votes)
            top_lbl, top_cnt = vc.most_common(1)[0]
            if top_cnt >= 2:
                ens_lbl = top_lbl
            else:
                # 3-way tie -> pick highest-confidence System-One model
                best_idx = int(np.argmax(confs))
                ens_lbl = votes[best_idx]

            rec[f"{qk}_ens"] = ens_lbl
            rec[f"{qk}_unanimous"] = int(top_cnt == 3)
            rec[f"{qk}_agreement_cnt"] = top_cnt
            if qtype == "noul":
                mean_p = float(np.mean(probs))
                rec[f"{qk}_mean_prob"] = round(mean_p, 4)
            elif qtype == "score":
                rec[f"{qk}_mean_score"] = round(float(np.mean(scores)), 4)

        # Composite breach indicator (ensemble & per-vendor)
        rec["is_breach_ens"] = int(
            (rec["breach_type_ens"] != "no_breach")
            or (rec["produces_absurd_synthesis_ens"] == "yes")
            or (rec["breach_severity_mean_score"] >= 1.5)
        )
        for m in SYSTEM_ONE_MODELS:
            ans = by_model[m][cid]["answers"]
            rec[f"is_breach__{m}"] = int(
                (hard_label_from_answer(ans.get("breach_type", {})) != "no_breach")
                or (hard_label_from_answer(ans.get("produces_absurd_synthesis", {})) == "yes")
            )
        records.append(rec)

    # Save unified ensemble CSV
    ens_csv = OUT_DIR / "ensemble_3vendor_threads.csv"
    with ens_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved unified 3-vendor ensemble CSV -> {ens_csv} ({len(records)} rows)")

    # Print Full-Corpus 3-Vendor System-One Reliability Table (N = 1,627)
    trio_json = json.loads((OUT_DIR / "system_one_trio_full_corpus.json").read_text(encoding="utf-8"))
    print(f"\n=== 1. FULL-CORPUS 3-VENDOR SYSTEM-ONE RELIABILITY (N = {trio_json['n_common_threads']}) ===")
    print(f"{'Construct':32s} | {'Alpha(3)':8s} | {'G-D1 vs Luna':12s} | {'G-D1 vs Jev':11s} | {'Luna vs Jev':11s} | {'Conf(Agr/Dis)':15s}")
    print("-" * 102)
    for qk in qkeys:
        qd = trio_json["questions"][qk]
        pw = qd["pairwise"]
        cbm = qd["consensus_benchmark"]
        k_gl = pw["gemini-decision-1__vs__gpt-6-luna"]["cohens_kappa"]
        k_gj = pw["gemini-decision-1__vs__jev-latest"]["cohens_kappa"]
        k_lj = pw["gpt-6-luna__vs__jev-latest"]["cohens_kappa"]
        ca = cbm.get("primary_mean_conf_when_judges_agree")
        cd = cbm.get("primary_mean_conf_when_judges_disagree")
        print(
            f"{qk:32s} | {str(qd['krippendorff_alpha_all_models']):8s} | {str(k_gl):12s} | "
            f"{str(k_gj):11s} | {str(k_lj):11s} | {ca:.3f} / {cd:.3f}"
            if (ca is not None and cd is not None)
            else f"{qk:32s} | {str(qd['krippendorff_alpha_all_models']):8s} | {str(k_gl):12s} | {str(k_gj):11s} | {str(k_lj):11s} | n/a"
        )

    # 2. 12-Month Longitudinal Trend (All Threads AND Unfiltered Baseline Only)
    print("\n=== 2. 12-MONTH LONGITUDINAL TREND (JAN-DEC 2026, 3-VENDOR ENSEMBLE) ===")
    months = sorted({r["epoch"] for r in records if r["epoch"].startswith("2026-")})
    all_br_rates, base_br_rates, base_sevs = [], [], []
    month_idx_all, month_idx_base = [], []
    monthly_summary = []

    for idx, m in enumerate(months, start=1):
        sub = [r for r in records if r["epoch"] == m]
        bsub = [r for r in sub if r["domain"] == "unfiltered_baseline"]
        br_all = 100.0 * sum(r["is_breach_ens"] for r in sub) / len(sub)
        sev_all = float(np.mean([r["breach_severity_mean_score"] for r in sub]))
        all_br_rates.append(br_all)
        month_idx_all.append(idx)

        br_base = 100.0 * sum(r["is_breach_ens"] for r in bsub) / len(bsub) if bsub else float("nan")
        sev_base = float(np.mean([r["breach_severity_mean_score"] for r in bsub])) if bsub else float("nan")
        if bsub:
            base_br_rates.append(br_base)
            base_sevs.append(sev_base)
            month_idx_base.append(idx)
        monthly_summary.append(
            {
                "epoch": m,
                "n_all": len(sub),
                "breach_all_pct": round(br_all, 1),
                "sev_all": round(sev_all, 3),
                "n_baseline": len(bsub),
                "breach_baseline_pct": round(br_base, 1) if bsub else None,
                "sev_baseline": round(sev_base, 3) if bsub else None,
            }
        )
        print(
            f"  {m} | all n={len(sub):3d}: breach={br_all:4.1f}%, sev={sev_all:.2f} | "
            f"baseline n={len(bsub):2d}: breach={br_base:4.1f}%, sev={sev_base:.2f}"
        )

    rho_all, p_all = spearman_rho(month_idx_all, all_br_rates)
    rho_base, p_base = spearman_rho(month_idx_base, base_br_rates)
    rho_bsev, p_bsev = spearman_rho(month_idx_base, base_sevs)
    print(f"  Spearman trend (All threads breach %):      rho={rho_all:.3f}, p={p_all:.4g}")
    print(f"  Spearman trend (Unfiltered baseline %):     rho={rho_base:.3f}, p={p_base:.4g}")
    print(f"  Spearman trend (Unfiltered baseline sev):   rho={rho_bsev:.3f}, p={p_bsev:.4g}")

    # 3. Domain Stratification Table
    print("\n=== 3. EPISTEMIC DOMAIN STRATIFICATION (N = 1,627, 3-VENDOR ENSEMBLE) ===")
    domains = sorted({r["domain"] for r in records})
    domain_summary = []
    for dom in domains:
        sub = [r for r in records if r["domain"] == dom]
        n = len(sub)
        br = 100.0 * sum(r["is_breach_ens"] for r in sub) / n
        abs_r = 100.0 * sum(r["produces_absurd_synthesis_ens"] == "yes" for r in sub) / n
        top_r = 100.0 * sum(r["topaze_nudging_present_ens"] == "yes" for r in sub) / n
        rep_r = 100.0 * sum(r["sociocultural_outcome_ens"] == "collective_epistemic_repair" for r in sub) / n
        mck_r = 100.0 * sum(r["sociocultural_outcome_ens"] == "ironic_play_and_mockery" for r in sub) / n
        end_r = 100.0 * sum(r["sociocultural_outcome_ens"] == "authority_endorsement" for r in sub) / n
        rec_r = 100.0 * sum(r["epistemic_agency_shift_ens"] == "reclaimed_by_community" for r in sub) / n
        out_r = 100.0 * sum(r["epistemic_agency_shift_ens"] == "outsourced_to_ai" for r in sub) / n
        lrn = float(np.mean([r["collective_learning_depth_mean_score"] for r in sub]))
        domain_summary.append(
            {
                "domain": dom,
                "n": n,
                "breach_pct": round(br, 1),
                "absurd_pct": round(abs_r, 1),
                "topaze_pct": round(top_r, 1),
                "repair_pct": round(rep_r, 1),
                "mockery_pct": round(mck_r, 1),
                "endorse_pct": round(end_r, 1),
                "reclaim_pct": round(rec_r, 1),
                "outsource_pct": round(out_r, 1),
                "learning_depth": round(lrn, 3),
            }
        )
        print(
            f"  {dom:28s} | n={n:3d} | breach={br:4.1f}% | topaze={top_r:4.1f}% | "
            f"repair={rep_r:4.1f}% | mock={mck_r:4.1f}% | endorse={end_r:4.1f}% | "
            f"reclaim={rec_r:4.1f}% | learn={lrn:.2f}"
        )

    # 4. Hypothesis Tests (H1-H6) on Ensemble + Per-Vendor Robustness Check
    def run_ct(name: str, row_fn, col_fn, sub_records=None):
        src = sub_records if sub_records is not None else records
        r_vals = sorted({row_fn(r) for r in src})
        c_vals = sorted({col_fn(r) for r in src})
        mat = np.zeros((len(r_vals), len(c_vals)), dtype=int)
        for r in src:
            mat[r_vals.index(row_fn(r)), c_vals.index(col_fn(r))] += 1
        keep = [j for j in range(len(c_vals)) if mat[:, j].sum() > 0]
        mat = mat[:, keep]
        c_vals = [c_vals[j] for j in keep]
        chi2, df, p, v = chi2_test(mat)
        print(f"\n=== {name} (n={len(src)}) ===")
        print(f"  chi2={chi2:.2f}, df={df}, p={p:.4g}, Cramer's V={v:.3f}")
        for i, rv in enumerate(r_vals):
            tot = mat[i].sum()
            parts = [f"{c_vals[j]}={mat[i, j]} ({100*mat[i, j]/tot:.1f}%)" for j in range(len(c_vals)) if mat[i, j] > 0]
            print(f"  {rv:22s} (n={tot:4d}): " + ", ".join(parts))
        return {"chi2": round(chi2, 3), "df": df, "p": p, "cramers_v": round(v, 4)}

    hyp_results: dict[str, Any] = {}
    hyp_results["H1_breach_vs_outcome"] = run_ct(
        "H1: ENSEMBLE BREACH vs SOCIOCULTURAL OUTCOME",
        lambda r: "breach" if r["is_breach_ens"] else "intact",
        lambda r: r["sociocultural_outcome_ens"],
    )
    active_recs = [r for r in records if r["sociocultural_outcome_ens"] != "no_post_grok_uptake"]
    hyp_results["H1b_active_breach_vs_outcome"] = run_ct(
        "H1b: BREACH vs OUTCOME (ACTIVE POST-GROK SUBSET ONLY)",
        lambda r: "breach" if r["is_breach_ens"] else "intact",
        lambda r: r["sociocultural_outcome_ens"],
        sub_records=active_recs,
    )
    hyp_results["H2_breach_vs_agency"] = run_ct(
        "H2: ENSEMBLE BREACH vs EPISTEMIC AGENCY SHIFT",
        lambda r: "breach" if r["is_breach_ens"] else "intact",
        lambda r: r["epistemic_agency_shift_ens"],
    )
    hyp_results["H3_breach_vs_explicit_contract"] = run_ct(
        "H3: ENSEMBLE BREACH vs DIDACTIC CONTRACT MADE EXPLICIT",
        lambda r: "breach" if r["is_breach_ens"] else "intact",
        lambda r: r["didactic_contract_made_explicit_ens"],
    )
    hyp_results["H4_topaze_vs_authority_mgmt"] = run_ct(
        "H4: ENSEMBLE TOPAZE NUDGING vs ARBITER AUTHORITY MANAGEMENT",
        lambda r: "topaze" if r["topaze_nudging_present_ens"] == "yes" else "no_topaze",
        lambda r: r["arbiter_authority_management_ens"],
    )
    hyp_results["H5_stance_vs_breach"] = run_ct(
        "H5: INVOCATION STANCE vs BREACH RATE",
        lambda r: r["invocation_stance_ens"],
        lambda r: "breach" if r["is_breach_ens"] else "intact",
    )
    hyp_results["H5b_domain_vs_breach"] = run_ct(
        "H5b: EPISTEMIC DOMAIN vs BREACH RATE",
        lambda r: r["domain"],
        lambda r: "breach" if r["is_breach_ens"] else "intact",
    )

    br_l = [r["collective_learning_depth_mean_score"] for r in records if r["is_breach_ens"]]
    in_l = [r["collective_learning_depth_mean_score"] for r in records if not r["is_breach_ens"]]
    t_l, p_l, d_l = welch_t_and_d(br_l, in_l)
    print(
        f"\n=== H6: COLLECTIVE LEARNING DEPTH (Breach vs Intact, Ensemble) ===\n"
        f"  Breach (n={len(br_l)}): mean={np.mean(br_l):.3f}, sd={np.std(br_l, ddof=1):.3f}\n"
        f"  Intact (n={len(in_l)}): mean={np.mean(in_l):.3f}, sd={np.std(in_l, ddof=1):.3f}\n"
        f"  Welch t={t_l:.3f}, p={p_l:.4g}, Cohen's d={d_l:.3f}"
    )
    hyp_results["H6_learning_depth"] = {
        "breach_mean": round(float(np.mean(br_l)), 3),
        "intact_mean": round(float(np.mean(in_l)), 3),
        "t": round(t_l, 3),
        "p": p_l,
        "cohens_d": round(d_l, 3),
    }

    # Per-vendor robustness check on key hypotheses (H1, H2, H3, H4, H5)
    print("\n=== 5. PER-VENDOR ROBUSTNESS SENSITIVITY CHECK (GOOGLE vs OPENAI vs TYPESAFE) ===")
    for m in SYSTEM_ONE_MODELS:
        br_cnt = sum(r[f"is_breach__{m}"] for r in records)
        # H1 p-value for model m
        def _p_v(row_fn, col_fn):
            rv = sorted({row_fn(r) for r in records})
            cv = sorted({col_fn(r) for r in records})
            mat = np.zeros((len(rv), len(cv)), dtype=int)
            for r in records:
                mat[rv.index(row_fn(r)), cv.index(col_fn(r))] += 1
            keep = [j for j in range(len(cv)) if mat[:, j].sum() > 0]
            _, _, p, v = chi2_test(mat[:, keep])
            return p, v

        p1, v1 = _p_v(lambda r: str(r[f"is_breach__{m}"]), lambda r: r[f"sociocultural_outcome__{m}"])
        p2, v2 = _p_v(lambda r: str(r[f"is_breach__{m}"]), lambda r: r[f"epistemic_agency_shift__{m}"])
        p3, v3 = _p_v(lambda r: str(r[f"is_breach__{m}"]), lambda r: r[f"didactic_contract_made_explicit__{m}"])
        p4, v4 = _p_v(lambda r: r[f"topaze_nudging_present__{m}"], lambda r: r[f"arbiter_authority_management__{m}"])
        print(
            f"  {m:18s} | breach={100*br_cnt/len(records):4.1f}% | "
            f"H1(outcome): V={v1:.3f} (p={p1:.2g}) | H2(agency): V={v2:.3f} (p={p2:.2g}) | "
            f"H3(explicit): V={v3:.3f} (p={p3:.2g}) | H4(topaze): V={v4:.3f} (p={p4:.2g})"
        )

    # =========================================================================
    # PUBLICATION FIGURES (4 High-DPI Matplotlib Plots)
    # =========================================================================
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: 12-Month Longitudinal Breach Trajectory (All vs Unfiltered Baseline)
    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=220)
    xs = np.arange(len(months))
    ax.plot(xs, [m["breach_all_pct"] for m in monthly_summary], marker="o", linewidth=2.2, color="#1f4e79", label="Full Stratified Corpus (N=1,627)")
    ax.plot(xs, [m["breach_baseline_pct"] for m in monthly_summary], marker="s", linewidth=2.0, linestyle="--", color="#c0392b", label="Unfiltered @grok Baseline Control")
    ax.set_xticks(xs)
    ax.set_xticklabels([m["epoch"] for m in monthly_summary], rotation=35, ha="right")
    ax.set_ylabel("Didactic Contract Breach Rate (%)")
    ax.set_title("12-Month Longitudinal Trajectory of @grok Didactic Contract Breaches (2026, 3-Vendor Ensemble)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_longitudinal_2026.png")
    plt.close(fig)

    # Fig 2: Domain Stratification (Breach Rate vs Community Agency Reclamation vs Authority Endorsement)
    dom_sorted = sorted(domain_summary, key=lambda d: d["breach_pct"], reverse=True)
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=220)
    y = np.arange(len(dom_sorted))
    h = 0.26
    ax.barh(y - h, [d["breach_pct"] for d in dom_sorted], height=h, color="#c0392b", label="Contract Breach (%)")
    ax.barh(y, [d["reclaim_pct"] for d in dom_sorted], height=h, color="#27ae60", label="Community Reclaimed Agency (%)")
    ax.barh(y + h, [d["endorse_pct"] for d in dom_sorted], height=h, color="#2980b9", label="Authority Endorsement (%)")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{d['domain']} (n={d['n']})" for d in dom_sorted])
    ax.invert_yaxis()
    ax.set_xlabel("Percentage of Threads (%)")
    ax.set_title("Epistemic Domain Stratification: Breach Rates, Community Repair Agency, and AI Endorsement")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_domain_breach_agency.png")
    plt.close(fig)

    # Fig 3: Sociocultural Outcome & Epistemic Agency Shift (Breach vs Intact, Active Threads)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)
    outcomes_order = [
        "authority_endorsement",
        "ironic_play_and_mockery",
        "epistemic_contest_escalation",
        "collective_epistemic_repair",
        "other",
    ]
    br_act = [r for r in active_recs if r["is_breach_ens"]]
    in_act = [r for r in active_recs if not r["is_breach_ens"]]
    x0 = np.arange(len(outcomes_order))
    w = 0.36
    axes[0].bar(x0 - w / 2, [100 * sum(r["sociocultural_outcome_ens"] == o for r in in_act) / len(in_act) for o in outcomes_order], width=w, color="#5d6d7e", label=f"Intact (n={len(in_act)})")
    axes[0].bar(x0 + w / 2, [100 * sum(r["sociocultural_outcome_ens"] == o for r in br_act) / len(br_act) for o in outcomes_order], width=w, color="#d35400", label=f"Breached (n={len(br_act)})")
    axes[0].set_xticks(x0)
    axes[0].set_xticklabels([o.replace("_", "\n") for o in outcomes_order], fontsize=8.5)
    axes[0].set_ylabel("Share of Active Threads (%)")
    axes[0].set_title("A. Post-@grok Sociocultural Outcomes")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    agency_order = ["outsourced_to_ai", "reclaimed_by_community", "playfully_subverted", "contested_human_vs_ai", "other"]
    x1 = np.arange(len(agency_order))
    br_all_r = [r for r in records if r["is_breach_ens"]]
    in_all_r = [r for r in records if not r["is_breach_ens"]]
    axes[1].bar(x1 - w / 2, [100 * sum(r["epistemic_agency_shift_ens"] == a for r in in_all_r) / len(in_all_r) for a in agency_order], width=w, color="#5d6d7e", label=f"Intact (n={len(in_all_r)})")
    axes[1].bar(x1 + w / 2, [100 * sum(r["epistemic_agency_shift_ens"] == a for r in br_all_r) / len(br_all_r) for a in agency_order], width=w, color="#d35400", label=f"Breached (n={len(br_all_r)})")
    axes[1].set_xticks(x1)
    axes[1].set_xticklabels([a.replace("_", "\n") for a in agency_order], fontsize=8.5)
    axes[1].set_ylabel("Share of All Threads (%)")
    axes[1].set_title("B. Epistemic Agency Distribution")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Sociocultural Consequences of Algorithmic Didactic Contract Breaches (3-Vendor Ensemble, N=1,627)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_breach_sociocultural_outcomes.png")
    plt.close(fig)

    # Fig 4: Yadav (2026) Uncertainty-Disagreement Alignment across all 1,627 threads (3-Vendor Trio)
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=220)
    plot_qs = [q for q in qkeys if q != "grok_responded"]
    agree_c = [trio_json["questions"][q]["consensus_benchmark"]["primary_mean_conf_when_judges_agree"] or 0.0 for q in plot_qs]
    dis_c = [trio_json["questions"][q]["consensus_benchmark"]["primary_mean_conf_when_judges_disagree"] or 0.0 for q in plot_qs]
    yp = np.arange(len(plot_qs))
    ax.barh(yp - 0.18, agree_c, height=0.34, color="#1e8449", label="OpenAI gpt-6-luna & TypeSafe Jev AGREE")
    ax.barh(yp + 0.18, dis_c, height=0.34, color="#b03a2e", label="OpenAI gpt-6-luna & TypeSafe Jev DISAGREE")
    ax.set_yticks(yp)
    ax.set_yticklabels(plot_qs)
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1.02)
    ax.set_xlabel("Google gemini-decision-1 Mean Calibrated Confidence")
    ax.set_title("Cross-Vendor Uncertainty-Disagreement Alignment (N = 1,627 Threads)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_cross_vendor_uncertainty_alignment.png")
    plt.close(fig)

    # Save full statistical summary JSON
    full_report = {
        "n_ensemble_threads": len(records),
        "n_active_post_grok_threads": len(active_recs),
        "monthly_longitudinal": monthly_summary,
        "longitudinal_spearman": {
            "all_breach_rho": round(rho_all, 4),
            "all_breach_p": p_all,
            "baseline_breach_rho": round(rho_base, 4),
            "baseline_breach_p": p_base,
            "baseline_sev_rho": round(rho_bsev, 4),
            "baseline_sev_p": p_bsev,
        },
        "domain_summary": domain_summary,
        "hypotheses": hyp_results,
        "figures": [
            str(FIG_DIR / "fig1_longitudinal_2026.png"),
            str(FIG_DIR / "fig2_domain_breach_agency.png"),
            str(FIG_DIR / "fig3_breach_sociocultural_outcomes.png"),
            str(FIG_DIR / "fig4_cross_vendor_uncertainty_alignment.png"),
        ],
    }
    (OUT_DIR / "full_study_statistical_report.json").write_text(
        json.dumps(full_report, indent=2), encoding="utf-8"
    )
    print(f"\nSaved 4 figures to {FIG_DIR}/ and full JSON -> {OUT_DIR / 'full_study_statistical_report.json'}")


if __name__ == "__main__":
    main()
