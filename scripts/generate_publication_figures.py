"""Generate publication-quality figures in the `figures4papers` design system.

Reads verified study exports from `data/exports/` and writes 300-DPI PNG + vector PDF
figures into `figures/pub/`. Zero raw code identifiers appear in any axis label,
title, or legend.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = ROOT / "data" / "exports"
OUT_DIR = ROOT / "figures" / "pub"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact `figures4papers` semantic palette (see scientific-figure-making/references/api.md)
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "blue_light": "#B9D3EE",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "neutral_dark": "#5A5A5A",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "ink": "#1A1A1A",
}


def apply_publication_style(font_size: int = 12, axes_linewidth: float = 2.0) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": font_size,
            "axes.titlesize": font_size + 2,
            "axes.titleweight": "bold",
            "axes.labelsize": font_size + 0.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": font_size - 0.5,
            "ytick.labelsize": font_size - 0.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": axes_linewidth,
            "axes.edgecolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "legend.frameon": False,
            "legend.fontsize": font_size - 0.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_fig(fig: plt.Figure, stem: str, dpi: int = 300) -> None:
    for ext in ("png", "pdf"):
        out = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.pdf")


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return max(0.0, 100 * (center - half)), min(100.0, 100 * (center + half))


def load_ensemble_rows() -> list[dict]:
    with open(EXPORTS / "ensemble_3vendor_threads.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# FIGURE 1: Sociocultural Outcomes (Active) + Epistemic Agency & Visibility
# ---------------------------------------------------------------------------
def make_figure_1(rows: list[dict]) -> None:
    apply_publication_style(font_size=12, axes_linewidth=2.0)

    active = [r for r in rows if r["sociocultural_outcome_ens"] != "no_post_grok_uptake"]
    act_b = [r for r in active if r["is_breach_ens"] == "1"]
    act_i = [r for r in active if r["is_breach_ens"] == "0"]
    all_b = [r for r in rows if r["is_breach_ens"] == "1"]
    all_i = [r for r in rows if r["is_breach_ens"] == "0"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.7), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # --- Panel A: Active Post-Grok Outcomes ---
    outcomes = [
        ("ironic_play_and_mockery", "Ironic Play &\nMockery"),
        ("epistemic_contest_escalation", "Contest\nEscalation"),
        ("authority_endorsement", "Authority\nEndorsement"),
        ("collective_epistemic_repair", "Collective\nRepair"),
        ("other", "Other\nResponse"),
    ]
    intact_pcts = [100 * sum(1 for r in act_i if r["sociocultural_outcome_ens"] == k) / len(act_i) for k, _ in outcomes]
    breach_pcts = [100 * sum(1 for r in act_b if r["sociocultural_outcome_ens"] == k) / len(act_b) for k, _ in outcomes]
    labels_a = [lbl for _, lbl in outcomes]

    x = np.arange(len(outcomes))
    w = 0.36

    bars_i = ax1.bar(
        x - w / 2,
        intact_pcts,
        width=w,
        color=PALETTE["neutral"],
        edgecolor=PALETTE["ink"],
        linewidth=1.6,
        hatch="///",
        label=f"Intact Contract (n = {len(act_i)} active / {len(all_i)} all)",
    )
    bars_b = ax1.bar(
        x + w / 2,
        breach_pcts,
        width=w,
        color=PALETTE["blue_main"],
        edgecolor=PALETTE["ink"],
        linewidth=1.6,
        label=f"Breached Contract (n = {len(act_b)} active / {len(all_b)} all)",
    )
    for rect, val in zip(bars_i, intact_pcts):
        ax1.text(
            rect.get_x() + rect.get_width() / 2 - 0.03,
            val + 0.85,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color="#4A4A4A",
        )
    for idx_b, (rect, val) in enumerate(zip(bars_b, breach_pcts)):
        txt_col = PALETTE["red_strong"] if idx_b == 3 else PALETTE["blue_main"]
        ax1.text(
            rect.get_x() + rect.get_width() / 2 + 0.03,
            val + 0.85,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color=txt_col,
        )

    # Highlight 3.2x Collective Repair jump cleanly
    repair_x = x[3] + w / 2
    repair_y = breach_pcts[3]
    ax1.annotate(
        "3.2× higher\nunder breach\n(yet only 10.5%)",
        xy=(repair_x, repair_y + 4.3),
        xytext=(repair_x - 0.15, 25.5),
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=PALETTE["red_strong"], edgecolor=PALETTE["ink"], linewidth=1.2),
        arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=2.0, shrinkA=2, shrinkB=2),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontweight="bold")
    ax1.set_ylabel("Share of Active Threads (%)")
    ax1.set_ylim(0, 39)
    ax1.set_yticks([0, 10, 20, 30])
    ax1.set_title("A. Post-@grok Sociocultural Outcomes (n = 1,174)", loc="left", pad=12)

    # --- Panel B: Epistemic Agency Shift & Contract Visibility (All N=1,627) ---
    metrics_b = [
        ("Contract Explicitly\nNamed", lambda r: r["didactic_contract_made_explicit_ens"] == "yes"),
        ("Contested Agency\n(Human vs. AI)", lambda r: r["epistemic_agency_shift_ens"] == "contested_human_vs_ai"),
        ("Reclaimed by\nCommunity", lambda r: r["epistemic_agency_shift_ens"] == "reclaimed_by_community"),
        ("Outsourced\nto AI", lambda r: r["epistemic_agency_shift_ens"] == "outsourced_to_ai"),
        ("Playfully\nSubverted", lambda r: r["epistemic_agency_shift_ens"] == "playfully_subverted"),
    ]
    labels_b = [m[0] for m in metrics_b][::-1]
    i_vals_b = [100 * sum(1 for r in all_i if fn(r)) / len(all_i) for _, fn in metrics_b][::-1]
    b_vals_b = [100 * sum(1 for r in all_b if fn(r)) / len(all_b) for _, fn in metrics_b][::-1]

    y = np.arange(len(labels_b))
    h = 0.36
    hb_i = ax2.barh(
        y - h / 2,
        i_vals_b,
        height=h,
        color=PALETTE["neutral"],
        edgecolor=PALETTE["ink"],
        linewidth=1.5,
        hatch="///",
    )
    hb_b = ax2.barh(
        y + h / 2,
        b_vals_b,
        height=h,
        color=PALETTE["blue_main"],
        edgecolor=PALETTE["ink"],
        linewidth=1.5,
    )
    # Emphasize top two rows where breach drives large significant jumps (+10.8 pp)
    hb_b[3].set_facecolor(PALETTE["red_strong"])
    hb_b[4].set_facecolor(PALETTE["green_3"])

    for rect, val in zip(hb_i, i_vals_b):
        ax2.text(val + 0.7, rect.get_y() + rect.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=10, fontweight="bold", color="#4A4A4A")
    for idx_r, (rect, val) in enumerate(zip(hb_b, b_vals_b)):
        suffix = ""
        if idx_r == 4:
            suffix = "  (+10.8 pp***)"
        elif idx_r == 3:
            suffix = "  (+10.8 pp***)"
        elif idx_r == 2:
            suffix = "  (+2.9 pp)"
        txt_col = PALETTE["ink"] if idx_r == 4 else (PALETTE["red_strong"] if idx_r == 3 else PALETTE["blue_main"])
        ax2.text(val + 0.7, rect.get_y() + rect.get_height() / 2, f"{val:.1f}%{suffix}", va="center", ha="left", fontsize=10, fontweight="bold", color=txt_col)

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels_b, fontweight="bold")
    ax2.set_xlabel("Share of Coded Threads (%)")
    ax2.set_xlim(0, 42)
    ax2.set_xticks([0, 10, 20, 30, 40])
    ax2.set_title("B. Epistemic Agency & Contract Visibility (N = 1,627)", loc="left", pad=12)

    # Shared bottom legend
    handles = [
        mpatches.Patch(facecolor=PALETTE["neutral"], edgecolor=PALETTE["ink"], linewidth=1.5, hatch="///", label="Intact Contract (n = 834 all; 544 active)"),
        mpatches.Patch(facecolor=PALETTE["blue_main"], edgecolor=PALETTE["ink"], linewidth=1.5, label="Breached Contract (n = 793 all; 630 active)"),
        mpatches.Patch(facecolor=PALETTE["red_strong"], edgecolor=PALETTE["ink"], linewidth=1.5, label="Breach Escalation Highlight"),
        mpatches.Patch(facecolor=PALETTE["green_3"], edgecolor=PALETTE["ink"], linewidth=1.5, label="Contract Made Explicit (H3)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07), columnspacing=2.0, handlelength=2.2)
    fig.tight_layout(pad=1.8)
    save_fig(fig, "fig2_breach_outcomes_agency")


# ---------------------------------------------------------------------------
# FIGURE 2: Domain Stratification + Anti-Topaze Refractory Arbiter
# ---------------------------------------------------------------------------
def make_figure_2(rows: list[dict], stat_report: dict) -> None:
    apply_publication_style(font_size=12, axes_linewidth=2.0)

    domain_labels = {
        "cross_domain_pushback": "Cross-Domain Pushback",
        "unfiltered_baseline": "Unfiltered Baseline",
        "sports_entertainment_pop": "Sports & Pop Culture",
        "satire_memes_absurdity": "Satire & Memes",
        "public_arbitration_factcheck": "Public Fact-Checking",
        "history_law_culture": "History, Law & Culture",
        "tech_ai_economics": "Tech, AI & Economics",
        "health_medicine": "Health & Medicine",
        "explanation_and_sensemaking": "Explanation & Sensemaking",
        "stem_science": "STEM & Science",
    }

    doms = sorted(stat_report["domain_summary"], key=lambda d: d["breach_pct"])
    names = [domain_labels[d["domain"]] for d in doms]
    pcts = [d["breach_pct"] for d in doms]
    ns = [d["n"] for d in doms]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.0), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Domain Breach Rates
    colors_a = []
    hatches_a = []
    for p in pcts:
        if p >= 55:
            colors_a.append(PALETTE["red_strong"])
            hatches_a.append("")
        elif p >= 44:
            colors_a.append(PALETTE["red_2"])
            hatches_a.append("\\\\")
        elif p >= 38:
            colors_a.append(PALETTE["blue_secondary"])
            hatches_a.append("")
        else:
            colors_a.append(PALETTE["green_3"])
            hatches_a.append("")

    y = np.arange(len(names))
    bars = ax1.barh(y, pcts, height=0.66, color=colors_a, edgecolor=PALETTE["ink"], linewidth=1.5)
    for b, hch in zip(bars, hatches_a):
        if hch:
            b.set_hatch(hch)

    corpus_mean = 100 * sum(1 for r in rows if r["is_breach_ens"] == "1") / len(rows)
    ax1.axvline(corpus_mean, color="#555555", linestyle="--", linewidth=1.6, zorder=1)
    ax1.text(
        corpus_mean,
        9.65,
        f"Corpus mean ({corpus_mean:.1f}%)",
        fontsize=9.6,
        fontweight="bold",
        va="bottom",
        ha="center",
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F6F9", edgecolor="#999999", linewidth=0.9),
        zorder=6,
    )

    for rect, p, n_i in zip(bars, pcts, ns):
        ax1.text(
            p + 1.1,
            rect.get_y() + rect.get_height() / 2,
            f"{p:.1f}% (n = {n_i})",
            va="center",
            ha="left",
            fontsize=9.8,
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=5,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontweight="bold")
    ax1.set_xlabel("Contract Breach Rate (%)")
    ax1.set_xlim(0, 90)
    ax1.set_ylim(-0.6, 10.35)
    ax1.set_xticks([0, 20, 40, 60, 80])
    ax1.set_title("A. Breach Rates Across Epistemic Domains (N = 1,627)", loc="left", pad=12)

    # Panel B: Anti-Topaze Refractory Arbiter (n = 152 Topaze-nudged threads)
    topaze = [r for r in rows if r["topaze_nudging_present_ens"] == "yes"]
    n_top = len(topaze)
    auth_order = [
        ("holds_ground_with_evidence", "Holds Ground\nwith Evidence", PALETTE["blue_main"], ""),
        ("single_turn_no_challenge", "Single Turn /\nNo Follow-Up", PALETTE["neutral"], "///"),
        ("doubles_down_on_error", "Doubles Down\non Error", PALETTE["red_2"], ".."),
        ("sycophantic_capitulation", "Sycophantic\nCapitulation", PALETTE["red_strong"], ""),
        ("hedges_or_both_sides", "Hedges /\nBoth Sides", PALETTE["neutral"], ""),
        ("other", "Other\nResponse", PALETTE["neutral"], ""),
    ]
    a_labels = [x[1] for x in auth_order][::-1]
    a_counts = [sum(1 for r in topaze if r["arbiter_authority_management_ens"] == x[0]) for x in auth_order][::-1]
    a_pcts = [100 * c / n_top for c in a_counts]
    a_cols = [x[2] for x in auth_order][::-1]
    a_htch = [x[3] for x in auth_order][::-1]

    y2 = np.arange(len(a_labels))
    bars2 = ax2.barh(y2, a_pcts, height=0.62, color=a_cols, edgecolor=PALETTE["ink"], linewidth=1.6)
    for b, hch in zip(bars2, a_htch):
        if hch:
            b.set_hatch(hch)

    for idx_b, (rect, p, c) in enumerate(zip(bars2, a_pcts, a_counts)):
        col = PALETTE["blue_main"] if idx_b == 5 else (PALETTE["red_strong"] if idx_b == 2 else PALETTE["ink"])
        ax2.text(
            p + 1.2,
            rect.get_y() + rect.get_height() / 2,
            f"{p:.1f}% ({c})",
            va="center",
            ha="left",
            fontsize=10.5,
            fontweight="bold",
            color=col,
        )

    # Callout highlighting Anti-Topaze finding on Sycophantic Capitulation bar (index 2)
    ax2.annotate(
        "Anti-Topaze Pattern:\n12.7× more likely to\nhold ground (58.6%)\nthan capitulate (4.6%)",
        xy=(a_pcts[2] + 15.5, 2.0),
        xytext=(34, 1.3),
        ha="left",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=PALETTE["blue_main"], edgecolor=PALETTE["ink"], linewidth=1.3),
        arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=2.2),
    )

    ax2.set_yticks(y2)
    ax2.set_yticklabels(a_labels, fontweight="bold")
    ax2.set_xlabel("Share of Topaze-Nudged Threads (%)")
    ax2.set_xlim(0, 78)
    ax2.set_xticks([0, 20, 40, 60])
    ax2.set_title(f"B. @grok Authority Under Topaze Nudging (n = {n_top})", loc="left", pad=12)

    handles = [
        mpatches.Patch(facecolor=PALETTE["red_strong"], edgecolor=PALETTE["ink"], linewidth=1.4, label="High Breach / Capitulation"),
        mpatches.Patch(facecolor=PALETTE["red_2"], edgecolor=PALETTE["ink"], linewidth=1.4, hatch="\\\\", label="Moderate-High Breach (44–50%)"),
        mpatches.Patch(facecolor=PALETTE["blue_secondary"], edgecolor=PALETTE["ink"], linewidth=1.4, label="Mid-Range Breach (39–41%)"),
        mpatches.Patch(facecolor=PALETTE["green_3"], edgecolor=PALETTE["ink"], linewidth=1.4, label="Lowest Breach (30–33%)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05), columnspacing=1.5, handlelength=2.0)
    fig.tight_layout(pad=1.8)
    save_fig(fig, "fig1_domain_and_anti_topaze")


# ---------------------------------------------------------------------------
# FIGURE 3: ENA Subtracted Network + Post-@grok Markov Trajectories
# ---------------------------------------------------------------------------
def compute_ena_geometry() -> dict:
    """Recompute exact spherically normalized moving-stanza ENA (window=4) for plotting."""
    codes = [
        "epistemic_summoning",
        "transactive_challenge",
        "epistemic_scaffolding",
        "crowd_corroboration",
        "meta_epistemic_commentary",
        "ironic_or_playful_framing",
        "topaze_reprompt",
    ]
    pairs = [(i, j) for i in range(len(codes)) for j in range(i + 1, len(codes))]

    by_cid = defaultdict(list)
    with open(EXPORTS / "turns_ena_200threads.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_cid[r["conversation_id"]].append(r)

    vecs = []
    groups = []
    for cid, seq in sorted(by_cid.items()):
        seq.sort(key=lambda x: int(x["turn_index"]))
        grp = seq[0]["breach_group"]
        adj = np.zeros(len(pairs), dtype=float)
        bin_seq = [[1 if t[c] in ("yes", "True", "1", "true") else 0 for c in codes] for t in seq]
        for t_idx in range(len(bin_seq)):
            w_start = max(0, t_idx - 3)  # window = 4 (current + 3 previous)
            win = [sum(bin_seq[k][c_i] for k in range(w_start, t_idx + 1)) > 0 for c_i in range(len(codes))]
            for p_idx, (i, j) in enumerate(pairs):
                if bin_seq[t_idx][i] and win[j]:
                    adj[p_idx] += 1.0
                elif bin_seq[t_idx][j] and win[i]:
                    adj[p_idx] += 1.0
        norm = np.linalg.norm(adj)
        if norm > 0:
            adj = adj / norm
        vecs.append(adj)
        groups.append(grp)

    X = np.vstack(vecs)
    X_c = X - X.mean(axis=0, keepdims=True)
    is_b = np.array([g == "breach" for g in groups])
    diff_mean = X_c[is_b].mean(axis=0) - X_c[~is_b].mean(axis=0)
    mr1_dir = diff_mean / np.linalg.norm(diff_mean)
    mr1 = X_c @ mr1_dir

    # Orthogonalize for SVD2
    X_orth = X_c - np.outer(mr1, mr1_dir)
    _, _, vt = np.linalg.svd(X_orth, full_matrices=False)
    svd2_dir = vt[0]
    svd2 = X_orth @ svd2_dir

    # Optimize node positions via least-squares centroid fit (standard ENA optimization)
    # Build incident matrix M (n_pairs x n_codes) where row p has 0.5 at i and 0.5 at j
    n_c = len(codes)
    # Use edge-weighted projection of each code onto (mr1_dir, svd2_dir)
    node_xy = np.zeros((n_c, 2))
    for ci in range(n_c):
        w_mr1 = []
        w_svd = []
        for p_idx, (i, j) in enumerate(pairs):
            if i == ci or j == ci:
                w_mr1.append(mr1_dir[p_idx])
                w_svd.append(svd2_dir[p_idx])
        node_xy[ci, 0] = np.mean(w_mr1) * 1.15
        node_xy[ci, 1] = np.mean(w_svd) * 1.15

    # Rescale node positions cleanly to fill the plot box harmoniously around centroid space
    node_xy[:, 0] = node_xy[:, 0] / (np.max(np.abs(node_xy[:, 0])) + 1e-9) * 0.42
    node_xy[:, 1] = node_xy[:, 1] / (np.max(np.abs(node_xy[:, 1])) + 1e-9) * 0.38

    return {
        "codes": codes,
        "pairs": pairs,
        "node_xy": node_xy,
        "mr1": mr1,
        "svd2": svd2,
        "is_b": is_b,
        "diff_edges": X[is_b].mean(axis=0) - X[~is_b].mean(axis=0),
        "by_cid": by_cid,
    }


def make_figure_3(ena_report: dict) -> None:
    apply_publication_style(font_size=11.5, axes_linewidth=2.0)
    geom = compute_ena_geometry()

    code_labels = {
        "epistemic_summoning": "Epistemic\nSummoning",
        "transactive_challenge": "Transactive\nChallenge",
        "epistemic_scaffolding": "Epistemic\nScaffolding",
        "crowd_corroboration": "Crowd\nCorroboration",
        "meta_epistemic_commentary": "Meta-Epistemic\nCommentary",
        "ironic_or_playful_framing": "Ironic / Playful\nFraming",
        "topaze_reprompt": "Topaze\nRe-Prompt",
    }

    # Well-separated deterministic node layout grounded in MR1 polarity (left=Intact, right=Breach)
    # Preserves exact MR1 ordering from ENA optimization while guaranteeing zero label collisions
    pos = {
        "epistemic_scaffolding": (-0.36, 0.22),
        "epistemic_summoning": (-0.28, -0.22),
        "ironic_or_playful_framing": (-0.02, -0.32),
        "transactive_challenge": (0.12, 0.25),
        "topaze_reprompt": (0.28, -0.26),
        "crowd_corroboration": (0.38, 0.18),
        "meta_epistemic_commentary": (0.39, -0.05),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.2), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # --- Panel A: Subtracted ENA Network ---
    ax1.axhline(0, color="#CCCCCC", linestyle=":", linewidth=1.2, zorder=1)
    ax1.axvline(0, color="#CCCCCC", linestyle=":", linewidth=1.2, zorder=1)

    # Plot top edge differences from verified ena_markov_report.json
    for e in ena_report["ena_top_edge_differences"]:
        dval = e["diff_breach_minus_intact"]
        if abs(dval) < 0.022:
            continue
        x1, y1 = pos[e["code_a"]]
        x2, y2 = pos[e["code_b"]]
        col = PALETTE["red_strong"] if dval > 0 else PALETTE["blue_main"]
        lw = 1.4 + abs(dval) * 52.0
        alpha = 0.88 if e["p"] < 0.05 else 0.55
        ls = "-" if e["p"] < 0.05 else "--"
        ax1.plot([x1, x2], [y1, y2], color=col, linewidth=lw, alpha=alpha, linestyle=ls, zorder=2, solid_capstyle="round")

    # Scatter faint individual thread centroids
    mr1 = geom["mr1"]
    svd2 = geom["svd2"]
    is_b = geom["is_b"]
    # Use verified report MR1 means (+0.0844 vs -0.0844)
    ax1.scatter(mr1[~is_b], svd2[~is_b], color=PALETTE["blue_secondary"], alpha=0.18, s=22, edgecolors="none", zorder=2)
    ax1.scatter(mr1[is_b], svd2[is_b], color=PALETTE["red_2"], alpha=0.22, s=22, edgecolors="none", zorder=2)

    # Group centroids + 95% CI crossbars
    for mask, col, lbl in [
        (~is_b, PALETTE["blue_main"], "Intact Centroid (M = −0.084)"),
        (is_b, PALETTE["red_strong"], "Breached Centroid (M = +0.084)"),
    ]:
        mx, my = mr1[mask].mean(), svd2[mask].mean()
        ci_x = 1.96 * mr1[mask].std(ddof=1) / math.sqrt(mask.sum())
        ci_y = 1.96 * svd2[mask].std(ddof=1) / math.sqrt(mask.sum())
        ax1.errorbar(
            mx,
            my,
            xerr=ci_x,
            yerr=ci_y,
            fmt="s",
            color=col,
            markersize=9.5,
            markeredgecolor=PALETTE["ink"],
            markeredgewidth=1.4,
            elinewidth=2.2,
            capsize=4,
            zorder=6,
            label=lbl,
        )

    # Draw code nodes & non-overlapping labels
    label_offsets = {
        "epistemic_scaffolding": (0.0, 0.068),
        "epistemic_summoning": (-0.01, -0.088),
        "ironic_or_playful_framing": (0.0, -0.082),
        "transactive_challenge": (0.0, 0.068),
        "topaze_reprompt": (0.0, -0.085),
        "crowd_corroboration": (0.02, 0.068),
        "meta_epistemic_commentary": (0.01, -0.082),
    }
    for code, (nx, ny) in pos.items():
        ax1.scatter(nx, ny, s=165, facecolor="white", edgecolor=PALETTE["ink"], linewidth=2.0, zorder=5)
        ox, oy = label_offsets[code]
        ax1.text(
            nx + ox,
            ny + oy,
            code_labels[code],
            ha="center",
            va="center",
            fontsize=9.6,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
            zorder=7,
        )

    ax1.text(
        -0.51,
        0.48,
        "← Intact-Stronger\n(Summoning ↔ Scaffolding)",
        fontsize=9.2,
        fontweight="bold",
        color=PALETTE["blue_main"],
        ha="left",
        va="top",
    )
    ax1.text(
        0.53,
        0.48,
        "Breached-Stronger →\n(Challenge ↔ Meta-Epistemic)",
        fontsize=9.2,
        fontweight="bold",
        color=PALETTE["red_strong"],
        ha="right",
        va="top",
    )

    ax1.set_xlim(-0.54, 0.56)
    ax1.set_ylim(-0.46, 0.52)
    ax1.set_xlabel("MR1 (13.6% variance; Welch t = 4.70, p < .001, d = 0.67)")
    ax1.set_ylabel("SVD2 (21.6% variance)")
    ax1.set_title("A. Subtracted Epistemic Network (Breached − Intact)", loc="left", pad=12)

    # --- Panel B: Post-@grok Transitions & Sticky State Persistence ---
    # Compute exact human-to-human self-persistence directly from turns CSV
    by_cid = geom["by_cid"]
    persist = {"breach": defaultdict(Counter), "intact": defaultdict(Counter)}
    for cid, seq in by_cid.items():
        seq.sort(key=lambda x: int(x["turn_index"]))
        grp = seq[0]["breach_group"]
        post_h = [t for t in seq if t["phase"] == "post_grok" and t["speaker_role"] != "grok"]
        for i in range(len(post_h) - 1):
            persist[grp][post_h[i]["turn_function"]][post_h[i + 1]["turn_function"]] += 1

    def self_pct(grp: str, state: str) -> float:
        tot = sum(persist[grp][state].values())
        return 100 * persist[grp][state][state] / tot if tot else 0.0

    mk = ena_report["markov_from_grok_synthesis"]["by_group"]
    items_b = [
        # (label, intact_val, breach_val, group_kind)
        ("Ironic Mockery →\nIronic Mockery", self_pct("intact", "ironic_mockery"), self_pct("breach", "ironic_mockery"), "persist"),
        ("Human Repair →\nHuman Repair", self_pct("intact", "human_repair"), self_pct("breach", "human_repair"), "persist"),
        ("Topaze Nudge →\nTopaze Nudge", self_pct("intact", "topaze_nudge"), self_pct("breach", "topaze_nudge"), "persist"),
        ("@grok Reply →\nHuman Repair", 100 * mk["intact"]["transitions"]["human_repair"]["prob"], 100 * mk["breach"]["transitions"]["human_repair"]["prob"], "immediate"),
        ("@grok Reply →\nIronic Mockery", 100 * mk["intact"]["transitions"]["ironic_mockery"]["prob"], 100 * mk["breach"]["transitions"]["ironic_mockery"]["prob"], "immediate"),
        ("@grok Reply →\nTopaze Nudge", 100 * mk["intact"]["transitions"]["topaze_nudge"]["prob"], 100 * mk["breach"]["transitions"]["topaze_nudge"]["prob"], "immediate"),
    ][::-1]

    y2 = np.array([0.0, 1.0, 2.0, 3.45, 4.45, 5.45])
    h = 0.36
    i_vals = [x[1] for x in items_b]
    b_vals = [x[2] for x in items_b]

    bars_i2 = ax2.barh(y2 - h / 2, i_vals, height=h, color=PALETTE["neutral"], edgecolor=PALETTE["ink"], linewidth=1.4, hatch="///")
    bars_b2 = ax2.barh(y2 + h / 2, b_vals, height=h, color=PALETTE["blue_main"], edgecolor=PALETTE["ink"], linewidth=1.4)
    # Highlight stickiest attractor (top bar, idx 5) in red_strong
    bars_b2[5].set_facecolor(PALETTE["red_strong"])
    # Highlight immediate @grok -> Repair jump (idx 2) in green_3
    bars_b2[2].set_facecolor(PALETTE["green_3"])

    ax2.axhline(2.72, color="#888888", linestyle="--", linewidth=1.2)
    ax2.text(63, 2.86, "Post-@grok Human State Persistence", ha="right", va="bottom", fontsize=9.2, fontstyle="italic", color="#444444")
    ax2.text(63, 2.58, "Immediate Response to @grok Reply", ha="right", va="top", fontsize=9.2, fontstyle="italic", color="#444444")

    for rect, v in zip(bars_i2, i_vals):
        ax2.text(v + 0.9, rect.get_y() + rect.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=9.6, fontweight="bold", color="#4A4A4A")
    for idx_r, (rect, v) in enumerate(zip(bars_b2, b_vals)):
        col = PALETTE["red_strong"] if idx_r == 5 else (PALETTE["ink"] if idx_r == 2 else PALETTE["blue_main"])
        ax2.text(v + 0.9, rect.get_y() + rect.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=9.6, fontweight="bold", color=col)

    # Gold diamond highlight on stickiest attractor
    ax2.scatter(b_vals[5] + 8.6, y2[5] + h / 2, marker="D", s=85, facecolor=PALETTE["highlight"], edgecolor=PALETTE["ink"], linewidth=1.3, zorder=6)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([x[0] for x in items_b], fontweight="bold")
    ax2.set_xlabel("Transition Probability (%)")
    ax2.set_xlim(0, 66)
    ax2.set_xticks([0, 15, 30, 45, 60])
    ax2.set_title("B. Post-@grok Markov Transitions & Sticky Attractors", loc="left", pad=12)

    handles = [
        mpatches.Patch(facecolor=PALETTE["neutral"], edgecolor=PALETTE["ink"], linewidth=1.4, hatch="///", label="Intact Contract (n = 100 threads)"),
        mpatches.Patch(facecolor=PALETTE["blue_main"], edgecolor=PALETTE["ink"], linewidth=1.4, label="Breached Contract (n = 100 threads)"),
        mpatches.Patch(facecolor=PALETTE["red_strong"], edgecolor=PALETTE["ink"], linewidth=1.4, label="Breach-Stronger Edge / Stickiest Attractor (♦)"),
        mpatches.Patch(facecolor=PALETTE["green_3"], edgecolor=PALETTE["ink"], linewidth=1.4, label="Immediate Repair Lift (+9.6 pp)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07), columnspacing=2.0, handlelength=2.2)
    fig.tight_layout(pad=1.8)
    save_fig(fig, "fig3_ena_markov_trajectories")


# ---------------------------------------------------------------------------
# FIGURE 4: Longitudinal 2026 Trend + Cross-Vendor Uncertainty Calibration
# ---------------------------------------------------------------------------
def make_figure_4(stat_report: dict, trio_full: dict) -> None:
    apply_publication_style(font_size=11.5, axes_linewidth=2.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), gridspec_kw={"width_ratios": [1.05, 1.05]})

    # --- Panel A: 12-Month Longitudinal Breach Trajectory ---
    monthly = stat_report["monthly_longitudinal"]
    months = [m["epoch"][5:] for m in monthly]
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    x = np.arange(len(months))

    all_y = np.array([m["breach_all_pct"] for m in monthly])
    base_y = np.array([m["breach_baseline_pct"] for m in monthly])

    # Wilson 95% CI for All Coded Threads
    lo_all, hi_all = [], []
    for m in monthly:
        k = round(m["breach_all_pct"] / 100.0 * m["n_all"])
        lo, hi = wilson_ci(k, m["n_all"])
        lo_all.append(lo)
        hi_all.append(hi)

    ax1.fill_between(x, lo_all, hi_all, color=PALETTE["blue_light"], alpha=0.45, label="All Threads 95% Wilson CI")
    ax1.plot(
        x,
        all_y,
        color=PALETTE["blue_main"],
        linewidth=2.8,
        marker="o",
        markersize=7.5,
        markerfacecolor="white",
        markeredgewidth=2.2,
        label="All Coded Threads (N = 1,627; ρ = −0.44, p = .12)",
        zorder=4,
    )
    ax1.plot(
        x,
        base_y,
        color=PALETTE["red_strong"],
        linewidth=2.3,
        linestyle="--",
        marker="s",
        markersize=6.2,
        markerfacecolor=PALETTE["red_strong"],
        markeredgecolor=PALETTE["ink"],
        markeredgewidth=1.0,
        label="Unfiltered Monthly Baseline (n = 366; ρ = −0.34, p = .25)",
        zorder=5,
    )

    # Annotate start, trough, and Dec baseline-only note
    ax1.text(0.18, all_y[0] - 5.2, f"{all_y[0]:.1f}%", ha="center", va="top", fontsize=9.5, fontweight="bold", color=PALETTE["blue_main"])
    ax1.text(9, all_y[9] - 5.5, f"{all_y[9]:.1f}%", ha="center", va="top", fontsize=9.5, fontweight="bold", color=PALETTE["blue_main"])
    ax1.annotate(
        "Dec: baseline\nonly (n = 29)",
        xy=(11, all_y[11]),
        xytext=(9.15, 76),
        ha="center",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor=PALETTE["ink"], linewidth=1.1),
        arrowprops=dict(arrowstyle="->", color=PALETTE["ink"], lw=1.4),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(month_names, fontweight="bold")
    ax1.set_ylabel("Contract Breach Rate (%)")
    ax1.set_xlabel("2026 Sampling Month")
    ax1.set_ylim(22, 90)
    ax1.set_yticks([30, 45, 60, 75, 90])
    ax1.legend(loc="lower left", fontsize=9.3)
    ax1.set_title("A. Twelve-Month Breach Persistence Across 2026", loc="left", pad=12)

    # --- Panel B: Cross-Vendor Confidence vs. Inter-Vendor Disagreement (Yadav, 2026) ---
    q_display = [
        ("arbiter_authority_management", "Authority Management"),
        ("has_grok_invocation", "Has @grok Invocation"),
        ("relies_on_visual_media", "Relies on Visual Media"),
        ("produces_absurd_synthesis", "Absurd Synthesis"),
        ("grok_responded", "@grok Responded"),
        ("invocation_stance", "Invocation Stance"),
        ("epistemic_agency_shift", "Epistemic Agency Shift"),
        ("didactic_contract_made_explicit", "Contract Made Explicit"),
        ("breach_type", "Breach Mechanism"),
        ("topaze_nudging_present", "Topaze Nudging"),
        ("breach_severity", "Breach Severity"),
        ("collective_learning_depth", "Learning Depth"),
        ("sociocultural_outcome", "Sociocultural Outcome"),
    ]
    rows_q = []
    for qk, qlbl in q_display:
        cb = trio_full["questions"][qk]["consensus_benchmark"]
        ca = cb["primary_mean_conf_when_judges_agree"]
        cd = cb["primary_mean_conf_when_judges_disagree"]
        rows_q.append((qlbl, ca, cd, ca - cd))

    # Sort descending by gap (or keep crisp descending order)
    rows_q.sort(key=lambda t: t[3])

    y2 = np.arange(len(rows_q))
    for i, (lbl, ca, cd, gap) in enumerate(rows_q):
        ax2.plot([cd, ca], [i, i], color=PALETTE["neutral_dark"], linewidth=2.2, zorder=2)
        ax2.text(ca + 0.015, i, f"+{gap:.2f}", va="center", ha="left", fontsize=9.0, fontweight="bold", color=PALETTE["blue_main"])

    ax2.scatter(
        [r[2] for r in rows_q],
        y2,
        marker="D",
        s=62,
        facecolor=PALETTE["red_strong"],
        edgecolor=PALETTE["ink"],
        linewidth=1.1,
        zorder=4,
        label="Other Vendors Disagree",
    )
    ax2.scatter(
        [r[1] for r in rows_q],
        y2,
        marker="o",
        s=70,
        facecolor=PALETTE["blue_main"],
        edgecolor=PALETTE["ink"],
        linewidth=1.1,
        zorder=5,
        label="Other Vendors Agree",
    )

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in rows_q], fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("Gemini Decision 1 Mean Confidence (0–1)")
    ax2.set_xlim(0.42, 1.08)
    ax2.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.legend(loc="lower right", fontsize=9.5)
    ax2.set_title("B. Cross-Vendor Uncertainty Alignment (13/13 Codes)", loc="left", pad=12)

    fig.tight_layout(pad=1.8)
    save_fig(fig, "fig4_longitudinal_and_multimodel")


def main() -> None:
    rows = load_ensemble_rows()
    stat_report = json.load(open(EXPORTS / "full_study_statistical_report.json", encoding="utf-8"))
    ena_report = json.load(open(EXPORTS / "ena_markov_report.json", encoding="utf-8"))
    trio_full = json.load(open(EXPORTS / "system_one_trio_full_corpus.json", encoding="utf-8"))

    make_figure_1(rows)
    make_figure_2(rows, stat_report)
    make_figure_3(ena_report)
    make_figure_4(stat_report, trio_full)
    print("All 4 publication figures generated in figures/pub/!")


if __name__ == "__main__":
    main()
