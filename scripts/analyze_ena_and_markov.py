"""Epistemic Network Analysis (Moving Stanza Window ENA) & First-Order Markov Trajectory Analysis.

Analyzes the stratified 200-thread active multi-turn ENA sub-corpus (100 breached + 100 intact,
~2,459 focal turns) coded by both Google `gemini-decision-1` and OpenAI `gpt-6-luna`.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from grok_didactic.analysis import cohens_kappa, hard_label_from_answer, krippendorffs_alpha_nominal
from grok_didactic.config import load_codebook
from grok_didactic.db import StudyDatabase
from grok_didactic.twitter_client import extract_focal_grok_subgraph, reconstruct_thread_tree

OUT_DIR = Path("data/exports")
FIG_DIR = Path("figures")
PANEL_JSON = OUT_DIR / "ena_200_panel.json"

ENA_CODES = [
    "epistemic_summoning",
    "transactive_challenge",
    "epistemic_scaffolding",
    "crowd_corroboration",
    "meta_epistemic_commentary",
    "ironic_or_playful_framing",
    "topaze_reprompt",
]

SHORT_LABELS = {
    "epistemic_summoning": "Summon\n@grok",
    "transactive_challenge": "Transactive\nChallenge",
    "epistemic_scaffolding": "Epistemic\nScaffolding",
    "crowd_corroboration": "Crowd\nCorroboration",
    "meta_epistemic_commentary": "Meta-Epistemic\nNorms",
    "ironic_or_playful_framing": "Ironic /\nPlayful",
    "topaze_reprompt": "Topaze\nRe-Prompt",
}


def welch_t_d(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    if len(x) < 2 or len(y) < 2:
        return 0.0, 1.0, 0.0
    vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    se = math.sqrt(vx / len(x) + vy / len(y))
    t = float((np.mean(x) - np.mean(y)) / se) if se > 0 else 0.0
    p = math.erfc(abs(t) / math.sqrt(2.0))
    pooled = math.sqrt(((len(x) - 1) * vx + (len(y) - 1) * vy) / max(1, len(x) + len(y) - 2))
    d = float((np.mean(x) - np.mean(y)) / pooled) if pooled > 0 else 0.0
    return t, p, d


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


def main() -> None:
    cb, _ = load_codebook("codebooks/didactic_contract_v2.yaml")
    panel = json.loads(PANEL_JSON.read_text(encoding="utf-8"))
    panel_by_cid = {p["conversation_id"]: p for p in panel}

    with StudyDatabase("data/study.sqlite") as db:
        turn_decs = db.get_decisions(unit_type="turn", codebook_hash=cb.sha256, status="ok")
        by_model: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
        for d in turn_decs:
            if d["conversation_id"] in panel_by_cid:
                by_model[d["model"]][(d["conversation_id"], d["tweet_id"])] = d

        # 1. Cross-Vendor Turn-Level Reliability (gemini-decision-1 vs gpt-6-luna)
        g_map = by_model.get("gemini-decision-1", {})
        o_map = by_model.get("gpt-6-luna", {})
        common_turns = sorted(set(g_map.keys()) & set(o_map.keys()))

        print(f"=== 1. CROSS-VENDOR TURN-LEVEL RELIABILITY (N_turns = {len(common_turns)}) ===")
        turn_irr: dict[str, Any] = {}
        for qk in cb.turn_questions:
            gl = [hard_label_from_answer(g_map[k]["answers"].get(qk, {})) for k in common_turns]
            ol = [hard_label_from_answer(o_map[k]["answers"].get(qk, {})) for k in common_turns]
            acc = sum(a == b for a, b in zip(gl, ol)) / len(gl) if gl else 0.0
            kap = cohens_kappa(gl, ol)
            alp = krippendorffs_alpha_nominal([gl, ol])
            turn_irr[qk] = {
                "exact_agreement": round(acc, 4),
                "cohens_kappa": round(kap, 4) if kap is not None else None,
                "krippendorff_alpha": round(alp, 4) if alp is not None else None,
            }
            print(f"  {qk:28s} | exact={acc:.3f} | kappa={kap:.3f} | alpha={alp:.3f}")

        # 2. Build Turn-Level ENA Dataset (using dual-vendor average probability / Gemini primary fallback)
        #    and Moving Stanza Window (window=4) co-occurrence vectors per thread!
        pairs = list(combinations(ENA_CODES, 2))
        pair_idx = {p: i for i, p in enumerate(pairs)}

        ena_rows: list[dict[str, Any]] = []
        thread_vectors: list[np.ndarray] = []
        thread_groups: list[int] = []  # 1 = breach, 0 = intact
        thread_cids: list[str] = []

        # Markov transition counters
        trans_all: dict[tuple[str, str, str], int] = Counter()
        trans_post_grok: dict[tuple[str, str, str], int] = Counter()
        post_grok_code_prev: dict[str, Counter[str]] = defaultdict(Counter)
        post_grok_turn_totals: Counter[str] = Counter()

        WINDOW_SIZE = 4

        for item in panel:
            cid = item["conversation_id"]
            bgroup = "breach" if item["is_breach_ens"] else "intact"
            focal = extract_focal_grok_subgraph(reconstruct_thread_tree(db.get_thread_tweets(cid)))

            turn_bin_matrix: list[list[int]] = []
            prev_move: str | None = None
            prev_phase: str | None = None

            for ot in focal:
                tid = str(ot.tweet["tweet_id"])
                key = (cid, tid)
                gd = g_map.get(key)
                od = o_map.get(key)
                if not gd and not od:
                    continue

                # Combine calibrated probabilities across Google & OpenAI when both exist
                row: dict[str, Any] = {
                    "conversation_id": cid,
                    "domain": item["domain"],
                    "epoch": item["epoch"],
                    "breach_group": bgroup,
                    "turn_index": ot.turn_index,
                    "tweet_id": tid,
                    "depth": ot.depth,
                    "phase": ot.phase,
                    "speaker_role": "grok" if ot.tweet["is_grok"] else "human",
                    "author_username": ot.tweet["author_username"],
                    "text": ot.tweet["text"],
                }

                bin_vec: list[int] = []
                for code in ENA_CODES:
                    probs = []
                    if gd and code in gd["answers"]:
                        probs.append(float(gd["answers"][code]["noul"]))
                    if od and code in od["answers"]:
                        probs.append(float(od["answers"][code]["noul"]))
                    mean_p = float(np.mean(probs)) if probs else 0.0
                    val = 1 if mean_p >= 0.5 else 0
                    row[code] = val
                    row[f"{code}_prob"] = round(mean_p, 4)
                    bin_vec.append(val)
                    if ot.phase == "post_grok" and val == 1:
                        post_grok_code_prev[bgroup][code] += 1

                if ot.phase == "post_grok":
                    post_grok_turn_totals[bgroup] += 1

                # Turn function (prefer gemini-decision-1 multimodal, fallback to gpt-6-luna; tie-break by confidence)
                if gd and od:
                    ga = gd["answers"].get("turn_function", {})
                    oa = od["answers"].get("turn_function", {})
                    if ga.get("choice") == oa.get("choice"):
                        move = str(ga.get("choice", "other"))
                    else:
                        move = str(
                            ga.get("choice", "other")
                            if float(ga.get("confidence", 0.0)) >= float(oa.get("confidence", 0.0))
                            else oa.get("choice", "other")
                        )
                elif gd:
                    move = str(gd["answers"].get("turn_function", {}).get("choice", "other"))
                else:
                    move = str(od["answers"].get("turn_function", {}).get("choice", "other"))

                # Enforce structural role grounding: @grok turns are always grok_synthesis
                if ot.tweet["is_grok"]:
                    move = "grok_synthesis"

                row["turn_function"] = move
                ena_rows.append(row)
                turn_bin_matrix.append(bin_vec)

                if prev_move is not None:
                    trans_all[(bgroup, prev_move, move)] += 1
                    if prev_move == "grok_synthesis" or ot.phase == "post_grok":
                        trans_post_grok[(bgroup, prev_move, move)] += 1
                prev_move = move
                prev_phase = ot.phase

            # Moving Stanza Window (Siebert-Evenstone et al., 2017):
            # For each turn t, connect active codes in t with active codes in t and the preceding (WINDOW_SIZE - 1) turns
            adj = np.zeros(len(pairs), dtype=float)
            for t_idx in range(len(turn_bin_matrix)):
                cur = turn_bin_matrix[t_idx]
                w_start = max(0, t_idx - (WINDOW_SIZE - 1))
                # Accumulate presence across window excluding current for cross-turn, plus within-turn
                window_union = np.zeros(len(ENA_CODES), dtype=int)
                for w_i in range(w_start, t_idx + 1):
                    for c_i, v in enumerate(turn_bin_matrix[w_i]):
                        if v:
                            window_union[c_i] = 1
                # Co-occurrence between any code active in current turn and any other code in stanza window
                for i in range(len(ENA_CODES)):
                    if not cur[i]:
                        continue
                    for j in range(len(ENA_CODES)):
                        if i == j or not window_union[j]:
                            continue
                        a, b = (ENA_CODES[i], ENA_CODES[j]) if i < j else (ENA_CODES[j], ENA_CODES[i])
                        adj[pair_idx[(a, b)]] += 1.0

            norm = float(np.linalg.norm(adj))
            if norm > 0:
                adj = adj / norm
            thread_vectors.append(adj)
            thread_groups.append(item["is_breach_ens"])
            thread_cids.append(cid)

    # Save rENA-ready CSV
    ena_csv = OUT_DIR / "turns_ena_200threads.csv"
    with ena_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ena_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ena_rows)
    print(f"\nSaved rENA-ready turn dataset -> {ena_csv} ({len(ena_rows)} coded focal turns)")

    # 3. Post-@grok Turn Code Prevalence (Breached vs Intact)
    print("\n=== 2. POST-@GROK HUMAN TURN CODE PREVALENCE (BREACHED vs INTACT) ===")
    post_code_stats = {}
    for code in ENA_CODES:
        cb_n = post_grok_code_prev["breach"][code]
        ci_n = post_grok_code_prev["intact"][code]
        tb = post_grok_turn_totals["breach"]
        ti = post_grok_turn_totals["intact"]
        mat = np.array([[cb_n, tb - cb_n], [ci_n, ti - ci_n]], dtype=int)
        chi2, _, p, v = chi2_test(mat)
        post_code_stats[code] = {
            "breach_pct": round(100 * cb_n / tb, 1),
            "intact_pct": round(100 * ci_n / ti, 1),
            "chi2": round(chi2, 2),
            "p": p,
            "cramers_v": round(v, 3),
        }
        print(
            f"  {code:28s} | Breach: {100*cb_n/tb:5.1f}% ({cb_n:3d}/{tb}) | "
            f"Intact: {100*ci_n/ti:5.1f}% ({ci_n:3d}/{ti}) | chi2={chi2:6.2f}, p={p:.3g}"
        )

    # 4. Epistemic Network Analysis: Means Rotation (MR1) + SVD2 + Edge Differences
    X = np.vstack(thread_vectors)  # shape (N_threads, 21)
    y = np.asarray(thread_groups, dtype=int)
    X_centered = X - np.mean(X, axis=0, keepdims=True)

    mean_br = np.mean(X_centered[y == 1], axis=0)
    mean_in = np.mean(X_centered[y == 0], axis=0)
    mr1_axis = mean_br - mean_in
    mr1_norm = float(np.linalg.norm(mr1_axis))
    mr1_unit = mr1_axis / mr1_norm if mr1_norm > 0 else np.zeros_like(mr1_axis)

    mr1_scores = X_centered @ mr1_unit
    # Project residual orthogonal to MR1 and take top singular vector (SVD2)
    X_resid = X_centered - np.outer(mr1_scores, mr1_unit)
    _, svals, vt = np.linalg.svd(X_resid, full_matrices=False)
    svd2_unit = vt[0]
    svd2_scores = X_resid @ svd2_unit

    total_var = float(np.sum(X_centered ** 2))
    mr1_var_pct = 100.0 * float(np.sum(mr1_scores ** 2)) / total_var if total_var > 0 else 0.0
    svd2_var_pct = 100.0 * float(np.sum(svd2_scores ** 2)) / total_var if total_var > 0 else 0.0

    t_mr1, p_mr1, d_mr1 = welch_t_d(mr1_scores[y == 1], mr1_scores[y == 0])
    print("\n=== 3. EPISTEMIC NETWORK ANALYSIS (MOVING STANZA WINDOW = 4, SPHERICALLY NORMALIZED) ===")
    print(
        f"  MR1 (Means Rotation): Breach mean={np.mean(mr1_scores[y==1]):+.3f} (SD={np.std(mr1_scores[y==1], ddof=1):.3f}) "
        f"vs Intact mean={np.mean(mr1_scores[y==0]):+.3f} (SD={np.std(mr1_scores[y==0], ddof=1):.3f})"
    )
    print(f"  Welch t = {t_mr1:.3f}, p = {p_mr1:.4g}, Cohen's d = {d_mr1:.3f} | Var explained: MR1={mr1_var_pct:.1f}%, SVD2={svd2_var_pct:.1f}%")

    edge_diffs = []
    mean_raw_br = np.mean(X[y == 1], axis=0)
    mean_raw_in = np.mean(X[y == 0], axis=0)
    for idx, (c1, c2) in enumerate(pairs):
        diff = float(mean_raw_br[idx] - mean_raw_in[idx])
        te, pe, de = welch_t_d(X[y == 1, idx], X[y == 0, idx])
        edge_diffs.append(
            {
                "code_a": c1,
                "code_b": c2,
                "breach_mean": round(float(mean_raw_br[idx]), 4),
                "intact_mean": round(float(mean_raw_in[idx]), 4),
                "diff_breach_minus_intact": round(diff, 4),
                "t": round(te, 3),
                "p": pe,
                "cohens_d": round(de, 3),
            }
        )
    edge_diffs.sort(key=lambda e: abs(e["diff_breach_minus_intact"]), reverse=True)
    print("\n  Top ENA Subtracted Network Edges (Breached - Intact):")
    for e in edge_diffs[:10]:
        direction = "BREACH+" if e["diff_breach_minus_intact"] > 0 else "INTACT+"
        print(
            f"    [{direction}] {e['code_a']} <-> {e['code_b']}: "
            f"diff={e['diff_breach_minus_intact']:+.3f} (br={e['breach_mean']:.3f}, in={e['intact_mean']:.3f}, t={e['t']:+.2f}, p={e['p']:.3g})"
        )

    # 5. First-Order Markov Transitions out of `grok_synthesis` (Breached vs Intact)
    print("\n=== 4. FIRST-ORDER MARKOV TRANSITIONS OUT OF `grok_synthesis` ===")
    next_moves = [
        "human_repair",
        "ironic_mockery",
        "topaze_nudge",
        "authority_endorsement",
        "grok_invocation",
        "other",
    ]
    mat_grok_out = np.zeros((2, len(next_moves)), dtype=int)
    for gi, bg in enumerate(("breach", "intact")):
        for mj, mv in enumerate(next_moves):
            mat_grok_out[gi, mj] = trans_all[(bg, "grok_synthesis", mv)]
    keep_m = [j for j in range(len(next_moves)) if mat_grok_out[:, j].sum() > 0]
    chi2_mk, df_mk, p_mk, v_mk = chi2_test(mat_grok_out[:, keep_m])
    print(f"  Outgoing from grok_synthesis: chi2={chi2_mk:.2f}, df={df_mk}, p={p_mk:.4g}, Cramer's V={v_mk:.3f}")
    markov_out_summary = {}
    for gi, bg in enumerate(("breach", "intact")):
        tot = int(mat_grok_out[gi].sum())
        row_d = {}
        parts = []
        for mj, mv in enumerate(next_moves):
            cnt = int(mat_grok_out[gi, mj])
            pct = 100.0 * cnt / tot if tot else 0.0
            row_d[mv] = {"count": cnt, "prob": round(pct / 100.0, 4)}
            parts.append(f"{mv}={pct:.1f}% ({cnt})")
        markov_out_summary[bg] = {"total": tot, "transitions": row_d}
        print(f"    {bg:8s} (n={tot:3d}): " + ", ".join(parts))

    # Also check full post-grok Markov persistence (e.g., human_repair -> human_repair, ironic_mockery -> ironic_mockery)
    print("\n  Key Post-@grok Move Persistence (Self-Transitions):")
    for mv in ("human_repair", "ironic_mockery", "topaze_nudge", "authority_endorsement"):
        for bg in ("breach", "intact"):
            out_tot = sum(cnt for (b, src, _dst), cnt in trans_post_grok.items() if b == bg and src == mv)
            self_cnt = trans_post_grok[(bg, mv, mv)]
            if out_tot >= 5:
                print(f"    {bg:7s} | {mv:22s} -> {mv:22s}: {100*self_cnt/out_tot:5.1f}% ({self_cnt}/{out_tot})")

    # =========================================================================
    # FIGURE 5: Subtracted ENA Network + MR1 Centroid Comparison
    # =========================================================================
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: Circular Subtracted ENA Network Graph
    ax = axes[0]
    n_nodes = len(ENA_CODES)
    angles = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False) + np.pi / 2
    coords = {code: (np.cos(angles[i]), np.sin(angles[i])) for i, code in enumerate(ENA_CODES)}

    # Draw edges proportional to |diff|
    max_abs_diff = max(abs(e["diff_breach_minus_intact"]) for e in edge_diffs) or 1.0
    for e in edge_diffs:
        diff = e["diff_breach_minus_intact"]
        if abs(diff) < 0.015:
            continue
        x1, y1 = coords[e["code_a"]]
        x2, y2 = coords[e["code_b"]]
        color = "#c0392b" if diff > 0 else "#2471a3"
        lw = 1.0 + 6.0 * (abs(diff) / max_abs_diff)
        alpha = 0.35 + 0.60 * (abs(diff) / max_abs_diff)
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, alpha=alpha, zorder=1)

    # Draw nodes
    for code, (nx, ny) in coords.items():
        ax.scatter([nx], [ny], s=260, color="#2c3e50", edgecolors="white", linewidth=1.8, zorder=3)
        lx, ly = nx * 1.24, ny * 1.22
        ax.text(lx, ly, SHORT_LABELS[code], ha="center", va="center", fontsize=8.5, fontweight="bold")

    ax.plot([], [], color="#c0392b", lw=3.5, label="Stronger in Breached Threads")
    ax.plot([], [], color="#2471a3", lw=3.5, label="Stronger in Intact Threads")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.45, 1.48)
    ax.axis("off")
    ax.set_title("A. Subtracted Epistemic Network (Breached − Intact, Window = 4)", fontweight="bold")
    ax.legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))

    # Right panel: ENA Unit Scatter + Group Centroids with 95% CI on MR1 / SVD2
    ax2 = axes[1]
    br_m, in_m = (y == 1), (y == 0)
    ax2.scatter(mr1_scores[in_m], svd2_scores[in_m], alpha=0.45, s=28, color="#2471a3", label="Intact Threads (n=100)")
    ax2.scatter(mr1_scores[br_m], svd2_scores[br_m], alpha=0.45, s=28, color="#c0392b", label="Breached Threads (n=100)")

    for mask, col, lbl in [(in_m, "#1b4f72", "Intact Centroid"), (br_m, "#922b21", "Breached Centroid")]:
        mx, my = float(np.mean(mr1_scores[mask])), float(np.mean(svd2_scores[mask]))
        ex = 1.96 * float(np.std(mr1_scores[mask], ddof=1)) / math.sqrt(int(np.sum(mask)))
        ey = 1.96 * float(np.std(svd2_scores[mask], ddof=1)) / math.sqrt(int(np.sum(mask)))
        ax2.errorbar(mx, my, xerr=ex, yerr=ey, fmt="s", markersize=9, color=col, capsize=4, elinewidth=2, label=lbl, zorder=5)

    ax2.axvline(0, color="gray", lw=0.8, linestyle=":")
    ax2.axhline(0, color="gray", lw=0.8, linestyle=":")
    ax2.set_xlabel(f"MR1 ({mr1_var_pct:.1f}% var) — t={t_mr1:.2f}, p={p_mr1:.2g}, d={d_mr1:.2f}")
    ax2.set_ylabel(f"SVD2 ({svd2_var_pct:.1f}% var)")
    ax2.set_title("B. ENA Centroids & 95% CIs (N = 200 Threads)", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8, loc="best")
    ax2.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_ena_subtracted_network.png")
    plt.close(fig)

    # =========================================================================
    # FIGURE 6: Post-@grok Outgoing Markov Move Probabilities (Breach vs Intact)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(9.2, 4.5), dpi=220)
    x = np.arange(len(next_moves))
    w = 0.36
    in_p = [100.0 * markov_out_summary["intact"]["transitions"][m]["prob"] for m in next_moves]
    br_p = [100.0 * markov_out_summary["breach"]["transitions"][m]["prob"] for m in next_moves]
    ax.bar(x - w / 2, in_p, width=w, color="#2471a3", label=f"Intact Contract (n={markov_out_summary['intact']['total']} transitions)")
    ax.bar(x + w / 2, br_p, width=w, color="#c0392b", label=f"Breached Contract (n={markov_out_summary['breach']['total']} transitions)")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in next_moves])
    ax.set_ylabel("Transition Probability P(next_move | grok_synthesis) (%)")
    ax.set_title(
        f"Immediate Human Moves Following @grok Synthesis (Markov Order-1; chi2={chi2_mk:.1f}, p={p_mk:.2g}, V={v_mk:.2f})"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_markov_post_grok_transitions.png")
    plt.close(fig)

    # Save structured ENA + Markov report JSON
    report = {
        "n_threads": len(panel),
        "n_coded_turns": len(ena_rows),
        "n_common_dual_vendor_turns": len(common_turns),
        "window_size": WINDOW_SIZE,
        "turn_level_cross_vendor_irr": turn_irr,
        "post_grok_turn_code_prevalence": post_code_stats,
        "ena_projection": {
            "mr1_breach_mean": round(float(np.mean(mr1_scores[y == 1])), 4),
            "mr1_intact_mean": round(float(np.mean(mr1_scores[y == 0])), 4),
            "mr1_t": round(t_mr1, 3),
            "mr1_p": p_mr1,
            "mr1_cohens_d": round(d_mr1, 3),
            "mr1_var_pct": round(mr1_var_pct, 2),
            "svd2_var_pct": round(svd2_var_pct, 2),
        },
        "ena_top_edge_differences": edge_diffs,
        "markov_from_grok_synthesis": {
            "chi2": round(chi2_mk, 3),
            "df": df_mk,
            "p": p_mk,
            "cramers_v": round(v_mk, 4),
            "by_group": markov_out_summary,
        },
        "figures": [
            str(FIG_DIR / "fig5_ena_subtracted_network.png"),
            str(FIG_DIR / "fig6_markov_post_grok_transitions.png"),
        ],
    }
    (OUT_DIR / "ena_markov_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved ENA + Markov figures and JSON -> {OUT_DIR / 'ena_markov_report.json'}")


if __name__ == "__main__":
    main()
