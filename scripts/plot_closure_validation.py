"""Round-2 Visualization Suite (Figures 1-7, PNG & PDF) for Closure Validation."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

STRATEGIES: Tuple[str, ...] = ("A_Original", "B_Delay20", "C_MaxUtil20", "D_Sync20")
STRAT_LABELS: Dict[str, str] = {
    "A_Original": "A_Original",
    "B_Delay20": "B_Delay20",
    "C_MaxUtil20": "C_MaxUtil20",
    "D_Sync20": "D_Sync20",
}
STRAT_COLORS: Dict[str, str] = {
    "A_Original": "#546E7A",
    "B_Delay20": "#1E88E5",
    "C_MaxUtil20": "#FB8C00",
    "D_Sync20": "#43A047",
}
REGIMES: Tuple[str, ...] = ("ideal", "range_25m", "range_12m_drop50", "range_8m_blackout30")
ROBOT_COLORS: Tuple[str, ...] = ("#D81B60", "#1E88E5", "#8E24AA", "#00897B", "#F4511E")


def _to_bool(v: Any) -> bool:
    return str(v).strip().lower() == "true"


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _load_csv(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _save_both(fig: plt.Figure, base_no_ext: str) -> None:
    os.makedirs(os.path.dirname(base_no_ext), exist_ok=True)
    fig.savefig(base_no_ext + ".png", dpi=180, bbox_inches="tight")
    fig.savefig(base_no_ext + ".pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Host & Union Coverage Curves vs Extra Budget Steps (0..20)
# ---------------------------------------------------------------------------


def plot_fig1_coverage_curves(step_rows: List[Dict[str, Any]], branch_rows: List[Dict[str, Any]], fig_dir: str) -> None:
    # Deduplicate by unique (snapshot_id) to avoid double-counting shared Stage-2/4 snapshot IDs,
    # and carry forward each snapshot's T_end once its run has terminated (zero survivor bias).
    prem_snaps = {r["snapshot_id"] for r in branch_rows if r["strategy"] == "A_Original" and _to_bool(r["premature_closure"])}
    all_snaps = {r["snapshot_id"] for r in branch_rows}
    horizons = [0, 3, 5, 10, 15, 20]
    subsets = [
        ("All Unique Snapshots", all_snaps),
        ("Baseline Premature Snapshots", prem_snaps),
    ]
    subsets = [(lbl, sids) for lbl, sids in subsets if len(sids) > 0]
    if not subsets:
        return

    by_sid_strat_k: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in step_rows:
        hk = str(r["horizon_k"])
        by_sid_strat_k[(r["snapshot_id"], r["strategy"])][hk] = r

    fig, axes = plt.subplots(len(subsets), 2, figsize=(13.6, 4.9 * len(subsets)), squeeze=False)
    for row_i, (sub_lbl, sids) in enumerate(subsets):
        ax_h, ax_u = axes[row_i, 0], axes[row_i, 1]
        for strat in STRATEGIES:
            xs = []
            yh_mean, yh_se = [], []
            yu_mean, yu_se = [], []
            for k in horizons:
                vals_h, vals_u = [], []
                for sid in sids:
                    rec_map = by_sid_strat_k.get((sid, strat), {})
                    row = rec_map.get(str(k))
                    if row is None:
                        row = rec_map.get("T_end")
                    if row is not None:
                        vals_h.append(_to_float(row["official_host_explored_rate"]) * 100.0)
                        vals_u.append(_to_float(row["team_union_explored_rate"]) * 100.0)
                if vals_h:
                    xs.append(k)
                    yh_mean.append(float(np.mean(vals_h)))
                    yh_se.append(float(np.std(vals_h) / np.sqrt(len(vals_h))))
                    yu_mean.append(float(np.mean(vals_u)))
                    yu_se.append(float(np.std(vals_u) / np.sqrt(len(vals_u))))

            col = STRAT_COLORS[strat]
            ax_h.errorbar(xs, yh_mean, yerr=yh_se, marker="o", capsize=3, lw=2.0, color=col, label=f"{strat} (N={len(sids)})")
            ax_u.errorbar(xs, yu_mean, yerr=yu_se, marker="s", capsize=3, lw=2.0, color=col, label=f"{strat}")

        for ax, ttl in [(ax_h, f"{sub_lbl} - Host Coverage (%)"), (ax_u, f"{sub_lbl} - Team Union Coverage (%)")]:
            ax.axhline(99.0, color="#C62828", ls="--", lw=1.4, label="99% Target Threshold")
            ax.axvline(20.0, color="#455A64", ls=":", lw=1.4, label="K=20 Budget End")
            ax.set_title(ttl, fontsize=11, fontweight="bold")
            ax.set_xlabel("Extra Budget Steps Since T_c")
            ax.set_ylabel("Coverage (%)")
            ax.grid(alpha=0.28)
            ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout(h_pad=2.4, w_pad=2.0)
    _save_both(fig, os.path.join(fig_dir, "fig1_coverage_curves"))


# ---------------------------------------------------------------------------
# Figure 2: Stacked Decomposition of Host New Coverage Sources
# ---------------------------------------------------------------------------


def plot_fig2_decomposition(branch_rows: List[Dict[str, Any]], fig_dir: str) -> None:
    prem_snaps = {r["snapshot_id"] for r in branch_rows if r["strategy"] == "A_Original" and _to_bool(r["premature_closure"])}
    panels = [("All Snapshots", {r["snapshot_id"] for r in branch_rows})]
    if prem_snaps:
        panels.append(("Baseline Premature Snapshots", prem_snaps))

    fig, axes = plt.subplots(1, len(panels), figsize=(6.8 * len(panels), 5.0), squeeze=False)
    for pi, (ttl, sids) in enumerate(panels):
        ax = axes[0, pi]
        scans, spres, sposts, tgens = [], [], [], []
        for s in STRATEGIES:
            sub = [r for r in branch_rows if r["snapshot_id"] in sids and r["strategy"] == s]
            scans.append(float(np.mean([_to_float(r["host_scan_new_px"]) for r in sub])) if sub else 0.0)
            spres.append(float(np.mean([_to_float(r["sync_preexisting_team_px"]) for r in sub])) if sub else 0.0)
            sposts.append(float(np.mean([_to_float(r["sync_after_Tc_team_px"]) for r in sub])) if sub else 0.0)
            tgens.append(float(np.mean([_to_float(r["teammate_genuine_team_new_px"]) for r in sub])) if sub else 0.0)

        x = np.arange(len(STRATEGIES))
        w = 0.48
        p1 = np.array(scans)
        p2 = np.array(spres)
        p3 = np.array(sposts)
        ax.bar(x, p1, width=w, color="#FB8C00", label="Host Autonomous Scan")
        ax.bar(x, p2, width=w, bottom=p1, color="#1E88E5", label="Host Sync: Pre-existing at T_c")
        ax.bar(x, p3, width=w, bottom=p1 + p2, color="#43A047", label="Host Sync: Post-T_c Teammate New")
        ax.plot(x, tgens, color="#8E24AA", marker="D", ls="--", lw=1.8, label="Teammate Genuine New (Team)")

        for xi, (v1, v2, v3) in enumerate(zip(p1, p2, p3)):
            tot = v1 + v2 + v3
            y_off = max(8.0, 0.025 * float(np.max(p1 + p2 + p3)))
            ax.text(xi, tot + y_off, f"{tot:.0f} px", ha="center", va="bottom", fontsize=9, fontweight="bold")

        y_top = max(50.0, 1.24 * float(np.max(p1 + p2 + p3)), 1.18 * float(np.max(tgens)))
        ax.set_ylim(0, y_top)
        ax.set_xticks(x)
        ax.set_xticklabels(STRATEGIES, rotation=12)
        ax.set_ylabel("Mean Newly Added Free Pixels (px)")
        ax.set_title(f"{ttl} (N={len(sids)})", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    fig.tight_layout()
    _save_both(fig, os.path.join(fig_dir, "fig2_coverage_decomposition"))


# ---------------------------------------------------------------------------
# Figure 3: Official Success Rate, Premature Rate, Timeout Rate Comparison
# ---------------------------------------------------------------------------


def plot_fig3_outcomes(t1_rows: List[Dict[str, Any]], fig_dir: str) -> None:
    groups = sorted({r["group"] for r in t1_rows})
    if not groups:
        return
    # Plot primary, repeated async, heldout unseen, and heldout full (when present)
    preferred = [
        "primary_cohort__controlled",
        "repeated_trials__async",
        "heldout_validation_unseen_only__controlled",
        "heldout_validation__controlled",
    ]
    show_groups = [g for g in preferred if g in groups]
    if not show_groups:
        show_groups = [g for g in groups if "seen_only" not in g][:4]
    fig, axes = plt.subplots(1, len(show_groups), figsize=(5.6 * len(show_groups), 4.8), squeeze=False)
    nice_titles = {
        "primary_cohort__controlled": "Primary Cohort (controlled)",
        "repeated_trials__async": "Repeated Async Trials",
        "heldout_validation_unseen_only__controlled": "Held-out Unseen Maps",
        "heldout_validation__controlled": "Held-out Full (Unseen+Seen)",
    }

    for gi, grp in enumerate(show_groups):
        ax = axes[0, gi]
        sub = {r["strategy"]: r for r in t1_rows if r["group"] == grp}
        succ_r, prem_r, to_r = [], [], []
        n_grp = 0
        for s in STRATEGIES:
            r = sub.get(s)
            if r:
                n_grp = max(1, int(float(r["N"])))
                succ_r.append(float(r["official_success_pct"]))
                prem_r.append(float(r["premature_pct"]))
                to_r.append(100.0 * float(r["timeout_total_n"]) / n_grp)
            else:
                succ_r.append(0.0); prem_r.append(0.0); to_r.append(0.0)
        x = np.arange(len(STRATEGIES))
        bw = 0.25
        b1 = ax.bar(x - bw, succ_r, width=bw, color="#2E7D32", label="Official Success (%)")
        b2 = ax.bar(x, prem_r, width=bw, color="#D32F2F", label="Official Premature (%)")
        b3 = ax.bar(x + bw, to_r, width=bw, color="#F9A825", label="Timeout (Incomplete Closure) (%)")
        for xi in range(len(STRATEGIES)):
            ax.text(xi - bw, succ_r[xi] + 1.2, f"{succ_r[xi]:.1f}", ha="center", va="bottom", fontsize=7.5)
            ax.text(xi, prem_r[xi] + 1.2, f"{prem_r[xi]:.1f}", ha="center", va="bottom", fontsize=7.5)
            ax.text(xi + bw, to_r[xi] + 1.2, f"{to_r[xi]:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(STRATEGIES, rotation=14, fontsize=8.5)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Rate (%)")
        ax.set_title(f"{nice_titles.get(grp, grp)} (N={n_grp})", fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    _save_both(fig, os.path.join(fig_dir, "fig3_outcome_rates"))


# ---------------------------------------------------------------------------
# Figure 4: Cost vs Benefit (Delta Steps & Comm KB vs NetSuccess)
# ---------------------------------------------------------------------------


def plot_fig4_cost_benefit(t6_rows: List[Dict[str, Any]], fig_dir: str) -> None:
    show_groups = [
        ("heldout_validation_unseen_only__controlled", "Held-out Unseen (N=73)", "o"),
        ("heldout_validation__controlled", "Held-out Full (N=106)", "s"),
        ("primary_cohort__controlled", "Primary Cohort (N=16)", "^"),
        ("repeated_trials__async", "Repeated Async (N=25)", "D"),
    ]
    present = [(g, lbl, mk) for g, lbl, mk in show_groups if any(r["group"] == g for r in t6_rows)]
    if not present:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    colors = ["#455A64", "#1E88E5", "#FB8C00", "#43A047", "#8E24AA", "#D81B60", "#00838F"]
    policy_handles = {}
    group_handles = []
    offsets = [(6, 5), (6, -9), (-52, 6), (6, 1), (-54, -9), (6, 9), (6, -4)]

    for gi, (grp, grp_lbl, mk) in enumerate(present):
        sub = [r for r in t6_rows if r["group"] == grp]
        group_handles.append(Line2D([0], [0], marker=mk, color="w", markerfacecolor="#455A64", markersize=7.5, label=grp_lbl))
        for pi, r in enumerate(sub):
            n = max(1.0, _to_float(r["N"], 1.0))
            net_pct = 100.0 * _to_float(r["NetSuccess"]) / n
            d_steps = _to_float(r["Avg_Delta_Steps_vs_A"])
            d_comm = _to_float(r["Avg_Delta_Comm_KB_vs_A"])
            col = colors[pi % len(colors)]
            pol = r["policy"]
            if pol not in policy_handles:
                policy_handles[pol] = Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=8, label=pol)
            axes[0].scatter(d_steps, net_pct, color=col, marker=mk, s=82, alpha=0.88, edgecolor="white", lw=0.5)
            axes[1].scatter(d_comm, net_pct, color=col, marker=mk, s=82, alpha=0.88, edgecolor="white", lw=0.5)
            if (pol == "Always MaxUtil20" and abs(net_pct) > 3.0) or (pol == "Always Sync20" and abs(net_pct) > 3.0) or (pol == "R4d + MaxUtil20" and gi in (0, 3)):
                tag = f"{grp_lbl.split(' ')[0]}:{pol.replace(' ', '')}"
                ox, oy = (8, -10) if (gi == 2 and pol == "Always MaxUtil20") else ((-78, 7) if (gi == 3 and pol == "Always MaxUtil20") else offsets[(gi * 3 + pi) % len(offsets)])
                axes[0].annotate(tag, (d_steps, net_pct), fontsize=7.0, alpha=0.9, xytext=(ox, oy), textcoords="offset points")
                axes[1].annotate(tag, (d_comm, net_pct), fontsize=7.0, alpha=0.9, xytext=(ox, oy), textcoords="offset points")

    for ax, xl in [(axes[0], "Mean Delta Steps vs A_Original"), (axes[1], "Mean Delta Comm Overhead vs A_Original (KB)")]:
        ax.axhline(0.0, color="k", lw=0.8, ls="--")
        ax.axvline(0.0, color="k", lw=0.8, ls="--")
        ax.set_xlabel(xl)
        ax.set_ylabel("Net Official Success Change (pp)")
        ax.grid(alpha=0.25)
    axes[0].set_title("Steps Cost vs Net Official Success Gain", fontweight="bold")
    axes[1].set_title("Comm Cost vs Net Official Success Gain", fontweight="bold")
    leg1 = axes[0].legend(handles=list(policy_handles.values()), fontsize=7.5, loc="upper left", title="Policy (Color)", title_fontsize=8)
    axes[0].add_artist(leg1)
    axes[1].legend(handles=group_handles, fontsize=8, loc="upper right", title="Cohort (Marker)", title_fontsize=8)

    fig.tight_layout()
    _save_both(fig, os.path.join(fig_dir, "fig4_cost_benefit"))


# ---------------------------------------------------------------------------
# Figure 5: Communication Regime x Strategy Delta Heatmap
# ---------------------------------------------------------------------------


def plot_fig5_regime_heatmap(t5_rows: List[Dict[str, Any]], fig_dir: str) -> None:
    if not t5_rows:
        return
    # Aggregate across all non-mixed groups or plot largest primary/overall group
    groups = sorted({r["group"] for r in t5_rows})
    tgt_grp = next((g for g in groups if g.startswith("heldout") and "unseen" not in g), groups[0])
    sub = [r for r in t5_rows if r["group"] == tgt_grp]
    # Also compute mean delta host coverage if recovery rate is nan on some regimes
    mat_rec = np.full((len(REGIMES), 3), np.nan)
    mat_sync = np.full((len(REGIMES), 3), np.nan)
    mat_scan = np.full((len(REGIMES), 3), np.nan)
    col_strats = ["B_Delay20", "C_MaxUtil20", "D_Sync20"]

    for ri, reg in enumerate(REGIMES):
        for ci, st in enumerate(col_strats):
            matches = [r for r in sub if r["regime"] == reg and r["strategy"] == st]
            if matches:
                rr = matches[0]
                mat_rec[ri, ci] = _to_float(rr["success_rate_pct"]) - _to_float(
                    next((x["success_rate_pct"] for x in sub if x["regime"] == reg and x["strategy"] == "A_Original"), rr["success_rate_pct"])
                )
                mat_sync[ri, ci] = _to_float(rr["host_sync_new_px_mean"])
                mat_scan[ri, ci] = _to_float(rr["host_scan_new_px_mean"])

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    configs = [
        (mat_rec, "Delta Success Rate vs A (pp)", "RdYlGn", "%.1f"),
        (mat_scan, "Host Autonomous Scan (px)", "YlOrBr", "%.0f"),
        (mat_sync, "Host Map Sync Gain (px)", "YlGnBu", "%.0f"),
    ]
    for ax, (mat, ttl, cmap, fmt) in zip(axes, configs):
        im = ax.imshow(np.nan_to_num(mat, nan=0.0), cmap=cmap, aspect="auto")
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(col_strats, rotation=15, fontsize=8.5)
        ax.set_yticks(np.arange(len(REGIMES)))
        ax.set_yticklabels(REGIMES, fontsize=8.5)
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        for r in range(len(REGIMES)):
            for c in range(3):
                val = mat[r, c]
                txt = "N/A" if np.isnan(val) else (fmt % val)
                ax.text(c, r, txt, ha="center", va="center", color="black", fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"Regime x Strategy Matrix ({tgt_grp})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save_both(fig, os.path.join(fig_dir, "fig5_regime_heatmap"))


# ---------------------------------------------------------------------------
# Figure 6: Paired 4-Panel Trajectory & Pixel-Attribution Maps
# ---------------------------------------------------------------------------


def render_fig6_case_panels(root_dir: str) -> int:
    fig_case_dir = os.path.join(root_dir, "figures_cases")
    os.makedirs(fig_case_dir, exist_ok=True)
    rendered = 0
    key_maps = ("val_00277", "val_00278", "test_00063", "val_00115")
    seen_sids: set = set()

    for sub in ("", "primary_cohort", "repeated_trials", "premature_capture", "smoke", "heldout_validation"):
        base_sub = os.path.join(root_dir, sub) if sub else root_dir
        jdir = os.path.join(base_sub, "cases_json")
        mdir = os.path.join(base_sub, "cases_masks")
        if not (os.path.isdir(jdir) and os.path.isdir(mdir)):
            continue
        for fn in sorted(os.listdir(mdir)):
            if not fn.endswith(".npz"):
                continue
            sid = fn[:-4]
            if sid in seen_sids:
                continue
            jpath = os.path.join(jdir, f"{sid}.json")
            if not os.path.isfile(jpath):
                continue
            with open(jpath, "r", encoding="utf-8") as jf:
                bundle = json.load(jf)
            meta = bundle["case_meta"]
            bs = bundle["branch_summaries"]
            is_prem = _to_bool(bs["A_Original"]["premature_closure"])
            is_key = meta["map_name"] in key_maps
            if not (is_prem or is_key):
                continue
            seen_sids.add(sid)

            npz = np.load(os.path.join(mdir, fn))
            gt = npz["ground_truth"]
            host_bel_Tc = npz["host_belief_Tc"]
            h, w = gt.shape
            host_pos_Tc = bundle["host_pos_Tc"]
            pos_nodes = bundle.get("positive_utility_nodes_Tc", [])
            trajs_by_s = bundle["branch_trajectories"]
            sync_ev_by_s = bundle["branch_sync_events"]

            fig, axes = plt.subplots(2, 2, figsize=(13.0, 12.2))
            for idx_s, strat in enumerate(STRATEGIES):
                ax = axes[idx_s // 2, idx_s % 2]
                b_row = bs[strat]
                scan_m = npz[f"{strat}_scan"]
                sync_m = npz[f"{strat}_sync"]
                mate_m = npz[f"{strat}_mate"]
                end_bel = npz[f"{strat}_belief"]

                rgb = np.full((h, w, 3), 0.16, dtype=np.float32)  # dark gray wall/background
                gt_free = gt == 255
                # Explored before T_c by host
                rgb[gt_free & (host_bel_Tc == 255)] = [0.92, 0.92, 0.92]
                # Final still-unexplored GT free area (yellowish tint)
                rem_gt = gt_free & (end_bel != 255)
                rgb[rem_gt] = [0.98, 0.85, 0.35]
                # Teammate new discovery not yet synced to host (purple)
                rgb[gt_free & mate_m & (~sync_m) & (~scan_m)] = [0.75, 0.55, 0.92]
                # Host gained via sync (green)
                rgb[gt_free & sync_m] = [0.25, 0.78, 0.45]
                # Host autonomous scan new (orange-red, highest priority overlay)
                rgb[gt_free & scan_m] = [0.96, 0.42, 0.12]

                ax.imshow(rgb, origin="upper")
                # Positive utility nodes at T_c
                if pos_nodes:
                    p_arr = np.asarray(pos_nodes, dtype=np.float64)
                    ax.scatter(p_arr[:, 0], p_arr[:, 1], s=14, c="#0288D1", alpha=0.55, marker=".")
                # Robot trajectories after T_c
                for rid, tr in enumerate(trajs_by_s[strat]):
                    if len(tr) >= 2:
                        arr = np.asarray(tr, dtype=np.float64)
                        lw = 2.4 if rid == int(bundle["first_host_id"]) else 1.2
                        alpha = 0.95 if rid == int(bundle["first_host_id"]) else 0.65
                        ax.plot(arr[:, 0], arr[:, 1], color=ROBOT_COLORS[rid % len(ROBOT_COLORS)], lw=lw, alpha=alpha)
                # Host pos at T_c
                ax.scatter([host_pos_Tc[0]], [host_pos_Tc[1]], s=110, c="black", marker="*", zorder=6)
                # Chosen target for C or D
                tx = int(b_row.get("init_target_x", -1))
                ty = int(b_row.get("init_target_y", -1))
                if tx >= 0 and ty >= 0:
                    mk = "^" if strat == "C_MaxUtil20" else "P"
                    ax.scatter([tx], [ty], s=95, c="#D50000", marker=mk, edgecolor="white", linewidth=0.8, zorder=7)
                # Sync positions
                for _, sx, sy, dpx in sync_ev_by_s.get(strat, []):
                    ax.scatter([sx], [sy], s=55 if dpx > 0 else 28, c="#00E676", marker="D", edgecolor="black", lw=0.6, zorder=6)

                ax.set_title(
                    f"{strat} | {b_row['termination_reason']}\n"
                    f"host={_to_float(b_row['official_host_explored_rate'])*100:.2f}% "
                    f"(scan={b_row['host_scan_new_px']}px sync={b_row['host_sync_new_px']}px) "
                    f"dSteps={int(b_row['delta_steps_vs_A']):+d}",
                    fontsize=9.5,
                    fontweight="bold",
                )
                ax.set_xlim(0, w)
                ax.set_ylim(h, 0)
                ax.axis("off")

            legend_items = [
                Patch(facecolor=[0.92, 0.92, 0.92], edgecolor="gray", label="Known Host @T_c"),
                Patch(facecolor=[0.96, 0.42, 0.12], label="Host Autonomous Scan"),
                Patch(facecolor=[0.25, 0.78, 0.45], label="Host Sync Gained"),
                Patch(facecolor=[0.75, 0.55, 0.92], label="Teammate New (Unsynced)"),
                Patch(facecolor=[0.98, 0.85, 0.35], label="Remaining GT Unexplored"),
                Line2D([0], [0], marker="*", color="w", markerfacecolor="black", markersize=10, label="Host Pos @T_c"),
                Line2D([0], [0], marker=".", color="w", markerfacecolor="#0288D1", markersize=9, label="Pos-Utility Node @T_c"),
                Line2D([0], [0], marker="^", color="w", markerfacecolor="#D50000", markersize=9, label="C/D Init Target"),
                Line2D([0], [0], marker="D", color="w", markerfacecolor="#00E676", markeredgecolor="black", markersize=7, label="Map Sync Event"),
            ]
            fig.legend(handles=legend_items, loc="lower center", ncol=5, fontsize=8.5, frameon=True)
            fig.suptitle(
                f"{sid} | T_c={bundle['T_c']} host={bundle['diag_Tc_meta']['first_host_explored_rate_Tc']*100:.2f}% "
                f"union={bundle['diag_Tc_meta']['team_union_explored_rate_Tc']*100:.2f}%",
                fontsize=12,
                fontweight="bold",
            )
            fig.tight_layout(rect=[0, 0.05, 1, 0.96])
            _save_both(fig, os.path.join(fig_case_dir, f"fig6_{sid}"))
            rendered += 1
    return rendered


# ---------------------------------------------------------------------------
# Figure 7: Feature Distributions Across Outcome Classes
# ---------------------------------------------------------------------------


def plot_fig7_features(ep_rows: List[Dict[str, Any]], fig_dir: str) -> None:
    if not ep_rows:
        return
    cats = [
        ("Normal\n(official_success)", [r for r in ep_rows if r["baseline_termination_reason"] == "official_success"], "#2E7D32"),
        ("Premature\n(premature_closure)", [r for r in ep_rows if r["baseline_termination_reason"] == "official_premature_closure"], "#D32F2F"),
        ("Timeout\n(timeout_*)", [r for r in ep_rows if str(r["baseline_termination_reason"]).startswith("timeout")], "#F9A825"),
    ]
    cats = [c for c in cats if len(c[1]) > 0]
    if not cats:
        return

    feats = [
        ("all_cached_u_gt0_Tc", "Cached u>0 Nodes"),
        ("all_cached_u_max_Tc", "Max Node Utility"),
        ("rej_exterior_hull_clusters_Tc", "ExtHull Rejected Clusters"),
        ("last_sync_lag_Tc", "Last High-BW Sync Lag"),
        ("unsynced_peers_count_Tc", "Unsynced Peers Count"),
        ("reachable_positive_nodes_Tc", "Reachable Pos-Util Nodes"),
        ("reachable_dedup_frontiers_Tc", "Reachable Dedup Frontiers"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6))
    axes_f = axes.flatten()
    for fi, (col, title) in enumerate(feats):
        ax = axes_f[fi]
        data = [[_to_float(r[col]) for r in grp] for _, grp, _ in cats]
        bp = ax.boxplot(data, tick_labels=[lbl for lbl, _, _ in cats], patch_artist=True, showfliers=False)
        for patch, (_, _, c_hex) in zip(bp["boxes"], cats):
            patch.set_facecolor(c_hex)
            patch.set_alpha(0.35)
        for xi, (vals, (_, _, c_hex)) in enumerate(zip(data, cats), 1):
            jitter = np.linspace(-0.14, 0.14, len(vals)) if len(vals) > 1 else [0.0]
            ax.scatter(np.full(len(vals), xi) + jitter, vals, color=c_hex, s=22, alpha=0.85, zorder=4)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.25)

    axes_f[-1].axis("off")
    summary_txt = "\n".join(f"{lbl.replace(chr(10), ' ')}: N={len(grp)}" for lbl, grp, _ in cats)
    axes_f[-1].text(0.1, 0.5, f"Snapshot Group Counts:\n\n{summary_txt}", fontsize=10, va="center")
    fig.tight_layout()
    _save_both(fig, os.path.join(fig_dir, "fig7_feature_distributions"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Round-2 Validation Figures 1-7 (PNG & PDF)")
    parser.add_argument("--root-dir", type=str, default=os.path.join(_PROJECT_ROOT, "results_closure_validation"))
    args = parser.parse_args()

    fig_dir = os.path.join(args.root_dir, "figures")
    ep_rows = _load_csv(os.path.join(args.root_dir, "episode_summary.csv"))
    br_rows = _load_csv(os.path.join(args.root_dir, "branch_results.csv"))
    st_rows = _load_csv(os.path.join(args.root_dir, "step_measurements.csv"))
    t1_rows = _load_csv(os.path.join(args.root_dir, "strategy_summary.csv"))
    t5_rows = _load_csv(os.path.join(args.root_dir, "communication_regime_summary.csv"))
    t6_rows = _load_csv(os.path.join(args.root_dir, "gating_evaluation.csv"))

    plot_fig1_coverage_curves(st_rows, br_rows, fig_dir)
    plot_fig2_decomposition(br_rows, fig_dir)
    plot_fig3_outcomes(t1_rows, fig_dir)
    plot_fig4_cost_benefit(t6_rows, fig_dir)
    plot_fig5_regime_heatmap(t5_rows, fig_dir)
    n_c = render_fig6_case_panels(args.root_dir)
    plot_fig7_features(ep_rows, fig_dir)
    print(f"[plot] Rendered Figures 1-5, 7 -> {fig_dir} and {n_c} Fig-6 case panels.", flush=True)


if __name__ == "__main__":
    main()
