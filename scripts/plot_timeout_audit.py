"""Publication-Grade Visualization Suite (Figures 1-8 + Supplementary, PNG + PDF) for Round-3 Audit.

Reads ONLY output CSVs and spatial .npz bundles under results_closure_timeout_audit/.
Saves crisp 300-DPI PNG and vector PDF files into results_closure_timeout_audit/figures/.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
import os
import sys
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

from scripts.analyze_timeout_audit import (  # noqa: E402
    DEFAULT_AUDIT_ROOT,
    _read_csv,
    _to_bool,
    _to_float,
    load_all_stage_rollouts,
)


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


COLORS = {
    "official_success": "#2A9D8F",
    "no_host_confirmation_timeout": "#E76F51",
    "post_confirmation_recall_timeout": "#E9C46A",
    "official_premature_closure": "#8D5A97",
    "H0_Original": "#6C757D",
    "H1_ResidualTarget": "#219EBC",
    "H1b_BeliefViewpoint": "#2A9D8F",
    "H2_ResidualVerify": "#E76F51",
}

ROBOT_PALETTE = ["#1D3557", "#E76F51", "#2A9D8F", "#E9C46A", "#457B9D", "#8D5A97"]


def _save_fig(fig: plt.Figure, out_dir: str, stem: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    png_p = os.path.join(out_dir, f"{stem}.png")
    pdf_p = os.path.join(out_dir, f"{stem}.pdf")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {stem}.png & .pdf", flush=True)


def _group_steps_by_ep(st_rows: Sequence[Dict[str, str]]) -> Dict[Tuple[str, str, int], List[Dict[str, str]]]:
    mp: Dict[Tuple[str, str, int], List[Dict[str, str]]] = defaultdict(list)
    for r in st_rows:
        mp[(r["_sub"], r["case_id"], int(r["trial_id"]))].append(r)
    return mp


# ---------------------------------------------------------------------------
# Figure 1 (Sec 11): Coverage Trajectories on Unconfirmed High-Coverage Timeouts
# ---------------------------------------------------------------------------


def plot_fig1_coverage_trajectories(rollout_data: Dict[str, Any], fig_dir: str) -> None:
    ep_rows = rollout_data["episodes"]
    to_eps = [r for r in ep_rows if r["outcome_class"] == "no_host_confirmation_timeout"]
    if not to_eps:
        return

    preferred = [
        ("priority_repeats", "Ours_range_25m_s10_val_00012", 2),
        ("priority_repeats", "Ours_range_25m_s16_test_00045", 2),
        ("priority_repeats", "Ours_range_25m_s8_test_00032", 2),
        ("priority_repeats", "Ours_ideal_s25_val_00277", 1),
    ]
    by_key = {(r["_sub"], r["case_id"], int(r["trial_id"])): r for r in to_eps}
    chosen = [by_key[k] for k in preferred if k in by_key]
    for e in to_eps:
        if len(chosen) >= 4:
            break
        if e not in chosen:
            chosen.append(e)

    st_by_key = _group_steps_by_ep(rollout_data["steps"])
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8), sharey=True)
    axes_f = axes.ravel()

    for idx, ep_r in enumerate(chosen[:4]):
        ax = axes_f[idx]
        key = (ep_r["_sub"], ep_r["case_id"], int(ep_r["trial_id"]))
        rows = st_by_key.get(key, [])
        if not rows:
            ax.set_visible(False)
            continue
        by_step: Dict[int, Dict[int, Dict[str, str]]] = defaultdict(dict)
        roles: Dict[int, str] = {}
        for r in rows:
            s = int(r["step"])
            rid = int(r["robot_id"])
            by_step[s][rid] = r
            roles[rid] = f"{r['role'][0]}({'H' if r['clearance'] == 'heavy' else 'L'})"
        steps = sorted(by_step.keys())
        rids = sorted(roles.keys())

        for r_idx, rid in enumerate(rids):
            vals = [100.0 * float(by_step[s][rid]["individual_explored_rate"]) for s in steps]
            is_h = "(H)" in roles[rid]
            ax.plot(
                steps,
                vals,
                color=ROBOT_PALETTE[r_idx % len(ROBOT_PALETTE)],
                linewidth=1.2 if is_h else 0.9,
                alpha=0.85 if is_h else 0.55,
                label=f"r{rid} {roles[rid]}" if idx == 0 else None,
            )
        union_vals = [100.0 * float(by_step[s][rids[0]]["team_union_explored_rate"]) for s in steps]
        min_vals = [100.0 * float(by_step[s][rids[0]]["min_ind_explored_rate"]) for s in steps]
        ax.plot(steps, union_vals, color="#111111", linewidth=2.0, label="Team Union" if idx == 0 else None)
        ax.plot(steps, min_vals, color="#D62828", linestyle="--", linewidth=1.6, label="Min Individual" if idx == 0 else None)
        ax.axhline(99.0, color="#2A9D8F", linestyle=":", linewidth=1.2, label="99% Target" if idx == 0 else None)

        t99 = _to_float(ep_r.get("T99_all_agents"))
        t_end = int(ep_r["T_end"])
        if t99 is not None:
            ax.axvline(t99, color="#E76F51", linestyle="-.", linewidth=1.3)
            ax.axvspan(t99, t_end, color="#E76F51", alpha=0.10)
        ax.axvline(t_end, color="#555555", linestyle="-", linewidth=1.1)

        waste = ep_r.get("T_end_minus_T99_all_agents", "")
        t99_str = f"{int(t99)}" if t99 is not None else "NA"
        ax.text(
            0.97,
            0.10,
            f"T99_all = {t99_str}\nT_end = {t_end}\nPost-99% waste = +{waste} steps\nEnd vf_heavy = {ep_r['end_total_vf_heavy']}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
        )
        ax.set_title(f"{ep_r['map_name']} / {ep_r['regime']} (trial {ep_r['trial_id']})")
        ax.set_xlabel("Episode Step")
        if idx % 2 == 0:
            ax.set_ylabel("Explored GT Free Area (%)")
        ax.set_ylim(20, 102)
        ax.grid(True, linestyle="--", alpha=0.25)

    handles, labels = axes_f[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03), frameon=True)
    fig.suptitle(
        "Full-Episode Coverage Curves on Unconfirmed Timeouts (All Agents > 99% Yet Closure Blocked)",
        y=1.08,
        fontsize=11.2,
    )
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig1_coverage_curves_timeouts")


# ---------------------------------------------------------------------------
# Figure 2 (Sec 11): Raw Frontiers, Valid Frontiers, Positive Utility Nodes, Effective Comm
# ---------------------------------------------------------------------------


def plot_fig2_frontier_utility_community_curves(rollout_data: Dict[str, Any], fig_dir: str) -> None:
    st_by_key = _group_steps_by_ep(rollout_data["steps"])
    ep_map = {(r["_sub"], r["case_id"], int(r["trial_id"])): r for r in rollout_data["episodes"]}

    pairs = [
        ("Timeout: test_00045 / range_25m (t2)", ("priority_repeats", "Ours_range_25m_s16_test_00045", 2)),
        ("Normal: test_00045 / drop50 (t1)", ("controls", "Ours_range_12m_drop50_s16_test_00045", 1)),
        ("Timeout: val_00012 / range_25m (t2)", ("priority_repeats", "Ours_range_25m_s10_val_00012", 2)),
        ("Normal: val_00012 / ideal (t1)", ("controls", "Ours_ideal_s10_val_00012", 1)),
    ]
    valid_pairs = [(title, k, st_by_key[k], ep_map.get(k)) for title, k in pairs if k in st_by_key]
    if not valid_pairs:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.8))
    axes_f = axes.ravel()
    for i, (title, _k, rows, ep_r) in enumerate(valid_pairs[:4]):
        ax = axes_f[i]
        by_s: Dict[int, List[Dict[str, str]]] = defaultdict(list)
        for r in rows:
            if r["clearance"] == "heavy":
                by_s[int(r["step"])].append(r)
        steps = sorted(by_s.keys())
        raw_f = [sum(int(float(r["raw_frontier_count"])) for r in by_s[s]) for s in steps]
        val_f = [sum(int(float(r["valid_frontier_count"])) for r in by_s[s]) for s in steps]
        u_gt0 = [sum(int(float(r["all_cached_u_gt0"])) for r in by_s[s]) for s in steps]
        comm_eff = [sum(int(float(r["comm_sum_effective_frontier_count"])) for r in by_s[s]) for s in steps]

        ax.plot(steps, raw_f, color="#457B9D", linewidth=1.1, linestyle="--", alpha=0.8, label="Raw Frontiers (heavy sum)")
        ax.plot(steps, val_f, color="#E76F51", linewidth=2.0, label="Valid Frontiers (heavy sum)")
        ax.plot(steps, u_gt0, color="#E9C46A", linewidth=1.5, label="Nodes w/ utility > 0")
        ax.plot(steps, comm_eff, color="#2A9D8F", linewidth=1.6, label="Comm Effective Frontiers")
        ax.set_yscale("symlog", linthresh=5.0)
        if ep_r and _to_float(ep_r.get("T99_all_agents")) is not None:
            t99 = int(float(ep_r["T99_all_agents"]))
            ax.axvline(t99, color="#264653", linestyle=":", linewidth=1.3, label="T99_all_agents" if i == 0 else None)
        ax.set_title(title, fontsize=9.8)
        ax.set_xlabel("Episode Step")
        if i % 2 == 0:
            ax.set_ylabel("Sum Across Heavy Robots (symlog)")
        ax.grid(True, linestyle="--", alpha=0.25)

    handles, labels = axes_f[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03), frameon=True)
    fig.suptitle(
        "Raw Frontiers, Valid Frontiers, Positive-Utility Nodes & Community Effective Frontiers Over Time",
        y=1.08,
        fontsize=11.0,
    )
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig2_frontier_utility_community_curves")


# ---------------------------------------------------------------------------
# Figure 3 (Sec 11): 6-Panel Terminal Spatial Audit Diagram (A..F)
# ---------------------------------------------------------------------------


def plot_fig3_spatial_6panel(audit_root: str, rollout_data: Dict[str, Any], fig_dir: str) -> None:
    to_eps = [r for r in rollout_data["episodes"] if r["outcome_class"] == "no_host_confirmation_timeout"]
    if not to_eps:
        return
    # Prefer test_00045/range_25m or fallback first unconfirmed timeout with spatial .npz
    pref = next(
        (r for r in to_eps if r["map_name"] == "test_00045" and r["regime"] == "range_25m"),
        to_eps[0],
    )
    npz_p = os.path.join(audit_root, pref["_sub"], "spatial", f"{pref['snapshot_id']}.npz")
    if not os.path.isfile(npz_p):
        return
    dat = np.load(npz_p, allow_pickle=True)
    gt = dat["ground_truth"]
    bel = dat["rep_belief"]
    rep_id = int(dat["rep_robot_id"][0])
    vfs = dat["rep_valid_frontiers"]
    raw_fs = dat["rep_frontiers"]
    nc = dat["rep_node_coords"]
    nu = dat["rep_node_utility"]
    pos_end = dat["positions_end"]
    trajs = json.loads(str(dat["trajectories_json"][0]))
    end_cls = json.loads(str(dat["end_clusters_json"][0]))
    rep_cls = [c for c in end_cls if int(c["robot_id"]) == rep_id]

    # Terminal macro target from step_telemetry
    st_rows = [
        r for r in rollout_data["steps"]
        if r["_sub"] == pref["_sub"]
        and r["case_id"] == pref["case_id"]
        and int(r["trial_id"]) == int(pref["trial_id"])
        and int(r["robot_id"]) == rep_id
    ]
    st_last = max(st_rows, key=lambda r: int(r["step"])) if st_rows else None

    h, w = gt.shape[:2]
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.8))
    ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = axes.ravel()

    # A. Ground Truth map
    rgb_gt = np.full((h, w, 3), 0.18, dtype=np.float32)
    rgb_gt[gt == 255] = np.array([0.94, 0.95, 0.96], dtype=np.float32)
    ax_a.imshow(rgb_gt, origin="upper")
    ax_a.scatter(pos_end[:, 0], pos_end[:, 1], s=42, c="#1D3557", edgecolors="white", zorder=5)
    ax_a.set_title(f"(A) Ground Truth Map ({pref['map_name']})")

    # B. Final Robot Belief
    rgb_bel = np.full((h, w, 3), 0.55, dtype=np.float32)  # unexplored unknown
    rgb_bel[bel == 1] = np.array([0.16, 0.16, 0.18], dtype=np.float32)
    rgb_bel[bel == 255] = np.array([0.94, 0.95, 0.96], dtype=np.float32)
    ax_b.imshow(rgb_bel, origin="upper")
    ax_b.scatter(pos_end[rep_id, 0], pos_end[rep_id, 1], s=55, c="#1D3557", edgecolors="white", zorder=5)
    ax_b.set_title(f"(B) Robot r{rep_id} Final Belief (rate={pref['host_explored_rate']})")

    # C. Residual Valid vs Raw Frontiers
    ax_c.imshow(rgb_bel, origin="upper")
    if raw_fs is not None and len(raw_fs) > 0:
        ax_c.scatter(raw_fs[:, 0], raw_fs[:, 1], s=14, c="#457B9D", alpha=0.55, label="Excluded raw frontiers")
    if vfs is not None and len(vfs) > 0:
        ax_c.scatter(vfs[:, 0], vfs[:, 1], s=42, c="#FFB703", marker="*", edgecolors="black", linewidths=0.5, label="Residual valid_frontiers", zorder=6)
    for c in rep_cls:
        ax_c.annotate(
            f"{c['primary_f_code']} ({c['pocket_gt_free_px']}px GT)",
            (float(c["cx"]), float(c["cy"])),
            xytext=(8, -10),
            textcoords="offset points",
            fontsize=7.8,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.9},
        )
    ax_c.legend(loc="lower right", fontsize=7.5)
    ax_c.set_title("(C) Residual Valid Frontier Clusters")

    # D. Topological Nodes & Utility
    ax_d.imshow(rgb_bel, origin="upper")
    if nc is not None and len(nc) > 0:
        u_vals = np.asarray(nu, dtype=float) if nu is not None else np.zeros(len(nc))
        zero_m = u_vals <= 0
        pos_m = u_vals > 0
        if np.any(zero_m):
            ax_d.scatter(nc[zero_m, 0], nc[zero_m, 1], s=10, c="#ADB5BD", alpha=0.65, label="Cached u=0 nodes")
        if np.any(pos_m):
            sc = ax_d.scatter(nc[pos_m, 0], nc[pos_m, 1], s=26, c=u_vals[pos_m], cmap="YlOrRd", edgecolors="black", linewidths=0.3, label="Cached u>0 nodes")
            fig.colorbar(sc, ax=ax_d, fraction=0.042, pad=0.02)
    ax_d.legend(loc="lower right", fontsize=7.5)
    ax_d.set_title("(D) Topological Nodes & Cached Utility")

    # E. Communities & Planner Targets
    ax_e.imshow(rgb_bel, origin="upper")
    if nc is not None and len(nc) > 0:
        ax_e.scatter(nc[:, 0], nc[:, 1], s=12, c="#8ECAE6", alpha=0.55)
    ax_e.scatter(pos_end[rep_id, 0], pos_end[rep_id, 1], s=60, c="#1D3557", edgecolors="white", zorder=5, label=f"Robot r{rep_id} pos")
    if st_last is not None and st_last.get("macro_end_x"):
        mx, my = float(st_last["macro_end_x"]), float(st_last["macro_end_y"])
        ax_e.scatter([mx], [my], s=75, c="#219EBC", marker="D", edgecolors="black", zorder=6, label=f"Macro tgt C{st_last['target_cid']}")
        ax_e.plot([pos_end[rep_id, 0], mx], [pos_end[rep_id, 1], my], linestyle="--", color="#219EBC", linewidth=1.3)
    for c in rep_cls:
        ax_e.scatter([float(c["cx"])], [float(c["cy"])], s=55, c="#FFB703", marker="*", edgecolors="black", zorder=7)
        ax_e.annotate(
            f"C{c['assoc_cid']}\neff0={c['assoc_comm_eff0']}",
            (float(c["cx"]), float(c["cy"])),
            xytext=(-50, 10),
            textcoords="offset points",
            fontsize=7.6,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FFF3CD", "alpha": 0.92},
        )
    ax_e.legend(loc="lower right", fontsize=7.5)
    ax_e.set_title("(E) Community Target vs Residual Cluster")

    # F. Unexplored GT Free Space, Reachable Belief Viewpoint & Trajectories
    rgb_gt_unk = np.full((h, w, 3), 0.18, dtype=np.float32)
    rgb_gt_unk[(gt == 255) & (bel == 255)] = np.array([0.94, 0.95, 0.96], dtype=np.float32)
    rgb_gt_unk[(gt == 255) & (bel != 255)] = np.array([0.92, 0.24, 0.20], dtype=np.float32)
    ax_f.imshow(rgb_gt_unk, origin="upper")
    for ri, tr_raw in enumerate(trajs):
        tr = np.asarray(tr_raw, dtype=np.float32)
        if len(tr) >= 2:
            ax_f.plot(tr[:, 0], tr[:, 1], color="#1D3557" if ri == rep_id else "#457B9D", linewidth=1.2 if ri == rep_id else 0.6, alpha=0.75 if ri == rep_id else 0.35)
    for c in rep_cls:
        vpx, vpy = _to_float(c.get("best_belief_vp_x")), _to_float(c.get("best_belief_vp_y"))
        if vpx is not None and vpy is not None:
            ax_f.scatter([vpx], [vpy], s=95, c="#06D6A0", marker="*", edgecolors="black", linewidths=0.7, zorder=8, label="L2/3 Belief Viewpoint")
    ax_f.scatter(pos_end[rep_id, 0], pos_end[rep_id, 1], s=55, c="#1D3557", edgecolors="white", zorder=7)
    ax_f.legend(loc="lower right", fontsize=7.5)
    ax_f.set_title("(F) Unexplored GT Free, L2/3 Viewpoint & Paths")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"6-Panel Terminal Spatial Diagnosis: {pref['map_name']} / {pref['regime']} (t{pref['trial_id']}, Robot r{rep_id})",
        y=1.01,
        fontsize=11.5,
    )
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig3_spatial_diagnosis_6panel")


# ---------------------------------------------------------------------------
# Figure 4 (Sec 11): Persistent Cluster Lifecycle & 5-Milestone Trajectory
# ---------------------------------------------------------------------------


def plot_fig4_residual_cluster_lifecycle(rollout_data: Dict[str, Any], fig_dir: str) -> None:
    ep_map = {(r["_sub"], r["case_id"], int(r["trial_id"])): r for r in rollout_data["episodes"]}
    to_eps = [r for r in rollout_data["episodes"] if r["outcome_class"] == "no_host_confirmation_timeout"]
    if not to_eps:
        return

    # Select distinct representative terminal clusters across maps
    term_cls = [
        c for c in rollout_data["cluster_audits"]
        if c["step_tag"] == "terminal_end"
        and c["clearance"] == "heavy"
        and (c["_sub"], c["case_id"], int(c["trial_id"])) in ep_map
        and ep_map[(c["_sub"], c["case_id"], int(c["trial_id"]))]["outcome_class"] == "no_host_confirmation_timeout"
    ]
    if not term_cls:
        return

    ct_map = {
        (r["_sub"], r["case_id"], int(r["trial_id"]), int(r["robot_id"]), int(r["cluster_track_id"])): r
        for r in rollout_data["cluster_tracks"]
    }
    st_by_ep_rob: Dict[Tuple[str, str, int, int], Dict[int, Dict[str, str]]] = defaultdict(dict)
    for r in rollout_data["steps"]:
        st_by_ep_rob[(r["_sub"], r["case_id"], int(r["trial_id"]), int(r["robot_id"]))][int(r["step"])] = r

    # Pick up to 8 diverse persistent clusters across distinct maps
    selected: List[Dict[str, Any]] = []
    seen_ep = set()
    for c in sorted(term_cls, key=lambda x: -int(x["cum_steps"])):
        epk = (c["_sub"], c["case_id"], int(c["trial_id"]))
        if epk in seen_ep and len(seen_ep) < 8:
            continue
        seen_ep.add(epk)
        selected.append(c)
        if len(selected) >= 8:
            break

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left panel: Cluster lifecycle bars + 5 milestone markers
    y = np.arange(len(selected))
    for i, c in enumerate(selected):
        ep = ep_map[(c["_sub"], c["case_id"], int(c["trial_id"]))]
        trk = ct_map.get((c["_sub"], c["case_id"], int(c["trial_id"]), int(c["robot_id"]), int(c["track_id"])))
        s_first = int(trk["first_seen_step"]) if trk else int(c["first_seen_step"])
        s_end = int(ep["T_end"])
        t99 = _to_float(ep.get("T99_all_agents"))
        s_mid = int(round(0.65 * int(ep["max_steps"])))
        s_m50 = max(1, s_end - 50)

        col = "#E76F51" if c["primary_f_code"] == "F2" else ("#E9C46A" if c["primary_f_code"] == "F3" else "#219EBC")
        ax1.barh(i, max(1, s_end - s_first), left=s_first, height=0.45, color=col, alpha=0.55, edgecolor="#333333", linewidth=0.7)
        pts_x = [s_first]
        pts_c = ["#264653"]
        pts_m = ["o"]
        if t99 is not None:
            pts_x.append(int(t99))
            pts_c.append("#2A9D8F")
            pts_m.append("s")
        pts_x.extend([s_mid, s_m50, s_end])
        pts_c.extend(["#457B9D", "#8D5A97", "#D62828"])
        pts_m.extend(["^", "D", "X"])
        for px, pc, pm in zip(pts_x, pts_c, pts_m):
            ax1.scatter([px], [i], color=pc, marker=pm, s=42, zorder=5)
        ax1.text(
            s_end + 4,
            i,
            f"{c['primary_f_code']} | {c['pocket_gt_free_px']}px | scan={c['survived_after_self_scan']}",
            va="center",
            fontsize=7.6,
        )

    y_lbls = [
        f"{ep_map[(c['_sub'], c['case_id'], int(c['trial_id']))]['map_name']}/t{c['trial_id']} r{c['robot_id']}"
        for c in selected
    ]
    ax1.set_yticks(y)
    ax1.set_yticklabels(y_lbls, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(int(ep_map[(c["_sub"], c["case_id"], int(c["trial_id"]))]["T_end"]) for c in selected) + 125)
    ax1.set_xlabel("Episode Step")
    ax1.set_title("(a) Persistent Residual Cluster Lifecycles & Milestones")
    ms_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#264653", label="First Seen", markersize=6.5),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#2A9D8F", label="T99 All", markersize=6.5),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#457B9D", label="Mid (65%)", markersize=6.5),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#8D5A97", label="T_end - 50", markersize=6.5),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#D62828", label="T_end", markersize=6.5),
    ]
    ax1.legend(handles=ms_handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=7.5, frameon=True)
    ax1.grid(axis="x", linestyle="--", alpha=0.25)

    # Right panel: Mean state evolution across those exact 5 milestones over all N=16 timeouts
    stages = ["First Seen\n(Cluster)", "T99 All", "Mid (65%)", "T_end - 50", "Terminal\nEnd"]
    vf_m, ceff_m, u_m = [[] for _ in range(5)], [[] for _ in range(5)], [[] for _ in range(5)]
    for c in term_cls:
        ep = ep_map[(c["_sub"], c["case_id"], int(c["trial_id"]))]
        st_m = st_by_ep_rob.get((c["_sub"], c["case_id"], int(c["trial_id"]), int(c["robot_id"])), {})
        if not st_m:
            continue
        t99 = int(float(ep["T99_all_agents"])) if _to_float(ep.get("T99_all_agents")) is not None else int(ep["T_end"])
        s_list = [
            max(1, int(c["first_seen_step"])),
            t99,
            int(round(0.65 * int(ep["max_steps"]))),
            max(1, int(ep["T_end"]) - 50),
            int(ep["T_end"]),
        ]
        for j, sk in enumerate(s_list):
            row = st_m.get(sk) or st_m.get(min(st_m.keys(), key=lambda x: abs(x - sk)))
            vf_m[j].append(float(row["valid_frontier_count"]))
            ceff_m[j].append(float(row["comm_sum_effective_frontier_count"]))
            u_m[j].append(float(row["all_cached_u_gt0"]))

    xs = np.arange(len(stages))
    ax2.plot(xs, [np.mean(v) for v in vf_m], "o-", color="#E76F51", linewidth=2.0, label="valid_frontier_count")
    ax2.plot(xs, [np.mean(v) for v in ceff_m], "s-", color="#2A9D8F", linewidth=2.0, label="comm_effective_frontier_count")
    ax2.plot(xs, [np.mean(v) for v in u_m], "^--", color="#457B9D", linewidth=1.6, label="cached node_utility > 0")
    for j in range(5):
        if j == 0:
            ax2.text(j, np.mean(vf_m[j]) + 2.2, f"{np.mean(vf_m[j]):.1f}", ha="center", va="bottom", fontsize=7.6, color="#E76F51")
            ax2.text(j, np.mean(ceff_m[j]) - 3.6, f"{np.mean(ceff_m[j]):.1f}", ha="center", va="top", fontsize=7.6, color="#2A9D8F")
        else:
            ax2.text(j, np.mean(vf_m[j]) + 2.2, f"{np.mean(vf_m[j]):.1f}", ha="center", va="bottom", fontsize=7.6, color="#E76F51")
            ax2.text(j, np.mean(ceff_m[j]) - 3.0, f"{np.mean(ceff_m[j]):.1f}", ha="center", va="top", fontsize=7.6, color="#2A9D8F")
    ax2.set_ylim(-10, 108)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=8.2)
    ax2.set_ylabel("Mean Count on Residual Heavy Robot")
    ax2.set_title(f"(b) State Collapse Across 5 Milestones (N={len(term_cls)} Clusters)")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.25)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_residual_cluster_lifecycle")


# ---------------------------------------------------------------------------
# Figure 5 (Sec 11): Paired Same-Map Counterfactual Trajectories (H0 vs H1 vs H1b)
# ---------------------------------------------------------------------------


def plot_fig5_paired_trajectories(audit_root: str, fig_dir: str) -> None:
    cf_spatial = os.path.join(audit_root, "counterfactual", "spatial")
    ho_spatial = os.path.join(audit_root, "heldout_validation", "spatial")
    src_dir = cf_spatial if os.path.isdir(cf_spatial) and any(fn.endswith(".npz") for fn in os.listdir(cf_spatial)) else ho_spatial
    if not os.path.isdir(src_dir):
        return
    files = sorted(f for f in os.listdir(src_dir) if f.endswith(".npz"))
    if not files:
        return

    # Group by stem (before __H...)
    by_pair: Dict[str, Dict[str, str]] = defaultdict(dict)
    for f in files:
        if "__STRAT_" in f:
            stem, rest = f.split("__STRAT_", 1)
            strat = rest[:-4]
            by_pair[stem][strat] = os.path.join(src_dir, f)
    valid_stems = [k for k, v in by_pair.items() if len(v) >= 2]
    if not valid_stems:
        return

    # Prefer canonical rescue examples showing H1 vs H1b mechanism separation cleanly
    pref_stems = [s for s in valid_stems if "val_00212" in s] + [s for s in valid_stems if "val_00277" in s]
    chosen_stems = (pref_stems or valid_stems)[:2]
    strats = [s for s in ("H0_Original", "H1_ResidualTarget", "H1b_BeliefViewpoint") if s in by_pair[chosen_stems[0]]]
    if not strats:
        strats = sorted(by_pair[chosen_stems[0]].keys())[:3]

    nrows = len(chosen_stems)
    ncols = len(strats)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.7 * ncols, 4.4 * nrows))
    axes_2d = np.atleast_2d(axes)
    for r_idx, stem in enumerate(chosen_stems):
        for c_idx, strat in enumerate(strats):
            ax = axes_2d[r_idx, c_idx]
            if strat not in by_pair[stem]:
                ax.set_visible(False)
                continue
            dat = np.load(by_pair[stem][strat], allow_pickle=True)
            gt = dat["ground_truth"]
            bel = dat["team_union_belief"]
            trajs = json.loads(str(dat["trajectories_json"][0]))
            pos_end = dat["positions_end"]
            branch_s = int(dat["branch_step_start"][0]) if "branch_step_start" in dat else 0
            outcome = str(dat["outcome_class"][0]) if "outcome_class" in dat else ""
            steps = int(dat["steps"][0]) if "steps" in dat else 0

            h, w = gt.shape[:2]
            rgb = np.full((h, w, 3), 0.18, dtype=np.float32)
            rgb[(gt == 255) & (bel == 255)] = np.array([0.94, 0.95, 0.96], dtype=np.float32)
            rgb[(gt == 255) & (bel != 255)] = np.array([0.92, 0.24, 0.20], dtype=np.float32)
            ax.imshow(rgb, origin="upper")

            for ri, tr_raw in enumerate(trajs):
                tr = np.asarray(tr_raw, dtype=np.float32)
                if len(tr) < 2:
                    continue
                if branch_s > 0 and branch_s < len(tr):
                    ax.plot(tr[:branch_s, 0], tr[:branch_s, 1], color="#ADB5BD", linewidth=0.8, alpha=0.55)
                    ax.plot(tr[branch_s - 1 :, 0], tr[branch_s - 1 :, 1], color=ROBOT_PALETTE[ri % len(ROBOT_PALETTE)], linewidth=1.7, alpha=0.92)
                else:
                    ax.plot(tr[:, 0], tr[:, 1], color=ROBOT_PALETTE[ri % len(ROBOT_PALETTE)], linewidth=1.3, alpha=0.85)
            ax.scatter(pos_end[:, 0], pos_end[:, 1], s=42, c="#111111", edgecolors="white", zorder=6)
            short_s = stem.split("_s", 1)[1] if "_s" in stem else stem
            ax.set_title(f"{short_s} | {strat}\n{outcome} ({steps} steps)", fontsize=9.0)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Paired Counterfactual Trajectories From Identical Snapshots (Pre-Branch Grey, Post-Branch Colored)", y=1.01, fontsize=11.0)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig5_paired_trajectories_h0_h1_h1b")


# ---------------------------------------------------------------------------
# Figure 6 (Sec 11): Grouped Comparison of Success, Premature, NoHC Timeout, Recall Timeout
# ---------------------------------------------------------------------------


def plot_fig6_grouped_outcome_rates(audit_root: str, fig_dir: str) -> None:
    t1 = _read_csv(os.path.join(audit_root, "tables", "table1_failure_taxonomies.csv"))
    t5 = _read_csv(os.path.join(audit_root, "tables", "table5_counterfactual_paired.csv"))
    t6 = _read_csv(os.path.join(audit_root, "tables", "table6_heldout_validation.csv"))
    t7b = _read_csv(os.path.join(audit_root, "tables", "table7b_recall_protocol_exp.csv"))
    bars_data: List[Tuple[str, int, int, int, int, int]] = []
    for r in t1:
        if r["cohort"] in ("R2_Stage4_All120", "R2_Stage4_Unseen84", "R3_All_Pooled"):
            lbl = r["cohort"].replace("R2_Stage4_", "R2 ").replace("R3_", "R3 ").replace("_", " ")
            bars_data.append((
                lbl,
                int(r["N"]),
                int(r["official_success"]),
                int(r["no_host_confirmation_timeout"]),
                int(r["post_confirmation_recall_timeout"]),
                int(r["official_premature_closure"]),
            ))
    for r in t5:
        if r["snapshot_group"] == "Timeout_Baseline_Snaps":
            bars_data.append((
                f"S4 Timeout\n{r['strategy']}",
                int(r["N"]),
                int(r["official_success"]),
                int(r["no_host_confirm_timeout"]),
                int(r["post_confirm_recall_timeout"]),
                int(r["official_premature"]),
            ))
    for r in t6:
        bars_data.append((
            f"S5 Heldout\n{r['strategy']}",
            int(r["N"]),
            int(r["official_success"]),
            int(r["no_host_confirm_timeout"]),
            int(r["post_confirm_recall_timeout"]),
            int(r["official_premature"]),
        ))
    for r in t7b:
        if r["source_mode"] == "ALL_MODES":
            bars_data.append((
                f"S8 Recall\n{r['strategy']}",
                int(r["N"]),
                int(r["official_success"]),
                int(r["no_host_confirm_timeout"]),
                int(r["post_confirm_recall_timeout"]),
                int(r["official_premature"]),
            ))
    if not bars_data:
        return

    fig, ax = plt.subplots(figsize=(11.6, max(4.2, 0.55 * len(bars_data) + 1.5)))
    y = np.arange(len(bars_data))
    n_a = np.array([max(1, d[1]) for d in bars_data], dtype=float)
    s_p = 100.0 * np.array([d[2] for d in bars_data]) / n_a
    nh_p = 100.0 * np.array([d[3] for d in bars_data]) / n_a
    rc_p = 100.0 * np.array([d[4] for d in bars_data]) / n_a
    pr_p = 100.0 * np.array([d[5] for d in bars_data]) / n_a

    ax.barh(y, s_p, color=COLORS["official_success"], label="Official Success")
    ax.barh(y, nh_p, left=s_p, color=COLORS["no_host_confirmation_timeout"], label="No-Confirm Timeout")
    ax.barh(y, rc_p, left=s_p + nh_p, color=COLORS["post_confirmation_recall_timeout"], label="Recall Timeout")
    ax.barh(y, pr_p, left=s_p + nh_p + rc_p, color=COLORS["official_premature_closure"], label="Premature Closure")
    for idx, d in enumerate(bars_data):
        ax.text(101.2, y[idx], f"{d[2]}/{d[1]} ({s_p[idx]:.1f}%)", va="center", fontsize=8.2)
    ax.set_yticks(y)
    ax.set_yticklabels([d[0] for d in bars_data])
    ax.invert_yaxis()
    ax.set_xlim(0, 122)
    ax.set_xlabel("Episode Share (%)")
    ax.set_title("Exact Outcome Attribution Across Audit, Paired Counterfactual & Held-Out Cohorts")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=4, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig6_grouped_outcome_rates")


# ---------------------------------------------------------------------------
# Figure 7 (Sec 11): Steps, Excess/Delta Steps, Distance, Comm & LLM Calls
# ---------------------------------------------------------------------------


def plot_fig7_efficiency_costs(audit_root: str, fig_dir: str) -> None:
    t5 = _read_csv(os.path.join(audit_root, "tables", "table5_counterfactual_paired.csv"))
    t6g = _read_csv(os.path.join(audit_root, "tables", "table6_counterfactual_gains_regressions.csv"))
    t6h = _read_csv(os.path.join(audit_root, "tables", "table6_heldout_validation.csv"))
    src = t6h if t6h else [r for r in t5 if r["snapshot_group"] == "All_Paired_Snaps"]
    if not src:
        return

    fig, axes = plt.subplots(1, 4, figsize=(13.6, 4.2))
    strats = [r["strategy"] for r in src]
    x = np.arange(len(strats))
    cols = [COLORS.get(s, "#457B9D") for s in strats]

    if t6h:
        specs = [
            ("Mean Steps", [float(r["mean_steps"] or 0.0) for r in src], "Steps"),
            ("Mean Total Dist (px)", [float(r["mean_total_dist"] or 0.0) for r in src], "Pixels"),
            ("Mean Total Comm (MB)", [float(r["mean_total_bits"] or 0.0) / 8e6 for r in src], "MB"),
            ("Mean LLM Calls", [float(r["mean_llm_calls"] or 0.0) for r in src], "Calls"),
        ]
    else:
        g_all = [r for r in t6g if r["Snapshot_Group"] == "Timeout_Baseline_Snaps"]
        specs = [
            ("Mean Steps (Timeout Snaps)", [float(r["mean_steps"] or 0.0) for r in src], "Steps"),
            ("Delta Steps vs H0", [float(r["Delta_Steps"] or 0.0) for r in g_all], "Delta Steps"),
            ("Delta Comm vs H0 (KB)", [float(r["Delta_Comm"] or 0.0) / 8000.0 for r in g_all], "KB"),
            ("Delta LLM Calls vs H0", [float(r["Delta_LLM_Calls"] or 0.0) for r in g_all], "Calls"),
        ]

    for ax, (title, vals, ylabel) in zip(axes, specs):
        bars = ax.bar(x[: len(vals)], vals, color=cols[: len(vals)], width=0.52)
        lo = min(0.0, min(vals))
        hi = max(0.0, max(vals))
        span = max(1.0, hi - lo)
        ax.set_ylim(lo - 0.16 * span if lo < 0 else 0.0, hi + 0.16 * span if hi > 0 else 0.1 * span)
        for b, v in zip(bars, vals):
            pad = 0.03 * span
            ax.text(b.get_x() + b.get_width() / 2, v + pad if v >= 0 else v - pad, f"{v:.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.0)
        ax.axhline(0.0, color="#333333", linewidth=0.8)
        short_lbls = {
            "H0_Original": "H0\nOriginal",
            "H1_ResidualTarget": "H1\nResTarget",
            "H1b_BeliefViewpoint": "H1b\nBeliefVP",
        }
        ax.set_xticks(x[: len(vals)])
        ax.set_xticklabels([short_lbls.get(s, s.replace("_", "\n")) for s in strats[: len(vals)]], fontsize=8.0)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9.6)
        ax.grid(axis="y", linestyle="--", alpha=0.25)

    fig.suptitle("Efficiency Cost & Overhead Comparison Across Strategies", y=1.03, fontsize=11.0)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig7_efficiency_cost_comparison")


# ---------------------------------------------------------------------------
# Figure 8 (Sec 11): Recall Propagation Timelines & Blackout Traces (00068, 00070, 00012)
# ---------------------------------------------------------------------------


def _plot_single_recall_panel(ax: plt.Axes, sub_rows: Sequence[Dict[str, str]], title: str) -> None:
    steps = sorted({int(r["step"]) for r in sub_rows})
    by_s: Dict[int, Dict[int, Dict[str, str]]] = defaultdict(dict)
    for r in sub_rows:
        by_s[int(r["step"])][int(r["robot_id"])] = r
    end_rows = by_s[steps[-1]]
    hc_ids = [rid for rid, rr in end_rows.items() if _to_bool(rr["host_confirmed"])]
    miss_peers = [rid for rid, rr in end_rows.items() if not _to_bool(rr["host_confirmed"]) and not _to_bool(rr["recall_received"])]
    # For succeeded recall episodes, track the last peer to receive recall
    if not miss_peers:
        first_rx = {}
        for rid in end_rows:
            if rid in hc_ids:
                continue
            s_rx = next((sk for sk in steps if _to_bool(by_s[sk][rid]["recall_received"])), steps[-1])
            first_rx[rid] = s_rx
        target_pid = max(first_rx, key=first_rx.get) if first_rx else 1
    else:
        target_pid = miss_peers[0]

    for sk in steps:
        if any(_to_bool(rr["blackout_now"]) for rr in by_s[sk].values()):
            ax.axvspan(sk - 0.5, sk + 0.5, color="#F4A261", alpha=0.18, linewidth=0)

    relay_ids = [rid for rid, rr in end_rows.items() if rr["role"] == "RELAY"]
    for hid in hc_ids[:2]:
        dists = [json.loads(by_s[sk][hid]["peer_distances_px"])[target_pid] for sk in steps]
        ax.plot(steps, dists, label=f"Host r{hid} -> r{target_pid}", linewidth=1.5)
    for rid in relay_ids:
        if rid not in hc_ids:
            dists = [json.loads(by_s[sk][rid]["peer_distances_px"])[target_pid] for sk in steps]
            ax.plot(steps, dists, linestyle="--", color="#264653", linewidth=1.3, label=f"RELAY r{rid} -> r{target_pid}")

    ack_steps = [sk for sk in steps if len(json.loads(by_s[sk][target_pid]["rx_ack_from"])) > 0]
    if ack_steps:
        ax.scatter(ack_steps, [16.0] * len(ack_steps), color="#D62828", marker="^", s=35, zorder=6, label=f"r{target_pid} RX ACK(7)")
    for rid in relay_ids:
        sd_step = next((sk for sk in steps if _to_bool(by_s[sk][rid]["stand_down"])), None)
        if sd_step is not None:
            ax.axvline(sd_step, color="#264653", linestyle="-.", linewidth=1.1, label=f"r{rid} stand_down (s={sd_step})")

    ax.set_title(title, fontsize=9.4)
    ax.set_xlabel("Episode Step (Recall Phase)")
    ax.set_ylabel(f"Distance to Peer r{target_pid} (px)")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.25)


def plot_fig8_recall_blackout_trace(audit_root: str, rollout_data: Dict[str, Any], fig_dir: str) -> None:
    rt = rollout_data["recall_traces"]
    if not rt:
        return
    by_k: Dict[Tuple[str, str, int], List[Dict[str, str]]] = defaultdict(list)
    for r in rt:
        by_k[(r["_sub"], r["case_id"], int(r["trial_id"]))].append(r)

    # Pick longest test_00068, longest test_00070, and val_00012 timeout
    k_68 = max([k for k in by_k if "test_00068" in k[1]], key=lambda k: len(by_k[k]), default=None)
    k_70 = max([k for k in by_k if "test_00070" in k[1]], key=lambda k: len(by_k[k]), default=None)
    k_12 = ("full_timeout", "Ours_range_8m_blackout30_s10_val_00012", 1)
    if k_12 not in by_k:
        k_12 = max(by_k.keys(), key=lambda k: len(by_k[k]))

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2))
    ax1, ax2, ax3, ax4 = axes.ravel()
    if k_68:
        _plot_single_recall_panel(ax1, by_k[k_68], f"(a) test_00068 / blackout30 t{k_68[2]} (Succeeded in {len(set(r['step'] for r in by_k[k_68]))} steps)")
    if k_70:
        _plot_single_recall_panel(ax2, by_k[k_70], f"(b) test_00070 / blackout30 t{k_70[2]} (Succeeded in {len(set(r['step'] for r in by_k[k_70]))} steps)")
    _plot_single_recall_panel(ax3, by_k[k_12], f"(c) val_00012 / blackout30 t{k_12[2]} (FAILED 123 steps; ACK7 Ignored)")

    t7_csv = _read_csv(os.path.join(audit_root, "tables", "table7_recall_timeout_audit.csv"))
    if t7_csv:
        ages = np.array([float(r["max_target_comm_age"]) for r in t7_csv])
        durs = np.array([float(r["recall_duration"]) for r in t7_csv])
        cols_r = [COLORS.get(r["outcome_class"], "#457B9D") for r in t7_csv]
        ax4.scatter(ages, durs, c=cols_r, s=58, alpha=0.9, edgecolors="#222222", linewidths=0.6)
        pts = list(zip(t7_csv, ages, durs))
        pts_sorted = sorted(range(len(pts)), key=lambda idx: (pts[idx][1], pts[idx][2]))
        custom_offsets = {
            ("00070", 1, 22, 18): (-14, 14),
            ("00068", 2, 33, 24): (-16, 32),
            ("00068", 4, 34, 8): (-44, -4),
            ("00070", 3, 41, 25): (8, 24),
            ("00002", 1, 43, 15): (14, -8),
            ("00070", 2, 48, 27): (18, 3),
            ("00070", 1, 72, 55): (-4, 8),
            ("00068", 1, 79, 33): (8, 4),
            ("00277", 1, 123, 24): (-8, 10),
            ("00068", 3, 174, 48): (8, 6),
            ("00068", 1, 175, 29): (-46, -6),
            ("00012", 1, 177, 123): (8, -6),
            ("00070", 4, 214, 47): (-38, -12),
        }
        preset_offsets = [(-4, 9), (8, 9), (-42, 10), (9, -8), (-42, -10), (8, -2), (-8, -12), (9, 4)]
        for k, idx in enumerate(pts_sorted):
            r, ag, du = pts[idx]
            short_m = r["case_id"].split("_")[-1]
            key = (short_m, int(r["trial_id"]), int(round(ag)), int(round(du)))
            dx, dy = custom_offsets.get(key, preset_offsets[k % len(preset_offsets)])
            ax4.annotate(
                f"{short_m} t{r['trial_id']}",
                (ag, du),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.2,
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6} if ag < 55 else None,
            )
    ax4.set_xlim(10, 228)
    ax4.set_ylim(0, 134)
    ax4.set_xlabel("Max Target Last-Heard Comm Age During Sweep (steps)")
    ax4.set_ylabel("Recall Phase Duration (steps)")
    ax4.set_title("(d) Recall Duration vs Stale Peer Age (range_8m_blackout30)")
    ax4.grid(True, linestyle="--", alpha=0.25)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig8_recall_blackout_trace")


# ---------------------------------------------------------------------------
# Supplementary Quantitative Plots (3-Level Funnel, Post-99% Signature, 6-Timeout Gallery)
# ---------------------------------------------------------------------------


def plot_suppl_f1_f8_and_signature(audit_root: str, rollout_data: Dict[str, Any], fig_dir: str) -> None:
    t3 = _read_csv(os.path.join(audit_root, "tables", "table3_timeout_audit_f1_f8.csv"))
    if t3:
        f_rows = [r for r in t3 if r["primary_f_code"].startswith("F") and int(r["cluster_count"]) > 0]
        to_keys = {(r["_sub"], r["case_id"], int(r["trial_id"])) for r in rollout_data["episodes"] if r["outcome_class"] == "no_host_confirmation_timeout"}
        cls = [c for c in rollout_data["cluster_audits"] if (c["_sub"], c["case_id"], int(c["trial_id"])) in to_keys and c["step_tag"] == "terminal_end" and c["clearance"] == "heavy"]
        if f_rows and cls:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
            n_tot = max(1, len(cls))
            vals = [
                100.0 * sum(1 for c in cls if int(c["pocket_gt_free_px"]) > 0) / n_tot,
                100.0 * sum(1 for c in cls if int(c["n_level1_reach_within_80"]) > 0) / n_tot,
                100.0 * sum(1 for c in cls if _to_bool(c["best_graph_vf_eliminated"])) / n_tot,
                100.0 * sum(1 for c in cls if int(c["best_belief_cands_cnt"]) > 0) / n_tot,
                100.0 * sum(1 for c in cls if _to_bool(c["best_belief_vf_eliminated"])) / n_tot,
            ]
            cats = ["GT Free > 0", "L1 Graph\nReachable", "L3 Cleared\n(Graph)", "L2 Belief\nViewpoint", "L3 Cleared\n(Belief VP)"]
            cols = ["#457B9D", "#219EBC", "#E76F51", "#52B788", "#2A9D8F"]
            b1 = ax1.bar(np.arange(5), vals, color=cols, width=0.56)
            for b, v in zip(b1, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            ax1.set_xticks(np.arange(5))
            ax1.set_xticklabels(cats, fontsize=8.0)
            ax1.set_ylim(0, 114)
            ax1.set_ylabel("Share of Residual Clusters (%)")
            ax1.set_title(f"(a) 3-Level Reachability & Observability Funnel (N={n_tot})")
            ax1.grid(axis="y", linestyle="--", alpha=0.3)

            fcodes = [r["primary_f_code"] for r in f_rows]
            cnts = [int(r["cluster_count"]) for r in f_rows]
            sec_f8 = [int(r["with_F8_sec"]) for r in f_rows]
            x = np.arange(len(fcodes))
            b2 = ax2.bar(x, cnts, color=["#457B9D", "#E76F51", "#E9C46A", "#219EBC"][: len(fcodes)], width=0.52, label="Primary Class")
            ax2.bar(x, sec_f8, color="none", edgecolor="#1D3557", hatch="//", linewidth=1.2, width=0.52, label="With F8 (comm_eff=0)")
            for b, v, s8 in zip(b2, cnts, sec_f8):
                lbl = f"{v}\n({100.0 * v / n_tot:.1f}%)" + (f"\n[{s8} w/F8]" if s8 > 0 else "")
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, lbl, ha="center", va="bottom", fontsize=8.2)
            ax2.set_xticks(x)
            ax2.set_xticklabels(fcodes)
            ax2.set_ylim(0, max(cnts) * 1.32 + 2)
            ax2.set_ylabel("Terminal Cluster Count")
            ax2.set_title("(b) F1-F8 Root-Cause Classification (F5=0, F7=0)")
            ax2.legend(loc="upper right", fontsize=8.0)
            ax2.grid(axis="y", linestyle="--", alpha=0.3)
            fig.tight_layout()
            _save_fig(fig, fig_dir, "figS1_three_level_f1_f8_breakdown")

    t2 = _read_csv(os.path.join(audit_root, "tables", "table2_post99_waste_and_milestones.csv"))
    if t2:
        succ = next((r for r in t2 if r["outcome_class"] == "official_success"), None)
        to = next((r for r in t2 if r["outcome_class"] == "no_host_confirmation_timeout"), None)
        if succ and to:
            metrics = [
                ("Post-99% Steps\n(T_end - T99_all)", "mean_end_minus_T99_all"),
                ("Max Zero-Scan\nStreak (steps)", "mean_max_zero_scan_streak"),
                ("Post-99% Steps w/\nComm Eff==0 (%)", "post99_vfgt0_comm_eff0_pct"),
                ("Post-99% Steps w/\nRaw fc==0 & vf>0 (%)", "post99_comm_vfgt0_rawfc0_pct"),
                ("Post-99% Steps w/\ncurr==tgt (%)", "post99_curr_eq_tgt_pct"),
            ]
            x = np.arange(len(metrics))
            w = 0.36
            fig, ax = plt.subplots(figsize=(10.5, 4.3))
            v1 = [float(succ[m[1]] or 0.0) for m in metrics]
            v2 = [float(to[m[1]] or 0.0) for m in metrics]
            b1 = ax.bar(x - w / 2, v1, width=w, color=COLORS["official_success"], label=f"Official Success (N={succ['N']})")
            b2 = ax.bar(x + w / 2, v2, width=w, color=COLORS["no_host_confirmation_timeout"], label=f"No-Confirm Timeout (N={to['N']})")
            for b, v in list(zip(b1, v1)) + list(zip(b2, v2)):
                ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0)
            ax.set_xticks(x)
            ax.set_xticklabels([m[0] for m in metrics])
            ax.set_ylabel("Metric Value (Steps / Percentage)")
            ax.set_title("Post-99% Behavioral & Layer-Mismatch Signature: Success vs Unconfirmed Timeout")
            ax.legend(frameon=True)
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            fig.tight_layout()
            _save_fig(fig, fig_dir, "figS2_post99_signature")


def main() -> None:
    audit_root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_AUDIT_ROOT
    fig_dir = os.path.join(audit_root, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    rollout_data = load_all_stage_rollouts(audit_root)

    plot_fig1_coverage_trajectories(rollout_data, fig_dir)
    plot_fig2_frontier_utility_community_curves(rollout_data, fig_dir)
    plot_fig3_spatial_6panel(audit_root, rollout_data, fig_dir)
    plot_fig4_residual_cluster_lifecycle(rollout_data, fig_dir)
    plot_fig5_paired_trajectories(audit_root, fig_dir)
    plot_fig6_grouped_outcome_rates(audit_root, fig_dir)
    plot_fig7_efficiency_costs(audit_root, fig_dir)
    plot_fig8_recall_blackout_trace(audit_root, rollout_data, fig_dir)
    plot_suppl_f1_f8_and_signature(audit_root, rollout_data, fig_dir)


if __name__ == "__main__":
    main()
