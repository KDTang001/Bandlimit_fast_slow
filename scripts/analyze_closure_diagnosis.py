"""Offline analysis, candidate stopping-rule evaluation, and summary plots
for results_closure_diagnosis/.

Reads episode_measurements.csv & counterfactual_results.csv (never modifies
formal code or results_v2/) and writes:
  - replay_parity_table.csv
  - strategy_summary.csv
  - candidate_rules_eval.csv
  - fig_counterfactual_curves.png
  - fig_feature_comparison.png
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import csv
import math
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _to_bool(v: Any) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def _load_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def build_replay_parity(meas_rows: List[Dict[str, str]], out_dir: str) -> Dict[str, Dict[str, str]]:
    post_by_case: Dict[str, Dict[str, str]] = {}
    for r in meas_rows:
        if r["stage"] in ("Tc_post_gg", "T_end_no_closure"):
            post_by_case[r["case_id"]] = r

    parity_rows: List[Dict[str, Any]] = []
    for cid, r in post_by_case.items():
        parity_rows.append(
            {
                "case_id": cid,
                "config": r["config"],
                "regime": r["regime"],
                "seed_idx": r["seed_idx"],
                "seed": r["seed"],
                "map_name": r["map_name"],
                "csv_premature": r["csv_premature_closure"],
                "csv_host_exp": f"{_to_float(r['csv_host_explored_rate'])*100:.2f}%",
                "csv_clo_step": r["csv_steps_to_host_closure"],
                "csv_stop_step": r["csv_steps"],
                "replay_triggered_closure": r["replay_triggered_closure"],
                "replay_class": r["replay_class"],
                "replay_host_exp": f"{_to_float(r['replay_final_host_exp'])*100:.2f}%",
                "replay_union_exp": f"{_to_float(r['replay_final_union_exp'])*100:.2f}%",
                "replay_clo_step": r["replay_T_c"],
                "replay_stop_step": r["replay_T_end"],
                "matches_csv_class": r["replay_matches_csv_class"],
                "gt_largest_comp_m2": f"{_to_float(r['gt_largest_comp_m2']):.2f}",
                "gt_largest_comp_category": r["gt_largest_comp_category"],
            }
        )
    if parity_rows:
        _write_csv(os.path.join(out_dir, "replay_parity_table.csv"), list(parity_rows[0].keys()), parity_rows)
    return post_by_case


def build_strategy_summary(cf_rows: List[Dict[str, str]], out_dir: str) -> List[Dict[str, Any]]:
    cohorts = {
        "All_Triggered": lambda r: True,
        "Ours_Actual_Premature": lambda r: r["config"] == "Ours" and r["replay_class"] == "premature",
        "Ours_Actual_Normal": lambda r: r["config"] == "Ours" and r["replay_class"] == "normal",
        "All_Actual_Premature": lambda r: r["replay_class"] == "premature",
        "All_Actual_Normal": lambda r: r["replay_class"] == "normal",
        "HeuristicFS_All": lambda r: r["config"] == "Heuristic-FS",
    }

    groups: Dict[Tuple[str, str, int, str], List[Dict[str, str]]] = defaultdict(list)
    for r in cf_rows:
        phase = r["phase"]
        k = int(_to_float(r["horizon_k"], -1))
        if phase in ("final", "post_release_final"):
            k_key = -1
            p_key = "final_after_release"
        elif k in (3, 5, 10, 20):
            k_key = k
            p_key = f"horizon_{k}"
        else:
            continue
        for c_name, pred in cohorts.items():
            if pred(r):
                groups[(c_name, r["strategy"], k_key, p_key)].append(r)

    summary_rows: List[Dict[str, Any]] = []
    for (c_name, strat, k_key, p_key), grp in sorted(groups.items()):
        n = len(grp)
        def _ms(col: str) -> Tuple[float, float]:
            vals = [_to_float(x[col]) for x in grp]
            return (float(np.mean(vals)), float(np.std(vals))) if vals else (0.0, 0.0)

        hd_m, hd_s = _ms("host_delta_pp")
        ud_m, ud_s = _ms("union_delta_pp")
        sc_m, _ = _ms("host_scan_new_gt_free_px")
        sy_m, _ = _ms("host_sync_only_gt_free_px")
        gn_m, _ = _ms("host_genuine_team_new_px")
        tu_m, _ = _ms("team_union_new_gt_free_px")
        es_m, _ = _ms("extra_steps")
        ed_m, _ = _ms("extra_dist_host")
        et_m, _ = _ms("extra_dist_team")
        eb_m, _ = _ms("extra_comm_bits")
        emb_m, _ = _ms("extra_comm_mb")
        he_m, _ = _ms("host_exp")
        ue_m, _ = _ms("union_exp")
        rec_cnt = sum(1 for x in grp if _to_bool(x["recovered_from_premature"]))
        reg_cnt = sum(1 for x in grp if _to_bool(x["normal_regressed_below_99"]))
        h99_cnt = sum(1 for x in grp if _to_bool(x["reached_99_host"]))
        pr99_cnt = sum(1 for x in grp if _to_bool(x["post_release_99_host"]))
        vfr_cnt = sum(1 for x in grp if _to_bool(x["valid_frontiers_reappeared_ever"]))
        cand_cnt = sum(1 for x in grp if _to_bool(x["had_valid_candidate"]))
        reach_cnt = sum(1 for x in grp if _to_bool(x["reached_any_target"]))

        summary_rows.append(
            {
                "cohort": c_name,
                "strategy": strat,
                "horizon": p_key,
                "n_cases": n,
                "mean_host_exp_pct": round(he_m * 100.0, 3),
                "mean_union_exp_pct": round(ue_m * 100.0, 3),
                "mean_host_delta_pp": round(hd_m, 4),
                "std_host_delta_pp": round(hd_s, 4),
                "mean_union_delta_pp": round(ud_m, 4),
                "mean_host_scan_new_px": round(sc_m, 1),
                "mean_host_sync_only_px": round(sy_m, 1),
                "mean_host_genuine_team_new_px": round(gn_m, 1),
                "mean_team_union_new_px": round(tu_m, 1),
                "host_99_count": h99_cnt,
                "post_release_99_count": pr99_cnt,
                "recovered_premature_count": rec_cnt,
                "normal_regressed_count": reg_cnt,
                "vf_reappeared_count": vfr_cnt,
                "had_valid_candidate_count": cand_cnt,
                "reached_target_count": reach_cnt,
                "mean_extra_steps": round(es_m, 2),
                "mean_extra_dist_host_px": round(ed_m, 1),
                "mean_extra_dist_team_px": round(et_m, 1),
                "mean_extra_comm_bits": round(eb_m, 1),
                "mean_extra_comm_mb": round(emb_m, 5),
            }
        )
    if summary_rows:
        _write_csv(os.path.join(out_dir, "strategy_summary.csv"), list(summary_rows[0].keys()), summary_rows)
    return summary_rows


def evaluate_candidate_rules(
    post_by_case: Dict[str, Dict[str, str]],
    cf_rows: List[Dict[str, str]],
    out_dir: str,
) -> List[Dict[str, Any]]:
    """Offline evaluation of candidate stopping conditions (Part 6)."""
    # Index E_ResPocket@10, E_ResPocket@20, and B_Delay10@10 per case for cost & recovery estimation
    cf_lookup: Dict[Tuple[str, str, int], Dict[str, str]] = {}
    for r in cf_rows:
        k = int(_to_float(r["horizon_k"], -1))
        if r["phase"] in ("budget_checkpoint", "checkpoint", "checkpoint_after_done") and k in (3, 5, 10, 20):
            cf_lookup[(r["case_id"], r["strategy"], k)] = r

    triggered = [r for r in post_by_case.values() if r["stage"] == "Tc_post_gg"]
    prem_cases = [r for r in triggered if r["replay_class"] == "premature"]
    norm_cases = [r for r in triggered if r["replay_class"] == "normal"]

    # Rules take form: trigger_extra(row) -> bool (True = delay/supplement, False = allow immediate stop)
    rules: List[Tuple[str, str, Any, str, int]] = [
        ("R1_Current_VF_eq_0", "always_stop", lambda r: False, "A_Original", 10),
    ]
    for T in (0, 2, 4, 6, 8, 12, 16):
        rules.append(
            (f"R2_CachedMaxU_gt_{T}", f"all_cached_u_max>{T}", (lambda t: lambda r: _to_float(r["all_cached_u_max"]) > t)(T), "C_MaxUtil", 10)
        )
        rules.append(
            (f"R2_FreshReachMaxU_gt_{T}", f"all_fresh_u_max>{T}", (lambda t: lambda r: _to_float(r["all_fresh_u_max"]) > t)(T), "E_ResPocket", 10)
        )
    for N in (0, 1, 2, 4, 8, 12):
        rules.append(
            (f"R3_CachedReachUnvisPos_gt_{N}", f"all_cached_reach_unvis_u_gt0>{N}", (lambda n: lambda r: _to_float(r["all_cached_reach_unvis_u_gt0"]) > n)(N), "C_MaxUtil", 10)
        )
        rules.append(
            (f"R3_FreshReachPos_gt_{N}", f"all_fresh_reach_u_gt0>{N}", (lambda n: lambda r: _to_float(r["all_fresh_reach_u_gt0"]) > n)(N), "E_ResPocket", 10)
        )
    for K in (0, 2, 4, 8, 12, 16):
        rules.append(
            (f"R4_FreshReachDedupFr_gt_{K}", f"all_fresh_reach_dedup_fr>{K}", (lambda k: lambda r: _to_float(r["all_fresh_reach_dedup_fr"]) > k)(K), "E_ResPocket", 10)
        )
    for B_blk in (4, 6, 8, 10, 12):
        rules.append(
            (f"R5_BeliefPocketInt_ge_{B_blk}", f"top_E_pocket_int_blocks>={B_blk}", (lambda b: lambda r: _to_float(r["top_E_pocket_int_blocks"]) >= b)(B_blk), "E_ResPocket", 10)
        )
    for S_min in (1.0, 2.0, 5.0, 10.0, 20.0):
        rules.append(
            (f"R5_TopEScore_ge_{S_min}", f"top_E_score>={S_min}", (lambda s: lambda r: _to_float(r["top_E_score"]) >= s)(S_min), "E_ResPocket", 10)
        )
    rules.extend(
        [
            ("R6_Delay5_Orig", "always_delay_5_orig", lambda r: True, "B_Delay10", 5),
            ("R6_Delay10_Orig", "always_delay_10_orig", lambda r: True, "B_Delay10", 10),
            ("R6_SuppE_5", "always_E_5", lambda r: True, "E_ResPocket", 5),
            ("R6_SuppE_10", "always_E_10", lambda r: True, "E_ResPocket", 10),
            ("R6_SuppE_20", "always_E_20", lambda r: True, "E_ResPocket", 20),
            ("R6_GateE_SmallIntOrPocket10", "top_E_score>=5 or rej_small_int>0 or belief_elig_int>=8", lambda r: (_to_float(r["top_E_score"]) >= 5.0 or _to_float(r["rej_small_int_pocket_clusters"]) > 0 or _to_float(r["belief_largest_elig_int_pocket_blocks"]) >= 8), "E_ResPocket", 10),
            ("R6_GateE_SmallIntOrPocket20", "top_E_score>=5 or rej_small_int>0 or belief_elig_int>=8 @20", lambda r: (_to_float(r["top_E_score"]) >= 5.0 or _to_float(r["rej_small_int_pocket_clusters"]) > 0 or _to_float(r["belief_largest_elig_int_pocket_blocks"]) >= 8), "E_ResPocket", 20),
        ]
    )

    out_rows: List[Dict[str, Any]] = []
    for rname, cond_desc, pred, strat, horizon in rules:
        tp = sum(1 for r in prem_cases if pred(r))
        fn = len(prem_cases) - tp
        fp = sum(1 for r in norm_cases if pred(r))
        tn = len(norm_cases) - fp

        rec_prem = 0
        steps_list = []
        dist_list = []
        bits_list = []
        for r in triggered:
            if pred(r):
                cf = cf_lookup.get((r["case_id"], strat, horizon))
                if cf is not None:
                    steps_list.append(_to_float(cf["extra_steps"]))
                    dist_list.append(_to_float(cf["extra_dist_host"]))
                    bits_list.append(_to_float(cf["extra_comm_bits"]))
                    if _to_bool(cf["recovered_from_premature"]):
                        rec_prem += 1
            else:
                steps_list.append(0.0)
                dist_list.append(0.0)
                bits_list.append(0.0)

        out_rows.append(
            {
                "rule_name": rname,
                "condition": cond_desc,
                "paired_strategy": f"{strat}@{horizon}",
                "n_premature": len(prem_cases),
                "n_normal": len(norm_cases),
                "TP_premature_caught": tp,
                "FN_premature_missed": fn,
                "FP_normal_triggered": fp,
                "TN_normal_skipped": tn,
                "premature_capture_rate": round(tp / max(1, len(prem_cases)), 3),
                "normal_false_trigger_rate": round(fp / max(1, len(norm_cases)), 3),
                "premature_recovered_count": rec_prem,
                "mean_extra_steps_all": round(float(np.mean(steps_list)) if steps_list else 0.0, 2),
                "mean_extra_dist_host_all": round(float(np.mean(dist_list)) if dist_list else 0.0, 1),
                "mean_extra_bits_all": round(float(np.mean(bits_list)) if bits_list else 0.0, 1),
            }
        )

    _write_csv(os.path.join(out_dir, "candidate_rules_eval.csv"), list(out_rows[0].keys()), out_rows)
    return out_rows


def plot_counterfactual_curves(cf_rows: List[Dict[str, str]], out_dir: str) -> None:
    strategies = [
        ("A_Original", "A. Original", "#555555", "--", "o"),
        ("B_Delay10", "B. Delay-10", "#1f77b4", "-.", "s"),
        ("C_MaxUtil", "C. Max-Utility", "#d62728", "-", "^"),
        ("D_UtilDist", "D. Utility-Dist", "#ff7f0e", "-", "D"),
        ("E_ResPocket", "E. Residual-Pocket", "#2ca02c", "-", "*"),
    ]
    panels = [
        ("Actual Premature Episodes", lambda r: r["replay_class"] == "premature"),
        ("Actual Normal Episodes (>=99%)", lambda r: r["replay_class"] == "normal"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=150)
    for col_idx, (ptitle, pred) in enumerate(panels):
        sub = [r for r in cf_rows if pred(r) and r["phase"] not in ("final", "post_release_final")]
        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]

        for s_key, s_lbl, col, ls, mk in strategies:
            ks_avail = (3, 5, 10) if s_key == "B_Delay10" else (3, 5, 10, 20)
            xs = [0]
            ys_host = [0.0]
            ys_scan = [0.0]
            for k in ks_avail:
                rows_k = [r for r in sub if r["strategy"] == s_key and int(_to_float(r["horizon_k"], -1)) == k]
                if not rows_k:
                    continue
                xs.append(k)
                ys_host.append(float(np.mean([_to_float(r["host_delta_pp"]) for r in rows_k])))
                ys_scan.append(float(np.mean([_to_float(r["host_scan_new_gt_free_px"]) for r in rows_k])))

            ax_top.plot(xs, ys_host, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=7, label=s_lbl)
            ax_bot.plot(xs, ys_scan, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=7, label=s_lbl)

        ax_top.set_title(f"{ptitle}\nHost Explored Delta (pp)", fontsize=10.5, weight="bold")
        ax_top.set_ylabel("Mean Delta Host Coverage (pp)")
        ax_top.set_xticks([0, 3, 5, 10, 20])
        ax_top.grid(True, linestyle=":", alpha=0.5)
        ax_top.legend(fontsize=8)

        ax_bot.set_title("Genuine Self-Scanned New GT Free Pixels", fontsize=10.5, weight="bold")
        ax_bot.set_xlabel("Supplementary Budget k (steps)")
        ax_bot.set_ylabel("Mean Self-Scanned Free Pixels")
        ax_bot.set_xticks([0, 3, 5, 10, 20])
        ax_bot.grid(True, linestyle=":", alpha=0.5)

    fig.suptitle("Counterfactual Supplementary Exploration Curves (Paired at T_c)", fontsize=12.5, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(out_dir, "fig_counterfactual_curves.png"), dpi=150)
    plt.close(fig)


def plot_feature_comparison(post_by_case: Dict[str, Dict[str, str]], out_dir: str) -> None:
    triggered = [r for r in post_by_case.values() if r["stage"] == "Tc_post_gg"]
    prem = [r for r in triggered if r["replay_class"] == "premature"]
    norm = [r for r in triggered if r["replay_class"] == "normal"]
    if not triggered:
        return

    metrics = [
        ("all_cached_u_max", "Cached Max Utility"),
        ("all_fresh_u_max", "Fresh Max Utility"),
        ("all_fresh_reach_u_gt0", "Reachable Fresh u>0 Nodes"),
        ("all_fresh_reach_dedup_fr", "Reachable Fresh Dedup Fr"),
        ("belief_largest_elig_int_pocket_blocks", "Belief Interior Pocket (blk)"),
        ("top_E_score", "Residual-Pocket Top Score"),
        ("rej_small_int_pocket_clusters", "Rejected SmallInt Clusters"),
        ("gt_rem_team_free_m2", "GT Team Unexplored (m2, eval only)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.0), dpi=150)
    rng = np.random.default_rng(0)
    for ax, (col, title) in zip(axes.ravel(), metrics):
        vp = [_to_float(r[col]) for r in prem]
        vn = [_to_float(r[col]) for r in norm]
        bp = ax.boxplot(
            [vn, vp],
            patch_artist=True,
            widths=0.45,
        )
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"Normal\n(n={len(vn)})", f"Premature\n(n={len(vp)})"])
        bp["boxes"][0].set_facecolor("#a6cee3")
        bp["boxes"][1].set_facecolor("#fb9a99")
        if vn:
            ax.scatter(np.full(len(vn), 1.0) + rng.uniform(-0.1, 0.1, len(vn)), vn, s=24, c="#1f78b4", alpha=0.85, zorder=5)
        if vp:
            ax.scatter(np.full(len(vp), 2.0) + rng.uniform(-0.1, 0.1, len(vp)), vp, s=28, c="#e31a1c", alpha=0.9, zorder=5)
        ax.set_title(title, fontsize=9.5, weight="bold")
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax.tick_params(labelsize=8)

    fig.suptitle("At-Closure (T_c, Post-Graph Update) Features: Normal vs Premature", fontsize=12.5, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(out_dir, "fig_feature_comparison.png"), dpi=150)
    plt.close(fig)


def build_pooled_supplement_outputs(
    prim_meas: List[Dict[str, str]],
    prim_cf: List[Dict[str, str]],
    out_dir: str,
) -> None:
    """Emit clearly separated Unique-5/All-6 premature pooled tables & plots when premature_capture exists."""
    supp_dir = os.path.join(out_dir, "premature_capture")
    supp_m = _load_csv(os.path.join(supp_dir, "premature_measurements.csv"))
    supp_c = _load_csv(os.path.join(supp_dir, "premature_counterfactuals.csv"))
    if not supp_m or not supp_c:
        return

    prim_post = [r for r in prim_meas if r["stage"] == "Tc_post_gg"]
    supp_post = [r for r in supp_m if r["stage"] == "Tc_post_gg"]
    norm_rows = [r for r in prim_post if r["replay_class"] == "normal"]
    prim_prem = [r for r in prim_post if r["replay_class"] == "premature"]
    uniq5_rows = prim_prem + [
        r for r in supp_post if not r["case_id"].startswith("Ours_range_12m_drop50_s25_val_00277")
    ]
    uniq4_ours_rows = [r for r in uniq5_rows if r["config"] == "Ours"]
    all6_rows = prim_prem + supp_post

    cohort_cids = {
        "Primary_Normal_14": {r["case_id"] for r in norm_rows},
        "Primary_Premature_3": {r["case_id"] for r in prim_prem},
        "Unique5_Premature": {r["case_id"] for r in uniq5_rows},
        "Unique4_Ours_Premature": {r["case_id"] for r in uniq4_ours_rows},
        "All6_Premature": {r["case_id"] for r in all6_rows},
    }
    all_cf = prim_cf + supp_c

    groups: Dict[Tuple[str, str, int, str], List[Dict[str, str]]] = defaultdict(list)
    for r in all_cf:
        phase = r["phase"]
        k = int(_to_float(r["horizon_k"], -1))
        if phase in ("final", "post_release_final"):
            k_key, p_key = -1, "final_after_release"
        elif k in (3, 5, 10, 20):
            k_key, p_key = k, f"horizon_{k}"
        else:
            continue
        for c_name, cids in cohort_cids.items():
            if r["case_id"] in cids:
                groups[(c_name, r["strategy"], k_key, p_key)].append(r)

    ps_rows: List[Dict[str, Any]] = []
    for (c_name, strat, _k_key, p_key), grp in sorted(groups.items()):
        n = len(grp)
        ps_rows.append(
            {
                "cohort": c_name,
                "strategy": strat,
                "horizon": p_key,
                "n_cases": n,
                "mean_host_exp_pct": round(float(np.mean([_to_float(x["host_exp"]) for x in grp])) * 100.0, 3),
                "mean_union_exp_pct": round(float(np.mean([_to_float(x["union_exp"]) for x in grp])) * 100.0, 3),
                "mean_host_delta_pp": round(float(np.mean([_to_float(x["host_delta_pp"]) for x in grp])), 4),
                "mean_union_delta_pp": round(float(np.mean([_to_float(x["union_delta_pp"]) for x in grp])), 4),
                "mean_host_scan_new_px": round(float(np.mean([_to_float(x["host_scan_new_gt_free_px"]) for x in grp])), 1),
                "mean_host_sync_only_px": round(float(np.mean([_to_float(x["host_sync_only_gt_free_px"]) for x in grp])), 1),
                "mean_team_union_new_px": round(float(np.mean([_to_float(x["team_union_new_gt_free_px"]) for x in grp])), 1),
                "host_99_count": sum(1 for x in grp if _to_bool(x["reached_99_host"])),
                "union_99_count": sum(1 for x in grp if _to_bool(x["reached_99_union"])),
                "post_release_99_count": sum(1 for x in grp if _to_bool(x["post_release_99_host"])),
                "recovered_premature_count": sum(1 for x in grp if _to_bool(x["recovered_from_premature"])),
                "mean_extra_steps": round(float(np.mean([_to_float(x["extra_steps"]) for x in grp])), 2),
                "mean_extra_dist_host_px": round(float(np.mean([_to_float(x["extra_dist_host"]) for x in grp])), 1),
                "mean_extra_dist_team_px": round(float(np.mean([_to_float(x["extra_dist_team"]) for x in grp])), 1),
                "mean_extra_comm_kb": round(float(np.mean([_to_float(x["extra_comm_bits"]) for x in grp])) / 8192.0, 2),
            }
        )
    if ps_rows:
        _write_csv(os.path.join(out_dir, "pooled_strategy_summary.csv"), list(ps_rows[0].keys()), ps_rows)

    # Pooled candidate rules on Unique-5 Premature vs Primary Normal-14
    cf_lookup: Dict[Tuple[str, str, str], Dict[str, str]] = {}
    for r in all_cf:
        if r["phase"] in ("final", "post_release_final"):
            cf_lookup[(r["case_id"], r["strategy"], "final")] = r
        elif r["phase"] in ("budget_checkpoint", "checkpoint", "checkpoint_after_done"):
            k = int(_to_float(r["horizon_k"], -1))
            if k in (3, 5, 10, 20):
                cf_lookup[(r["case_id"], r["strategy"], f"h{k}")] = r

    pooled_rules: List[Tuple[str, str, Any, str, str]] = [
        ("R1_Current_VF_eq_0", "always_stop", lambda r: False, "A_Original", "final"),
        ("R2_CachedMaxU_gt_0", "all_cached_u_max>0", lambda r: _to_float(r["all_cached_u_max"]) > 0, "C_MaxUtil", "h20"),
        ("R2_CachedMaxU_gt_4", "all_cached_u_max>4", lambda r: _to_float(r["all_cached_u_max"]) > 4, "C_MaxUtil", "h20"),
        ("R2_CachedMaxU_gt_5", "all_cached_u_max>5", lambda r: _to_float(r["all_cached_u_max"]) > 5, "C_MaxUtil", "h20"),
        ("R2_CachedMaxU_gt_6", "all_cached_u_max>6", lambda r: _to_float(r["all_cached_u_max"]) > 6, "C_MaxUtil", "h20"),
        ("R2_CachedMaxU_gt_8", "all_cached_u_max>8", lambda r: _to_float(r["all_cached_u_max"]) > 8, "C_MaxUtil", "h20"),
        ("R3_ReachUnvisPos_gt_8", "all_cached_reach_unvis_u_gt0>8", lambda r: _to_float(r["all_cached_reach_unvis_u_gt0"]) > 8, "D_UtilDist", "h20"),
        ("R3_ReachUnvisPos_gt_11", "all_cached_reach_unvis_u_gt0>11", lambda r: _to_float(r["all_cached_reach_unvis_u_gt0"]) > 11, "D_UtilDist", "h20"),
        ("R3_ReachUnvisPos_gt_14", "all_cached_reach_unvis_u_gt0>14", lambda r: _to_float(r["all_cached_reach_unvis_u_gt0"]) > 14, "D_UtilDist", "h20"),
        ("R3_GGPos_gt_11", "gg_cached_u_gt0>11", lambda r: _to_float(r["gg_cached_u_gt0"]) > 11, "D_UtilDist", "h20"),
        ("R4_FreshReachDedup_gt_8", "all_fresh_reach_dedup_fr>8", lambda r: _to_float(r["all_fresh_reach_dedup_fr"]) > 8, "E_ResPocket", "h20"),
        ("R4_FreshReachDedup_gt_12", "all_fresh_reach_dedup_fr>12", lambda r: _to_float(r["all_fresh_reach_dedup_fr"]) > 12, "E_ResPocket", "h20"),
        ("R4b_CachedSumU_ge_40", "all_cached_u_sum>=40", lambda r: _to_float(r["all_cached_u_sum"]) >= 40, "C_MaxUtil", "h20"),
        ("R4c_RejExtHull_ge_3", "rej_exterior_hull_clusters>=3", lambda r: _to_float(r["rej_exterior_hull_clusters"]) >= 3, "C_MaxUtil", "h20"),
        ("R4d_RejExtHull_ge_3_and_u>=12", "rej_exterior_hull>=3 and u_gt0>=12", lambda r: _to_float(r["rej_exterior_hull_clusters"]) >= 3 and _to_float(r["all_cached_u_gt0"]) >= 12, "C_MaxUtil", "h20"),
        ("R5_TopEScore_ge_2.0", "top_E_score>=2.0", lambda r: _to_float(r["top_E_score"]) >= 2.0, "E_ResPocket", "h20"),
        ("R5_TopEScore_ge_4.0", "top_E_score>=4.0", lambda r: _to_float(r["top_E_score"]) >= 4.0, "E_ResPocket", "h20"),
        ("R5_BeliefPktInt_ge_8", "top_E_pocket_int_blocks>=8", lambda r: _to_float(r["top_E_pocket_int_blocks"]) >= 8, "E_ResPocket", "h20"),
        ("R6_Delay10_Always", "always_delay_10", lambda r: True, "B_Delay10", "h10"),
        ("R6_SuppC_20_Always", "always_C_20", lambda r: True, "C_MaxUtil", "h20"),
    ]
    pr_rows: List[Dict[str, Any]] = []
    pooled_eval_cases = uniq5_rows + norm_rows
    for rname, cond, pred, strat, hkey in pooled_rules:
        tp5 = sum(1 for r in uniq5_rows if pred(r))
        tp6 = sum(1 for r in all6_rows if pred(r))
        fp14 = sum(1 for r in norm_rows if pred(r))
        rec5_h = sum(
            1 for r in uniq5_rows
            if pred(r) and _to_bool(cf_lookup[(r["case_id"], strat, hkey)]["recovered_from_premature"])
        )
        rec5_fin = sum(
            1 for r in uniq5_rows
            if pred(r) and _to_bool(cf_lookup[(r["case_id"], strat, "final")]["recovered_from_premature"])
        )
        rec6_fin = sum(
            1 for r in all6_rows
            if pred(r) and _to_bool(cf_lookup[(r["case_id"], strat, "final")]["recovered_from_premature"])
        )
        steps_all, dist_all, kb_all = [], [], []
        for r in pooled_eval_cases:
            if pred(r):
                cf = cf_lookup[(r["case_id"], strat, hkey)]
                steps_all.append(_to_float(cf["extra_steps"]))
                dist_all.append(_to_float(cf["extra_dist_host"]))
                kb_all.append(_to_float(cf["extra_comm_bits"]) / 8192.0)
            else:
                steps_all.append(0.0)
                dist_all.append(0.0)
                kb_all.append(0.0)
        pr_rows.append(
            {
                "rule_name": rname,
                "condition": cond,
                "paired_strategy": f"{strat}@{hkey}",
                "TP_uniq5": f"{tp5}/5",
                "TP_all6": f"{tp6}/6",
                "FP_norm14": f"{fp14}/14",
                "capture_rate_uniq5": round(tp5 / 5.0, 3),
                "false_trigger_rate_14": round(fp14 / 14.0, 3),
                "rec_host_uniq5_budget": f"{rec5_h}/5",
                "rec_host_uniq5_post_rel": f"{rec5_fin}/5",
                "rec_host_all6_post_rel": f"{rec6_fin}/6",
                "mean_extra_steps_n19": round(float(np.mean(steps_all)), 2),
                "mean_extra_dist_host_n19": round(float(np.mean(dist_all)), 1),
                "mean_extra_comm_kb_n19": round(float(np.mean(kb_all)), 2),
            }
        )
    _write_csv(os.path.join(out_dir, "pooled_candidate_rules_eval.csv"), list(pr_rows[0].keys()), pr_rows)

    # Pooled Counterfactual Curves (Unique-5 Premature vs Normal-14)
    strategies = [
        ("A_Original", "A. Original", "#555555", "--", "o"),
        ("B_Delay10", "B. Delay-10", "#1f77b4", "-.", "s"),
        ("C_MaxUtil", "C. Max-Utility", "#d62728", "-", "^"),
        ("D_UtilDist", "D. Utility-Dist", "#ff7f0e", "-", "D"),
        ("E_ResPocket", "E. Residual-Pocket", "#2ca02c", "-", "*"),
    ]
    panels = [
        ("Unique Premature Episodes (n=5)", cohort_cids["Unique5_Premature"]),
        ("Primary Normal Episodes (>=99%, n=14)", cohort_cids["Primary_Normal_14"]),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 12.0), dpi=150)
    for col_idx, (ptitle, cids) in enumerate(panels):
        sub = [r for r in all_cf if r["case_id"] in cids and r["phase"] not in ("final", "post_release_final")]
        ax_h, ax_u, ax_s = axes[0, col_idx], axes[1, col_idx], axes[2, col_idx]
        for s_key, s_lbl, col, ls, mk in strategies:
            ks_avail = (3, 5, 10) if s_key == "B_Delay10" else (3, 5, 10, 20)
            xs, yh, yu, ys = [0], [0.0], [0.0], [0.0]
            for k in ks_avail:
                rk = [r for r in sub if r["strategy"] == s_key and int(_to_float(r["horizon_k"], -1)) == k]
                if not rk:
                    continue
                xs.append(k)
                yh.append(float(np.mean([_to_float(r["host_delta_pp"]) for r in rk])))
                yu.append(float(np.mean([_to_float(r["union_delta_pp"]) for r in rk])))
                ys.append(float(np.mean([_to_float(r["host_scan_new_gt_free_px"]) for r in rk])))
            ax_h.plot(xs, yh, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=7, label=s_lbl)
            ax_u.plot(xs, yu, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=7, label=s_lbl)
            ax_s.plot(xs, ys, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=7, label=s_lbl)
        ax_h.set_title(f"{ptitle}\nHost Explored Delta (pp)", fontsize=10.5, weight="bold")
        ax_h.set_ylabel("Mean Delta Host Coverage (pp)")
        ax_u.set_title("Team Union Explored Delta (pp)", fontsize=10.5, weight="bold")
        ax_u.set_ylabel("Mean Delta Union Coverage (pp)")
        ax_s.set_title("Host Genuine Self-Scanned New GT Free Pixels", fontsize=10.5, weight="bold")
        ax_s.set_xlabel("Supplementary Budget k (steps)")
        ax_s.set_ylabel("Mean Self-Scanned Free Pixels")
        for ax in (ax_h, ax_u, ax_s):
            ax.set_xticks([0, 3, 5, 10, 20])
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(fontsize=8)
    fig.suptitle("Pooled Counterfactual Exploration Curves (Unique-5 Premature vs Normal-14)", fontsize=12.5, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(out_dir, "fig_pooled_counterfactual_curves.png"), dpi=150)
    plt.close(fig)

    # Pooled Feature Comparison (Normal-14 vs Unique-5 Premature)
    feat_metrics = [
        ("all_cached_u_max", "Cached Max Utility"),
        ("gg_cached_u_gt0", "Global-Graph u>0 Nodes"),
        ("all_cached_u_sum", "All-Nodes Cached Sum Utility"),
        ("all_fresh_reach_dedup_fr", "Reachable Fresh Dedup Fr"),
        ("rej_exterior_hull_clusters", "Rejected ExtHull Clusters"),
        ("top_E_score", "Residual-Pocket Top Score"),
        ("all_cached_min_dist_u_gt0", "Min Shortest Dist to u>0 (px)"),
        ("gt_rem_team_free_m2", "GT Team Unexplored (m2, eval)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.0), dpi=150)
    rng = np.random.default_rng(1)
    for ax, (col, title) in zip(axes.ravel(), feat_metrics):
        vn = [_to_float(r[col]) for r in norm_rows]
        vp = [_to_float(r[col]) for r in uniq5_rows]
        bp = ax.boxplot([vn, vp], patch_artist=True, widths=0.45)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"Normal\n(n={len(vn)})", f"Unique Prem\n(n={len(vp)})"])
        bp["boxes"][0].set_facecolor("#a6cee3")
        bp["boxes"][1].set_facecolor("#fb9a99")
        ax.scatter(np.full(len(vn), 1.0) + rng.uniform(-0.1, 0.1, len(vn)), vn, s=24, c="#1f78b4", alpha=0.85, zorder=5)
        ax.scatter(np.full(len(vp), 2.0) + rng.uniform(-0.1, 0.1, len(vp)), vp, s=28, c="#e31a1c", alpha=0.9, zorder=5)
        ax.set_title(title, fontsize=9.5, weight="bold")
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax.tick_params(labelsize=8)
    fig.suptitle("Pooled At-Closure (T_c, Post-Graph Update) Features: Normal-14 vs Unique-5 Premature", fontsize=12.5, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(out_dir, "fig_pooled_feature_comparison.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Closure Diagnosis Results")
    parser.add_argument("--output-dir", type=str, default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_closure_diagnosis"))
    args = parser.parse_args()

    meas_rows = _load_csv(os.path.join(args.output_dir, "episode_measurements.csv"))
    cf_rows = _load_csv(os.path.join(args.output_dir, "counterfactual_results.csv"))
    post_by_case = build_replay_parity(meas_rows, args.output_dir)
    summary_rows = build_strategy_summary(cf_rows, args.output_dir)
    rule_rows = evaluate_candidate_rules(post_by_case, cf_rows, args.output_dir)
    plot_counterfactual_curves(cf_rows, args.output_dir)
    plot_feature_comparison(post_by_case, args.output_dir)
    build_pooled_supplement_outputs(meas_rows, cf_rows, args.output_dir)
    print(
        f"[analyze] Generated tables & figures in {args.output_dir}: "
        f"{len(post_by_case)} cases, {len(summary_rows)} summary rows, {len(rule_rows)} rule evals."
    )


if __name__ == "__main__":
    main()
