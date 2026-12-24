"""Round-2 Analysis & Table Generation for Closed-Loop Closure Validation.

Reads saved cohort artifacts from results_closure_validation/{primary_cohort,
repeated_trials, premature_capture, heldout_validation}/ without mixing replay modes
or selection cohorts, and writes comprehensive CSV tables covering Tables 1-6,
marginal diffs B-A / C-A / D-A / C-B / D-B / C-D, McNemar tests, map-clustered
bootstrap 95% CIs, R4d gating evaluations, cost-per-net-success metrics, and
ProcTHOR physical scale / geometric-rejection audits.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from scripts.closure_validation_utils import (  # noqa: E402
    exact_mcnemar_test,
    map_clustered_bootstrap_ci,
    summarize_array,
)

COHORT_SUBDIRS: Tuple[str, ...] = (
    "primary_cohort",
    "repeated_trials",
    "premature_capture",
    "heldout_validation",
)
STRATEGIES: Tuple[str, ...] = ("A_Original", "B_Delay20", "C_MaxUtil20", "D_Sync20")
REGIMES: Tuple[str, ...] = ("ideal", "range_25m", "range_12m_drop50", "range_8m_blackout30")


def _to_bool(v: Any) -> bool:
    return str(v).strip().lower() == "true"


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _to_int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except Exception:
        return default


def _load_csv(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Collect union of keys preserving first row order
    fields: List[str] = list(rows[0].keys())
    seen = set(fields)
    for r in rows[1:]:
        for k in r.keys():
            if k not in seen:
                fields.append(k)
                seen.add(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _load_all_cohorts(root_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    """Load CSVs from each cohort subdirectory, preserving strict dataset_group labels."""
    out: Dict[str, List[Dict[str, Any]]] = {
        "episode_summary": [],
        "branch_results": [],
        "step_measurements": [],
        "replay_consistency": [],
    }
    for sub in COHORT_SUBDIRS:
        sdir = os.path.join(root_dir, sub)
        if not os.path.isdir(sdir):
            continue
        for key in list(out.keys()):
            rows = _load_csv(os.path.join(sdir, f"{key}.csv"))
            for r in rows:
                r["dataset_group"] = sub
                out[key].append(r)
    return out


def _group_subsets(rows: List[Dict[str, Any]]) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Build clean non-mixed cohort/mode groupings for analysis."""
    groups: List[Tuple[str, List[Dict[str, Any]]]] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    for r in rows:
        seen_pairs.add((str(r["dataset_group"]), str(r.get("replay_mode", "controlled"))))
    for dg, rm in sorted(seen_pairs):
        sub = [r for r in rows if r["dataset_group"] == dg and str(r.get("replay_mode", "controlled")) == rm]
        groups.append((f"{dg}__{rm}", sub))
        # Also split heldout_validation / full_eval into unseen vs seen maps explicitly
        if dg == "heldout_validation":
            unseen_sub = [r for r in sub if not _to_bool(r.get("seen_in_round1", False))]
            seen_sub = [r for r in sub if _to_bool(r.get("seen_in_round1", False))]
            if unseen_sub:
                groups.append((f"{dg}_unseen_only__{rm}", unseen_sub))
            if seen_sub:
                groups.append((f"{dg}_seen_only__{rm}", seen_sub))
    return groups


# ---------------------------------------------------------------------------
# Table 1 & Table 2 & Table 3 & Table 5 Builders
# ---------------------------------------------------------------------------


def build_strategy_and_recovery_tables(
    branch_rows: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    t1_rows: List[Dict[str, Any]] = []
    t2_rows: List[Dict[str, Any]] = []
    t3_rows: List[Dict[str, Any]] = []
    t5_rows: List[Dict[str, Any]] = []

    for grp_name, grp_rows in _group_subsets(branch_rows):
        by_snap: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for r in grp_rows:
            by_snap[r["snapshot_id"]][r["strategy"]] = r

        prem_snaps = [
            sid
            for sid, m in by_snap.items()
            if "A_Original" in m and _to_bool(m["A_Original"]["premature_closure"])
        ]

        # Table 1: Overall formal outcomes & Table 3: Pixel decomposition
        for strat in STRATEGIES:
            srows = [m[strat] for m in by_snap.values() if strat in m]
            if not srows:
                continue
            n = len(srows)
            n_succ = sum(1 for r in srows if _to_bool(r["success"]))
            n_prem = sum(1 for r in srows if _to_bool(r["premature_closure"]))
            n_to_ge99 = sum(1 for r in srows if r["termination_reason"] == "timeout_ge99_incomplete_closure")
            n_to_lt99 = sum(1 for r in srows if r["termination_reason"] == "timeout_lt99")
            n_regressed = sum(1 for r in srows if _to_bool(r["successful_baseline_regressed"]))
            n_recovered_prem = sum(1 for r in srows if _to_bool(r["recovered_official_success"]))
            n_recovered_any = sum(
                1
                for sid, m in by_snap.items()
                if strat in m and "A_Original" in m and (not _to_bool(m["A_Original"]["success"])) and _to_bool(m[strat]["success"])
            )

            host_rates = [_to_float(r["official_host_explored_rate"]) * 100.0 for r in srows]
            first_rates = [_to_float(r["first_host_explored_rate"]) * 100.0 for r in srows]
            union_rates = [_to_float(r["team_union_explored_rate"]) * 100.0 for r in srows]
            steps_v = [_to_float(r["T_end"]) for r in srows]
            d_host = [_to_float(r["host_dist_total"]) for r in srows]
            d_team = [_to_float(r["team_dist_total"]) for r in srows]
            comm_mb = [_to_float(r["total_bits"]) / (8.0 * 1024.0 * 1024.0) for r in srows]
            ex_steps = [_to_float(r["extra_steps_from_Tc"]) for r in srows]
            dl_steps = [_to_float(r["delta_steps_vs_A"]) for r in srows]
            dl_comm_kb = [_to_float(r["delta_comm_kb_vs_A"]) for r in srows]

            t1_rows.append(
                {
                    "group": grp_name,
                    "strategy": strat,
                    "N": n,
                    "official_success_n": n_succ,
                    "official_success_pct": round(100.0 * n_succ / n, 2),
                    "premature_n": n_prem,
                    "premature_pct": round(100.0 * n_prem / n, 2),
                    "timeout_ge99_n": n_to_ge99,
                    "timeout_lt99_n": n_to_lt99,
                    "timeout_total_n": n_to_ge99 + n_to_lt99,
                    "recovered_premature_n": n_recovered_prem,
                    "recovered_any_failure_n": n_recovered_any,
                    "regressed_n": n_regressed,
                    "net_success_gain": n_recovered_any - n_regressed,
                    "net_success_premature_only": n_recovered_prem - n_regressed,
                    "official_host_cov_pct_mean": round(float(np.mean(host_rates)), 4),
                    "first_host_cov_pct_mean": round(float(np.mean(first_rates)), 4),
                    "union_cov_pct_mean": round(float(np.mean(union_rates)), 4),
                    "steps_mean": round(float(np.mean(steps_v)), 2),
                    "host_travel_px_mean": round(float(np.mean(d_host)), 1),
                    "team_travel_px_mean": round(float(np.mean(d_team)), 1),
                    "comm_mb_mean": round(float(np.mean(comm_mb)), 4),
                    "extra_steps_from_Tc_mean": round(float(np.mean(ex_steps)), 2),
                    "delta_steps_vs_A_mean": round(float(np.mean(dl_steps)), 2),
                    "delta_comm_kb_vs_A_mean": round(float(np.mean(dl_comm_kb)), 3),
                }
            )

            # Table 3: Exact decomposition
            scan_v = [_to_float(r["host_scan_new_px"]) for r in srows]
            sync_v = [_to_float(r["host_sync_new_px"]) for r in srows]
            tot_v = [_to_float(r["host_total_new_px"]) for r in srows]
            hgen_v = [_to_float(r["host_genuine_team_new_px"]) for r in srows]
            hres_v = [_to_float(r["host_rescan_team_known_px"]) for r in srows]
            tgen_v = [_to_float(r["teammate_genuine_team_new_px"]) for r in srows]
            spre_v = [_to_float(r["sync_preexisting_team_px"]) for r in srows]
            spost_v = [_to_float(r["sync_after_Tc_team_px"]) for r in srows]
            union_v = [_to_float(r["team_union_new_px"]) for r in srows]
            ov_v = [_to_float(r["overlap_new_px"]) for r in srows]
            sum_host_tot = float(sum(tot_v))
            sum_sync = float(sum(sync_v))

            t3_rows.append(
                {
                    "group": grp_name,
                    "subset": "all_snapshots",
                    "strategy": strat,
                    "N": n,
                    "host_total_new_px_mean": round(float(np.mean(tot_v)), 2),
                    "host_scan_new_px_mean": round(float(np.mean(scan_v)), 2),
                    "host_sync_new_px_mean": round(float(np.mean(sync_v)), 2),
                    "sync_preexisting_Tc_px_mean": round(float(np.mean(spre_v)), 2),
                    "sync_after_Tc_px_mean": round(float(np.mean(spost_v)), 2),
                    "host_genuine_team_px_mean": round(float(np.mean(hgen_v)), 2),
                    "host_rescan_known_px_mean": round(float(np.mean(hres_v)), 2),
                    "teammate_genuine_team_px_mean": round(float(np.mean(tgen_v)), 2),
                    "team_union_new_px_mean": round(float(np.mean(union_v)), 2),
                    "overlap_new_px_mean": round(float(np.mean(ov_v)), 2),
                    "sync_share_of_host_gain_pct": round(100.0 * sum_sync / sum_host_tot, 2) if sum_host_tot > 0 else 0.0,
                    "scan_share_of_host_gain_pct": round(100.0 * float(sum(scan_v)) / sum_host_tot, 2) if sum_host_tot > 0 else 0.0,
                }
            )

        # Table 2 & Premature subset of Table 3 + Gap Types I/II/III
        for subset_tag, filter_sids in [
            ("all_baseline_premature", prem_snaps),
            ("Gap_Type_I_team_lt99", [sid for sid in prem_snaps if by_snap[sid]["A_Original"]["gap_type_Tc"] == "Type_I_team_incomplete"]),
            ("Gap_Type_II_host_lt99_union_ge99", [sid for sid in prem_snaps if by_snap[sid]["A_Original"]["gap_type_Tc"] == "Type_II_host_lagging_sync"]),
        ]:
            if not filter_sids:
                continue
            for strat in STRATEGIES:
                prows = [by_snap[sid][strat] for sid in filter_sids if strat in by_snap[sid]]
                if not prows:
                    continue
                np_cnt = len(prows)
                off_rec = sum(1 for r in prows if _to_bool(r["recovered_official_success"]))
                h99 = sum(1 for r in prows if _to_bool(r["reached_99_host"]))
                u99 = sum(1 for r in prows if _to_bool(r["reached_99_union"]))
                t2_rows.append(
                    {
                        "group": grp_name,
                        "premature_subset": subset_tag,
                        "strategy": strat,
                        "baseline_premature_N": np_cnt,
                        "unique_maps_N": len({r["map_name"] for r in prows}),
                        "official_recovery_n": off_rec,
                        "official_recovery_rate_pct": round(100.0 * off_rec / np_cnt, 2),
                        "host_ge99_n": h99,
                        "union_ge99_n": u99,
                        "timeout_ge99_n": sum(1 for r in prows if r["termination_reason"] == "timeout_ge99_incomplete_closure"),
                        "avg_extra_steps_from_Tc": round(float(np.mean([_to_float(r["extra_steps_from_Tc"]) for r in prows])), 2),
                        "avg_delta_steps_vs_A": round(float(np.mean([_to_float(r["delta_steps_vs_A"]) for r in prows])), 2),
                        "avg_extra_comm_kb": round(float(np.mean([_to_float(r["extra_comm_kb"]) for r in prows])), 3),
                        "avg_delta_comm_kb_vs_A": round(float(np.mean([_to_float(r["delta_comm_kb_vs_A"]) for r in prows])), 3),
                        "avg_host_scan_px": round(float(np.mean([_to_float(r["host_scan_new_px"]) for r in prows])), 1),
                        "avg_host_sync_px": round(float(np.mean([_to_float(r["host_sync_new_px"]) for r in prows])), 1),
                        "avg_team_union_px": round(float(np.mean([_to_float(r["team_union_new_px"]) for r in prows])), 1),
                    }
                )
                if subset_tag == "all_baseline_premature":
                    tot_s = float(sum(_to_float(r["host_total_new_px"]) for r in prows))
                    syn_s = float(sum(_to_float(r["host_sync_new_px"]) for r in prows))
                    scn_s = float(sum(_to_float(r["host_scan_new_px"]) for r in prows))
                    t3_rows.append(
                        {
                            "group": grp_name,
                            "subset": "baseline_premature_only",
                            "strategy": strat,
                            "N": np_cnt,
                            "host_total_new_px_mean": round(tot_s / np_cnt, 2),
                            "host_scan_new_px_mean": round(scn_s / np_cnt, 2),
                            "host_sync_new_px_mean": round(syn_s / np_cnt, 2),
                            "sync_preexisting_Tc_px_mean": round(float(np.mean([_to_float(r["sync_preexisting_team_px"]) for r in prows])), 2),
                            "sync_after_Tc_px_mean": round(float(np.mean([_to_float(r["sync_after_Tc_team_px"]) for r in prows])), 2),
                            "host_genuine_team_px_mean": round(float(np.mean([_to_float(r["host_genuine_team_new_px"]) for r in prows])), 2),
                            "host_rescan_known_px_mean": round(float(np.mean([_to_float(r["host_rescan_team_known_px"]) for r in prows])), 2),
                            "teammate_genuine_team_px_mean": round(float(np.mean([_to_float(r["teammate_genuine_team_new_px"]) for r in prows])), 2),
                            "team_union_new_px_mean": round(float(np.mean([_to_float(r["team_union_new_px"]) for r in prows])), 2),
                            "overlap_new_px_mean": round(float(np.mean([_to_float(r["overlap_new_px"]) for r in prows])), 2),
                            "sync_share_of_host_gain_pct": round(100.0 * syn_s / tot_s, 2) if tot_s > 0 else 0.0,
                            "scan_share_of_host_gain_pct": round(100.0 * scn_s / tot_s, 2) if tot_s > 0 else 0.0,
                        }
                    )

        # Table 5: Breakdown by Communication Regime
        for reg in REGIMES:
            reg_snaps = {sid: m for sid, m in by_snap.items() if any(r["regime"] == reg for r in m.values())}
            if not reg_snaps:
                continue
            prem_r = [sid for sid, m in reg_snaps.items() if "A_Original" in m and _to_bool(m["A_Original"]["premature_closure"])]
            for strat in STRATEGIES:
                srows = [m[strat] for m in reg_snaps.values() if strat in m]
                if not srows:
                    continue
                nr = len(srows)
                n_rec = sum(1 for sid in prem_r if strat in reg_snaps[sid] and _to_bool(reg_snaps[sid][strat]["success"]))
                n_succ = sum(1 for r in srows if _to_bool(r["success"]))
                t5_rows.append(
                    {
                        "group": grp_name,
                        "regime": reg,
                        "strategy": strat,
                        "N": nr,
                        "baseline_premature_N": len(prem_r),
                        "recovered_n": n_rec,
                        "recovery_rate_pct": round(100.0 * n_rec / len(prem_r), 2) if prem_r else float("nan"),
                        "success_rate_pct": round(100.0 * n_succ / nr, 2),
                        "host_scan_new_px_mean": round(float(np.mean([_to_float(r["host_scan_new_px"]) for r in srows])), 2),
                        "host_sync_new_px_mean": round(float(np.mean([_to_float(r["host_sync_new_px"]) for r in srows])), 2),
                        "team_union_new_px_mean": round(float(np.mean([_to_float(r["team_union_new_px"]) for r in srows])), 2),
                        "extra_steps_from_Tc_mean": round(float(np.mean([_to_float(r["extra_steps_from_Tc"]) for r in srows])), 2),
                        "delta_steps_vs_A_mean": round(float(np.mean([_to_float(r["delta_steps_vs_A"]) for r in srows])), 2),
                        "extra_comm_kb_mean": round(float(np.mean([_to_float(r["extra_comm_kb"]) for r in srows])), 3),
                        "delta_comm_kb_vs_A_mean": round(float(np.mean([_to_float(r["delta_comm_kb_vs_A"]) for r in srows])), 3),
                    }
                )

    return t1_rows, t2_rows, t3_rows, t5_rows


# ---------------------------------------------------------------------------
# Table 4: Paired Marginal Contributions (B-A, C-A, D-A, C-B, D-B, C-D)
# ---------------------------------------------------------------------------


def build_paired_comparisons_table(branch_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pairs_spec = [
        ("B_Delay20", "A_Original", "B - A"),
        ("C_MaxUtil20", "A_Original", "C - A"),
        ("D_Sync20", "A_Original", "D - A"),
        ("C_MaxUtil20", "B_Delay20", "C - B"),
        ("D_Sync20", "B_Delay20", "D - B"),
        ("C_MaxUtil20", "D_Sync20", "C - D"),
    ]
    out: List[Dict[str, Any]] = []

    for grp_name, grp_rows in _group_subsets(branch_rows):
        by_snap: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for r in grp_rows:
            by_snap[r["snapshot_id"]][r["strategy"]] = r

        subset_filters: List[Tuple[str, List[str]]] = [
            ("all", sorted(by_snap.keys())),
            (
                "baseline_premature",
                [s for s in sorted(by_snap.keys()) if "A_Original" in by_snap[s] and _to_bool(by_snap[s]["A_Original"]["premature_closure"])],
            ),
            (
                "baseline_success",
                [s for s in sorted(by_snap.keys()) if "A_Original" in by_snap[s] and _to_bool(by_snap[s]["A_Original"]["success"])],
            ),
        ]
        for reg in REGIMES:
            sids_r = [s for s in sorted(by_snap.keys()) if any(r["regime"] == reg for r in by_snap[s].values())]
            if sids_r:
                subset_filters.append((f"regime_{reg}", sids_r))

        for sub_tag, sids in subset_filters:
            if not sids:
                continue
            for lhs, rhs, comp_lbl in pairs_spec:
                matched = [(by_snap[s][lhs], by_snap[s][rhs]) for s in sids if lhs in by_snap[s] and rhs in by_snap[s]]
                if not matched:
                    continue
                maps = [x[0]["map_name"] for x in matched]
                n_01 = sum(1 for a, b in matched if (not _to_bool(b["success"])) and _to_bool(a["success"]))
                n_10 = sum(1 for a, b in matched if _to_bool(b["success"]) and (not _to_bool(a["success"])))
                mc = exact_mcnemar_test(n_01, n_10)

                def _diff_stats(col: str, mult: float = 1.0) -> Dict[str, Any]:
                    diffs = [(_to_float(a[col]) - _to_float(b[col])) * mult for a, b in matched]
                    st = summarize_array(diffs)
                    _, lo, hi, k_maps = map_clustered_bootstrap_ci(diffs, maps, n_boot=3000)
                    return {**st, "ci_lo": lo, "ci_hi": hi, "n_unique_maps": k_maps}

                dh = _diff_stats("official_host_explored_rate", 100.0)
                du = _diff_stats("team_union_explored_rate", 100.0)
                dsc = _diff_stats("host_scan_new_px", 1.0)
                dsy = _diff_stats("host_sync_new_px", 1.0)
                dgt = _diff_stats("host_genuine_team_new_px", 1.0)
                dtu = _diff_stats("team_union_new_px", 1.0)
                dst = _diff_stats("T_end", 1.0)
                dhd = _diff_stats("host_dist_total", 1.0)
                dtd = _diff_stats("team_dist_total", 1.0)
                dcb = _diff_stats("total_bits", 1.0 / 8192.0)

                out.append(
                    {
                        "group": grp_name,
                        "subset": sub_tag,
                        "comparison": comp_lbl,
                        "lhs": lhs,
                        "rhs": rhs,
                        "N_pairs": len(matched),
                        "N_unique_maps": dh["n_unique_maps"],
                        "lhs_only_success_n01": n_01,
                        "rhs_only_success_n10": n_10,
                        "net_success_delta": n_01 - n_10,
                        "mcnemar_p_exact": round(mc["p_value"], 6),
                        "delta_host_pp_mean": round(dh["mean"], 4),
                        "delta_host_pp_median": round(dh["median"], 4),
                        "delta_host_pp_min": round(dh["min"], 4),
                        "delta_host_pp_max": round(dh["max"], 4),
                        "delta_host_pp_std": round(dh["std"], 4),
                        "delta_host_pp_ci95_lo": round(dh["ci_lo"], 4),
                        "delta_host_pp_ci95_hi": round(dh["ci_hi"], 4),
                        "delta_union_pp_mean": round(du["mean"], 4),
                        "delta_union_pp_ci95_lo": round(du["ci_lo"], 4),
                        "delta_union_pp_ci95_hi": round(du["ci_hi"], 4),
                        "delta_host_scan_px_mean": round(dsc["mean"], 2),
                        "delta_host_sync_px_mean": round(dsy["mean"], 2),
                        "delta_host_genuine_team_px_mean": round(dgt["mean"], 2),
                        "delta_team_union_px_mean": round(dtu["mean"], 2),
                        "delta_steps_mean": round(dst["mean"], 2),
                        "delta_steps_median": round(dst["median"], 2),
                        "delta_steps_min": round(dst["min"], 2),
                        "delta_steps_max": round(dst["max"], 2),
                        "delta_steps_std": round(dst["std"], 2),
                        "delta_steps_ci95_lo": round(dst["ci_lo"], 2),
                        "delta_steps_ci95_hi": round(dst["ci_hi"], 2),
                        "delta_host_dist_px_mean": round(dhd["mean"], 2),
                        "delta_team_dist_px_mean": round(dtd["mean"], 2),
                        "delta_comm_kb_mean": round(dcb["mean"], 3),
                        "delta_comm_kb_ci95_lo": round(dcb["ci_lo"], 3),
                        "delta_comm_kb_ci95_hi": round(dcb["ci_hi"], 3),
                    }
                )
    return out


# ---------------------------------------------------------------------------
# Table 6 & Cost-Per-Net-Success: Gating Policy Evaluation (Section VII & X)
# ---------------------------------------------------------------------------


def build_gating_and_cost_tables(
    branch_rows: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    gating_rows: List[Dict[str, Any]] = []
    cost_rows: List[Dict[str, Any]] = []

    policies = [
        ("Original", "A_Original", "never"),
        ("Always Delay20", "B_Delay20", "always"),
        ("Always MaxUtil20", "C_MaxUtil20", "always"),
        ("Always Sync20", "D_Sync20", "always"),
        ("R4d + Delay20", "B_Delay20", "r4d"),
        ("R4d + MaxUtil20", "C_MaxUtil20", "r4d"),
        ("R4d + Sync20", "D_Sync20", "r4d"),
    ]

    for grp_name, grp_rows in _group_subsets(branch_rows):
        by_snap: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for r in grp_rows:
            by_snap[r["snapshot_id"]][r["strategy"]] = r
        sids = sorted(by_snap.keys())
        if not sids:
            continue

        for pol_name, strat_target, gate_kind in policies:
            tp = fp = fn = tn = 0
            recovered_prem = recovered_any = regressed = new_timeouts = 0
            exec_rows: List[Dict[str, Any]] = []
            base_rows: List[Dict[str, Any]] = []
            budget_extra_list: List[float] = []

            for sid in sids:
                m = by_snap[sid]
                if "A_Original" not in m or strat_target not in m:
                    continue
                ra = m["A_Original"]
                rt = m[strat_target]
                is_prem = _to_bool(ra["premature_closure"])

                if gate_kind == "never":
                    trig = False
                elif gate_kind == "always":
                    trig = True
                else:
                    trig = _to_bool(ra["r4d_triggered"])

                chosen = rt if trig else ra
                exec_rows.append(chosen)
                base_rows.append(ra)
                budget_extra_list.append(float(_to_int(rt["executed_budget_steps"])) if trig else 0.0)

                if trig and is_prem:
                    tp += 1
                elif trig and (not is_prem):
                    fp += 1
                elif (not trig) and is_prem:
                    fn += 1
                else:
                    tn += 1

                a_ok = _to_bool(ra["success"])
                c_ok = _to_bool(chosen["success"])
                if (not a_ok) and c_ok:
                    recovered_any += 1
                    if is_prem:
                        recovered_prem += 1
                elif a_ok and (not c_ok):
                    regressed += 1
                    if _to_bool(chosen["timeout"]):
                        new_timeouts += 1

            n_tot = len(exec_rows)
            if n_tot == 0:
                continue
            net_succ = recovered_any - regressed
            net_succ_prem = recovered_prem - regressed
            dl_steps_sum = sum(_to_float(r["T_end"]) - _to_float(b["T_end"]) for r, b in zip(exec_rows, base_rows))
            dl_hdist_sum = sum(_to_float(r["host_dist_total"]) - _to_float(b["host_dist_total"]) for r, b in zip(exec_rows, base_rows))
            dl_tdist_sum = sum(_to_float(r["team_dist_total"]) - _to_float(b["team_dist_total"]) for r, b in zip(exec_rows, base_rows))
            dl_comm_kb_sum = sum((_to_float(r["total_bits"]) - _to_float(b["total_bits"])) / 8192.0 for r, b in zip(exec_rows, base_rows))

            prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else float("nan")
            rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else float("nan")
            ftr = float(fp) / float(fp + tn) if (fp + tn) > 0 else float("nan")

            gating_rows.append(
                {
                    "group": grp_name,
                    "policy": pol_name,
                    "N": n_tot,
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "TN": tn,
                    "Precision": round(prec, 4) if not math.isnan(prec) else "N/A",
                    "Recall": round(rec, 4) if not math.isnan(rec) else "N/A",
                    "False_Trigger_Rate": round(ftr, 4) if not math.isnan(ftr) else "N/A",
                    "Recovered": recovered_any,
                    "Recovered_Premature": recovered_prem,
                    "Regressed": regressed,
                    "New_Timeouts": new_timeouts,
                    "NetSuccess": net_succ,
                    "NetSuccess_PrematureOnly": net_succ_prem,
                    "Final_Success_Count": sum(1 for r in exec_rows if _to_bool(r["success"])),
                    "Final_Success_Rate_pct": round(100.0 * sum(1 for r in exec_rows if _to_bool(r["success"])) / n_tot, 2),
                    "Avg_Budget_Extra_Steps": round(float(np.mean(budget_extra_list)), 3),
                    "Avg_Delta_Steps_vs_A": round(dl_steps_sum / n_tot, 3),
                    "Avg_Delta_Host_Dist_vs_A": round(dl_hdist_sum / n_tot, 2),
                    "Avg_Delta_Team_Dist_vs_A": round(dl_tdist_sum / n_tot, 2),
                    "Avg_Delta_Comm_KB_vs_A": round(dl_comm_kb_sum / n_tot, 3),
                }
            )

            cost_rows.append(
                {
                    "group": grp_name,
                    "policy": pol_name,
                    "N": n_tot,
                    "NetSuccess": net_succ,
                    "NetSuccess_PrematureOnly": net_succ_prem,
                    "Total_Delta_Steps_vs_A": round(dl_steps_sum, 2),
                    "Total_Delta_Host_Dist_vs_A": round(dl_hdist_sum, 1),
                    "Total_Delta_Comm_KB_vs_A": round(dl_comm_kb_sum, 2),
                    "CostStepsPerNetSuccess": round(dl_steps_sum / net_succ, 2) if net_succ > 0 else "NO_POSITIVE_NET_GAIN",
                    "CostHostDistPerNetSuccess": round(dl_hdist_sum / net_succ, 1) if net_succ > 0 else "NO_POSITIVE_NET_GAIN",
                    "CostCommKBPerNetSuccess": round(dl_comm_kb_sum / net_succ, 2) if net_succ > 0 else "NO_POSITIVE_NET_GAIN",
                }
            )

    return gating_rows, cost_rows


# ---------------------------------------------------------------------------
# Section VIII: Physical Scale & Rejected-Cluster GT Correspondence Table
# ---------------------------------------------------------------------------


def build_physical_scale_and_cluster_tables(
    root_dir: str,
    ep_rows: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ep_summary_audit: List[Dict[str, Any]] = []
    cluster_rows: List[Dict[str, Any]] = []

    for sub in COHORT_SUBDIRS:
        cjson_dir = os.path.join(root_dir, sub, "cases_json")
        if not os.path.isdir(cjson_dir):
            continue
        for fn in sorted(os.listdir(cjson_dir)):
            if not fn.endswith(".json"):
                continue
            with open(os.path.join(cjson_dir, fn), "r", encoding="utf-8") as jf:
                data = json.load(jf)
            meta = data.get("case_meta", {})
            ga = data.get("gt_audit_Tc", {})
            bs = data.get("branch_summaries", {})
            ra = bs.get("A_Original", {})
            ep_summary_audit.append(
                {
                    "dataset_group": sub,
                    "snapshot_id": data.get("snapshot_id", fn[:-5]),
                    "case_id": meta.get("case_id", ""),
                    "regime": meta.get("regime", ""),
                    "map_name": meta.get("map_name", ""),
                    "baseline_premature": _to_bool(ra.get("premature_closure", False)),
                    "gap_type_Tc": ra.get("gap_type_Tc", ""),
                    "sim_px_per_m": ga.get("sim_px_per_m", 4.0),
                    "procthor_px_per_m": round(float(ga.get("procthor_px_per_m", 4.0)), 3),
                    "linear_scale_ratio": round(float(ga.get("linear_scale_ratio", 1.0)), 2),
                    "total_rem_host_px": ga.get("total_rem_host_px", 0),
                    "total_rem_host_sim_m2": round(float(ga.get("total_rem_host_sim_m2", 0.0)), 2),
                    "total_rem_host_procthor_m2": round(float(ga.get("total_rem_host_procthor_m2", 0.0)), 3),
                    "largest_comp_px": ga.get("largest_comp_px", 0),
                    "largest_comp_sim_m2": round(float(ga.get("largest_comp_sim_m2", 0.0)), 2),
                    "largest_comp_procthor_m2": round(float(ga.get("largest_comp_procthor_m2", 0.0)), 3),
                    "largest_comp_geom_cat": ga.get("largest_comp_geom_cat", ""),
                    "largest_comp_truth_cat": ga.get("largest_comp_truth_cat", ""),
                    "area_whole_unentered_room_px": ga.get("area_by_room_truth", {}).get("whole_unentered_procthor_room", 0),
                    "area_partial_room_corner_px": ga.get("area_by_room_truth", {}).get("partial_room_corner_or_furniture_gap", 0),
                    "area_wall_edge_sliver_px": ga.get("area_by_room_truth", {}).get("wall_edge_or_sliver", 0),
                }
            )
            for cl in ga.get("rejected_cluster_links", []):
                cluster_rows.append(
                    {
                        "dataset_group": sub,
                        "snapshot_id": data.get("snapshot_id", fn[:-5]),
                        "map_name": meta.get("map_name", ""),
                        "regime": meta.get("regime", ""),
                        "baseline_premature": _to_bool(ra.get("premature_closure", False)),
                        "reason": cl.get("reason", ""),
                        "cluster_blocks": cl.get("cluster_blocks", 0),
                        "nearest_reach_node_dist": round(float(cl.get("nearest_reach_node_dist", -1.0)), 1),
                        "reachable_near_90px": bool(cl.get("reachable_near_90px", False)),
                        "adj_total_rem_px": cl.get("adj_total_rem_px", 0),
                        "adj_team_unexp_px": cl.get("adj_team_unexp_px", 0),
                        "adj_host_unsynced_px": cl.get("adj_host_unsynced_px", 0),
                        "adj_sim_m2": round(float(cl.get("adj_sim_m2", 0.0)), 2),
                        "adj_procthor_m2": round(float(cl.get("adj_procthor_m2", 0.0)), 3),
                        "overlaps_whole_procthor_room": bool(cl.get("overlaps_whole_procthor_room", False)),
                        "overlaps_partial_room": bool(cl.get("overlaps_partial_room", False)),
                    }
                )

    return ep_summary_audit, cluster_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Round-2 Closure Validation Results")
    parser.add_argument("--root-dir", type=str, default=os.path.join(_PROJECT_ROOT, "results_closure_validation"))
    args = parser.parse_args()

    loaded = _load_all_cohorts(args.root_dir)
    _write_csv(os.path.join(args.root_dir, "episode_summary.csv"), loaded["episode_summary"])
    _write_csv(os.path.join(args.root_dir, "branch_results.csv"), loaded["branch_results"])
    _write_csv(os.path.join(args.root_dir, "step_measurements.csv"), loaded["step_measurements"])
    _write_csv(os.path.join(args.root_dir, "replay_consistency.csv"), loaded["replay_consistency"])

    t1, t2, t3, t5 = build_strategy_and_recovery_tables(loaded["branch_results"])
    t4 = build_paired_comparisons_table(loaded["branch_results"])
    t6, cost_rows = build_gating_and_cost_tables(loaded["branch_results"])
    scale_rows, cluster_rows = build_physical_scale_and_cluster_tables(args.root_dir, loaded["episode_summary"])

    _write_csv(os.path.join(args.root_dir, "strategy_summary.csv"), t1)
    _write_csv(os.path.join(args.root_dir, "recovery_summary.csv"), t2)
    _write_csv(os.path.join(args.root_dir, "coverage_decomposition.csv"), t3)
    _write_csv(os.path.join(args.root_dir, "paired_comparisons.csv"), t4)
    _write_csv(os.path.join(args.root_dir, "communication_regime_summary.csv"), t5)
    _write_csv(os.path.join(args.root_dir, "gating_evaluation.csv"), t6)
    _write_csv(os.path.join(args.root_dir, "cost_benefit_summary.csv"), cost_rows)
    _write_csv(os.path.join(args.root_dir, "physical_scale_audit.csv"), scale_rows)
    _write_csv(os.path.join(args.root_dir, "rejected_cluster_audit.csv"), cluster_rows)

    exp_cfg = {
        "extra_budget_K": 20,
        "strategies": list(STRATEGIES),
        "regimes": list(REGIMES),
        "r4d_rule": "rej_exterior_hull_clusters >= 3 and all_cached_u_gt0 >= 12",
        "d_sync20_formula": "Score_sync(k) = normalized_staleness(k) / (1.0 + normalized_graph_distance(k)), max_dist = max(80.0, max(d_geo))",
        "cohorts_present": sorted({r["dataset_group"] for r in loaded["branch_results"]}),
        "total_snapshots": len({r["snapshot_id"] for r in loaded["episode_summary"]}),
    }
    with open(os.path.join(args.root_dir, "experiment_config.json"), "w", encoding="utf-8") as jf:
        json.dump(exp_cfg, jf, indent=2)

    print(
        f"[analyze] Consolidated {len(loaded['episode_summary'])} snapshots, "
        f"{len(loaded['branch_results'])} branches -> {args.root_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
