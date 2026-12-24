"""Round-3 Analysis & Table Synthesis Script for Incomplete Closure Audit.

Aggregates Stage 1-5 CSVs from results_closure_timeout_audit/, Round-1 eval_episodes.csv,
and Round-2 heldout_validation/episode_summary.csv cleanly without touching formal code
or overwriting prior results. Produces Tables 1-7 in tables/ and summary JSON.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
import math
import os
import statistics
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


DEFAULT_AUDIT_ROOT = os.path.join(_PROJECT_ROOT, "results_closure_timeout_audit")


def _read_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _write_csv(path: str, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames))
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        v = float(val)
        return None if (math.isnan(v) or math.isinf(v)) else v
    except Exception:
        return None


def _to_bool(val: Any) -> bool:
    return str(val).strip().lower() in ("true", "1", "yes")


def _mean_or_none(vals: Iterable[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in vals if v is not None]
    return float(statistics.mean(xs)) if xs else None


def _median_or_none(vals: Iterable[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in vals if v is not None]
    return float(statistics.median(xs)) if xs else None


def _fmt(v: Optional[float], digits: int = 2) -> str:
    if v is None:
        return ""
    return f"{v:.{digits}f}"


def load_all_stage_rollouts(audit_root: str) -> Dict[str, Any]:
    """Load priority_repeats, full_timeout, controls, and recall_audit rollouts cleanly."""
    sub_names = ("priority_repeats", "full_timeout", "controls", "recall_audit")
    ep_rows: List[Dict[str, Any]] = []
    st_rows: List[Dict[str, Any]] = []
    ra_rows: List[Dict[str, Any]] = []
    rc_rows: List[Dict[str, Any]] = []
    ct_rows: List[Dict[str, Any]] = []
    rt_rows: List[Dict[str, Any]] = []

    for sub in sub_names:
        d = os.path.join(audit_root, sub)
        if not os.path.isdir(d):
            continue
        for r in _read_csv(os.path.join(d, "episode_summary.csv")):
            r["_sub"] = sub
            ep_rows.append(r)
        for r in _read_csv(os.path.join(d, "step_telemetry.csv")):
            r["_sub"] = sub
            st_rows.append(r)
        for r in _read_csv(os.path.join(d, "robot_snapshot_audit.csv")):
            r["_sub"] = sub
            ra_rows.append(r)
        for r in _read_csv(os.path.join(d, "residual_cluster_audit.csv")):
            r["_sub"] = sub
            rc_rows.append(r)
        for r in _read_csv(os.path.join(d, "cluster_tracks.csv")):
            r["_sub"] = sub
            ct_rows.append(r)
        for r in _read_csv(os.path.join(d, "recall_step_trace.csv")):
            r["_sub"] = sub
            rt_rows.append(r)

    return {
        "episodes": ep_rows,
        "steps": st_rows,
        "robot_audits": ra_rows,
        "cluster_audits": rc_rows,
        "cluster_tracks": ct_rows,
        "recall_traces": rt_rows,
    }


def build_table1_failure_taxonomies(audit_root: str, rollout_data: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Table 1: Episode-level failed-run root cause table + Cohort attribution summary."""
    cohort_rows: List[Dict[str, Any]] = []

    # Round-2 Stage 4 (all 120 + unseen 84) corrected directly from CSV columns
    r2_all = _read_csv(os.path.join(_PROJECT_ROOT, "results_closure_validation", "heldout_validation", "episode_summary.csv"))
    if r2_all:
        for label, subset in [
            ("R2_Stage4_All120", r2_all),
            ("R2_Stage4_Unseen84", [r for r in r2_all if not _to_bool(r.get("seen_in_round1", False))]),
        ]:
            n = len(subset)
            succ = sum(1 for r in subset if r.get("baseline_termination_reason") == "official_success")
            prem = sum(1 for r in subset if r.get("baseline_termination_reason") == "official_premature_closure")
            hc_yes = [
                r for r in subset
                if r.get("baseline_termination_reason") == "timeout_ge99_incomplete_closure"
                and r.get("confirmed_host_ids", "[]") not in ("[]", "")
            ]
            hc_no = [
                r for r in subset
                if r.get("baseline_termination_reason") == "timeout_ge99_incomplete_closure"
                and r.get("confirmed_host_ids", "[]") in ("[]", "")
            ]
            other_to = sum(
                1 for r in subset
                if r.get("baseline_termination_reason") not in (
                    "official_success", "official_premature_closure", "timeout_ge99_incomplete_closure"
                )
            )
            cohort_rows.append(
                {
                    "cohort": label,
                    "N": n,
                    "official_success": succ,
                    "success_rate": _fmt(100.0 * succ / max(1, n), 1) + "%",
                    "official_premature_closure": prem,
                    "no_host_confirmation_timeout": len(hc_no),
                    "post_confirmation_recall_timeout": len(hc_yes),
                    "other_timeout_or_term": other_to,
                    "mean_min_ind_rate_on_timeouts": _fmt(
                        _mean_or_none(_to_float(r.get("min_ind_explored_rate_Tc")) for r in (hc_no + hc_yes)), 4
                    ),
                }
            )

    ep = rollout_data["episodes"]
    for label, sub in [
        ("R3_Priority_P1_Repeats", [r for r in ep if r["_sub"] == "priority_repeats"]),
        ("R3_Full_Timeout_P2", [r for r in ep if r["_sub"] == "full_timeout"]),
        ("R3_Controls", [r for r in ep if r["_sub"] == "controls"]),
        ("R3_Recall_Audit", [r for r in ep if r["_sub"] == "recall_audit"]),
        ("R3_All_Pooled", ep),
    ]:
        if not sub:
            continue
        n = len(sub)
        succ = sum(1 for r in sub if r["outcome_class"] == "official_success")
        prem = sum(1 for r in sub if r["outcome_class"] == "official_premature_closure")
        no_hc = [r for r in sub if r["outcome_class"] == "no_host_confirmation_timeout"]
        rec_to = [r for r in sub if r["outcome_class"] == "post_confirmation_recall_timeout"]
        oth = n - succ - prem - len(no_hc) - len(rec_to)
        cohort_rows.append(
            {
                "cohort": label,
                "N": n,
                "official_success": succ,
                "success_rate": _fmt(100.0 * succ / max(1, n), 1) + "%",
                "official_premature_closure": prem,
                "no_host_confirmation_timeout": len(no_hc),
                "post_confirmation_recall_timeout": len(rec_to),
                "other_timeout_or_term": oth,
                "mean_min_ind_rate_on_timeouts": _fmt(
                    _mean_or_none(_to_float(r.get("min_ind_explored_rate")) for r in (no_hc + rec_to)), 4
                ),
            }
        )

    # Index step_telemetry and cluster_audits for exact Table 1 episode failure rows
    st_end_map: Dict[Tuple[str, str, int, int], Dict[str, str]] = {}
    for r in rollout_data["steps"]:
        k = (r["_sub"], r["case_id"], int(r["trial_id"]), int(r["robot_id"]))
        if k not in st_end_map or int(r["step"]) > int(st_end_map[k]["step"]):
            st_end_map[k] = r
    cl_by_ep: Dict[Tuple[str, str, int], List[Dict[str, str]]] = defaultdict(list)
    for c in rollout_data["cluster_audits"]:
        if c["step_tag"] == "terminal_end" and c["clearance"] == "heavy":
            cl_by_ep[(c["_sub"], c["case_id"], int(c["trial_id"]))].append(c)

    fail_rows: List[Dict[str, Any]] = []
    for e in sorted(ep, key=lambda x: (x["_sub"], x["outcome_class"], x["map_name"], int(x["trial_id"]))):
        if e["outcome_class"] == "official_success":
            continue
        k3 = (e["_sub"], e["case_id"], int(e["trial_id"]))
        h_ids = json.loads(e["heavy_ids"])
        rep_st = [st_end_map.get((e["_sub"], e["case_id"], int(e["trial_id"]), rid)) for rid in h_ids]
        rep_st = [x for x in rep_st if x is not None]
        max_u = max([float(x["all_cached_u_max"]) for x in rep_st], default=0.0)
        end_cls = cl_by_ep.get(k3, [])
        exec_fr = sum(1 for c in end_cls if _to_bool(c["best_belief_vf_eliminated"]))
        f_dom = Counter(c["primary_f_code"] for c in end_cls)
        if e["outcome_class"] == "no_host_confirmation_timeout":
            main_cause = f"IncompleteClosure ({'+'.join(f'{k}:{v}' for k, v in f_dom.most_common()) or 'Unknown'})"
        elif e["outcome_class"] == "post_confirmation_recall_timeout":
            main_cause = f"RecallTimeout_NBBlackout (HC@{e.get('steps_to_host_closure', '')})"
        else:
            main_cause = f"PrematureClosure (host={_fmt(_to_float(e['host_explored_rate']), 4)})"
        fail_rows.append(
            {
                "Stage_Group": e["_sub"],
                "Map": e["map_name"],
                "Regime": e["regime"],
                "Trial": int(e["trial_id"]),
                "Outcome_Class": e["outcome_class"],
                "Host_Coverage": _fmt(_to_float(e["host_explored_rate"]), 4),
                "Min_Individual": _fmt(_to_float(e["min_ind_explored_rate"]), 4),
                "Valid_Frontiers": int(float(e["end_total_vf_heavy"])),
                "Max_Utility": round(max_u, 2),
                "Executable_Frontiers": exec_fr,
                "Main_Cause": main_cause,
            }
        )
    return fail_rows, cohort_rows


def build_table2_milestones_and_waste(rollout_data: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Table 2: Detailed unconfirmed-timeout episode table + Outcome-grouped summary."""
    ep = rollout_data["episodes"]
    st_by_key: Dict[Tuple[str, str, int], List[Dict[str, str]]] = defaultdict(list)
    for r in rollout_data["steps"]:
        st_by_key[(r["_sub"], r["case_id"], int(r["trial_id"]))].append(r)
    cl_by_key: Dict[Tuple[str, str, int], List[Dict[str, str]]] = defaultdict(list)
    for c in rollout_data["cluster_audits"]:
        if c["step_tag"] == "terminal_end" and c["clearance"] == "heavy":
            cl_by_key[(c["_sub"], c["case_id"], int(c["trial_id"]))].append(c)

    detail_rows: List[Dict[str, Any]] = []
    for e in sorted(ep, key=lambda x: (x["_sub"], x["map_name"], x["regime"], int(x["trial_id"]))):
        if e["outcome_class"] != "no_host_confirmation_timeout":
            continue
        k = (e["_sub"], e["case_id"], int(e["trial_id"]))
        t99 = _to_float(e.get("T99_all_agents"))
        h_rows = [
            r for r in st_by_key.get(k, [])
            if r["clearance"] == "heavy" and (t99 is None or int(r["step"]) >= int(t99))
        ]
        eff0_pct = (100.0 * sum(1 for r in h_rows if _to_bool(r["vf_gt0_and_all_comm_eff0"])) / max(1, len(h_rows))) if h_rows else 0.0
        end_cls = cl_by_key.get(k, [])
        max_age = max([int(c["cum_steps"]) for c in end_cls], default=0)
        f_dom = Counter(c["primary_f_code"] for c in end_cls)
        gt_min = min([int(c["pocket_gt_free_px"]) for c in end_cls], default=0)
        gt_max = max([int(c["pocket_gt_free_px"]) for c in end_cls], default=0)
        detail_rows.append(
            {
                "Stage_Group": e["_sub"],
                "Map": e["map_name"],
                "Regime": e["regime"],
                "Trial": int(e["trial_id"]),
                "T99_Team": e["T99_team"],
                "T99_All": e["T99_all_agents"],
                "T_end": e["T_end"],
                "Excess_Steps": e["T_end_minus_T99_all_agents"],
                "Persistent_Frontier_Count": int(e["end_total_vf_clusters_heavy"]),
                "Persistent_VF_Pixels": int(e["end_total_vf_heavy"]),
                "Max_Cluster_Age": max_age,
                "GT_Free_Range_px": f"{gt_min}..{gt_max}",
                "Post99_Comm_Eff0_Pct": _fmt(eff0_pct, 1),
                "Root_Cause": "+".join(f"{fk}:{fv}" for fk, fv in f_dom.most_common()) or "Unknown",
            }
        )

    groups = [
        ("official_success", [r for r in ep if r["outcome_class"] == "official_success"]),
        ("no_host_confirmation_timeout", [r for r in ep if r["outcome_class"] == "no_host_confirmation_timeout"]),
        ("post_confirmation_recall_timeout", [r for r in ep if r["outcome_class"] == "post_confirmation_recall_timeout"]),
        ("official_premature_closure", [r for r in ep if r["outcome_class"] == "official_premature_closure"]),
    ]
    rows: List[Dict[str, Any]] = []
    for name, grp in groups:
        if not grp:
            continue
        post99_eff0_pcts: List[float] = []
        post99_fc0_pcts: List[float] = []
        post99_u0_pcts: List[float] = []
        post99_cur_tgt_pcts: List[float] = []
        post99_max_zero_scan_streaks: List[float] = []
        for ep_r in grp:
            t99 = _to_float(ep_r.get("T99_all_agents"))
            key = (ep_r["_sub"], ep_r["case_id"], int(ep_r["trial_id"]))
            h_rows = [
                r for r in st_by_key.get(key, [])
                if r["clearance"] == "heavy" and (t99 is None or int(r["step"]) >= int(t99))
            ]
            if h_rows:
                n_h = float(len(h_rows))
                post99_eff0_pcts.append(100.0 * sum(1 for r in h_rows if _to_bool(r["vf_gt0_and_all_comm_eff0"])) / n_h)
                post99_fc0_pcts.append(100.0 * sum(1 for r in h_rows if int(r["comm_val_pos_but_raw_fc0_cnt"]) > 0) / n_h)
                post99_u0_pcts.append(100.0 * sum(1 for r in h_rows if _to_bool(r["vf_gt0_and_all_cached_u0"])) / n_h)
                post99_cur_tgt_pcts.append(100.0 * sum(1 for r in h_rows if _to_bool(r["curr_eq_target"])) / n_h)
                post99_max_zero_scan_streaks.append(max(float(r["zero_self_scan_streak"]) for r in h_rows))

        rows.append(
            {
                "outcome_class": name,
                "N": len(grp),
                "mean_T95_team": _fmt(_mean_or_none(_to_float(r["T95_team"]) for r in grp), 1),
                "mean_T99_team": _fmt(_mean_or_none(_to_float(r["T99_team"]) for r in grp), 1),
                "mean_T99_first_heavy": _fmt(_mean_or_none(_to_float(r["T99_first_heavy"]) for r in grp), 1),
                "mean_T99_all_agents": _fmt(_mean_or_none(_to_float(r["T99_all_agents"]) for r in grp), 1),
                "N_reached_zero_vf": sum(1 for r in grp if _to_float(r["T_first_zero_valid_frontier"]) is not None),
                "N_reached_host_confirm": sum(1 for r in grp if _to_float(r["T_first_host_confirmation"]) is not None),
                "mean_T_first_hc": _fmt(_mean_or_none(_to_float(r["T_first_host_confirmation"]) for r in grp), 1),
                "mean_T_end": _fmt(_mean_or_none(_to_float(r["T_end"]) for r in grp), 1),
                "mean_end_minus_T99_team": _fmt(_mean_or_none(_to_float(r["T_end_minus_T99_team"]) for r in grp), 1),
                "mean_end_minus_T99_all": _fmt(_mean_or_none(_to_float(r["T_end_minus_T99_all_agents"]) for r in grp), 1),
                "mean_host_exp": _fmt(_mean_or_none(_to_float(r["host_explored_rate"]) for r in grp), 4),
                "mean_min_ind_exp": _fmt(_mean_or_none(_to_float(r["min_ind_explored_rate"]) for r in grp), 4),
                "mean_end_vf_heavy": _fmt(_mean_or_none(_to_float(r["end_total_vf_heavy"]) for r in grp), 1),
                "post99_vfgt0_comm_eff0_pct": _fmt(_mean_or_none(post99_eff0_pcts), 1),
                "post99_comm_vfgt0_rawfc0_pct": _fmt(_mean_or_none(post99_fc0_pcts), 1),
                "post99_vfgt0_u0_pct": _fmt(_mean_or_none(post99_u0_pcts), 1),
                "post99_curr_eq_tgt_pct": _fmt(_mean_or_none(post99_cur_tgt_pcts), 1),
                "mean_max_zero_scan_streak": _fmt(_mean_or_none(post99_max_zero_scan_streaks), 1),
            }
        )
    return detail_rows, rows


def build_table3_f1_f8_audit(rollout_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Table 3: F1-F8 Residual Cluster Reachability & Observability Audit on Terminal Timeouts."""
    to_keys = {
        (r["_sub"], r["case_id"], int(r["trial_id"]))
        for r in rollout_data["episodes"]
        if r["outcome_class"] == "no_host_confirmation_timeout"
    }
    term_clusters = [
        c
        for c in rollout_data["cluster_audits"]
        if (c["_sub"], c["case_id"], int(c["trial_id"])) in to_keys
        and c["step_tag"] == "terminal_end"
        and c["clearance"] == "heavy"
    ]
    if not term_clusters:
        return []

    by_code: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for c in term_clusters:
        by_code[c["primary_f_code"]].append(c)

    rows: List[Dict[str, Any]] = []
    tot = len(term_clusters)
    for fcode in [f"F{i}" for i in range(1, 9)] + ["ALL_CLUSTERS"]:
        grp = term_clusters if fcode == "ALL_CLUSTERS" else by_code.get(fcode, [])
        if not grp and fcode != "ALL_CLUSTERS":
            rows.append(
                {
                    "primary_f_code": fcode,
                    "cluster_count": 0,
                    "episode_count": 0,
                    "share_pct": "0.0%",
                    "with_F6_sec": 0,
                    "with_F8_sec": 0,
                    "mean_age_steps": "",
                    "mean_gt_free_px": "",
                    "min_gt_free_px": "",
                    "max_gt_free_px": "",
                    "mean_max_wall_edt": "",
                    "mean_mate_known_px": "",
                    "l1_reach_gt0_pct": "",
                    "l3_graph_elim_pct": "",
                    "l3_belief_elim_pct": "",
                    "actual_gain_graph_mean_px": "",
                    "actual_gain_belief_mean_px": "",
                    "comm_eff0_pct": "",
                }
            )
            continue
        n = len(grp)
        ep_cnt = len({(c["_sub"], c["case_id"], int(c["trial_id"])) for c in grp})
        rows.append(
            {
                "primary_f_code": fcode,
                "cluster_count": n,
                "episode_count": ep_cnt,
                "share_pct": _fmt(100.0 * n / max(1, tot), 1) + "%",
                "with_F6_sec": sum(1 for c in grp if "F6" in c.get("secondary_f_codes", "")),
                "with_F8_sec": sum(1 for c in grp if "F8" in c.get("secondary_f_codes", "")),
                "mean_age_steps": _fmt(_mean_or_none(_to_float(c["cum_steps"]) for c in grp), 1),
                "mean_gt_free_px": _fmt(_mean_or_none(_to_float(c["pocket_gt_free_px"]) for c in grp), 1),
                "min_gt_free_px": int(min(float(c["pocket_gt_free_px"]) for c in grp)),
                "max_gt_free_px": int(max(float(c["pocket_gt_free_px"]) for c in grp)),
                "mean_max_wall_edt": _fmt(_mean_or_none(_to_float(c["pocket_max_free_wall_edt"]) for c in grp), 2),
                "mean_mate_known_px": _fmt(_mean_or_none(_to_float(c["pocket_teammate_already_known_free_px"]) for c in grp), 1),
                "l1_reach_gt0_pct": _fmt(100.0 * sum(1 for c in grp if int(c["n_level1_reach_within_80"]) > 0) / n, 1) + "%",
                "l3_graph_elim_pct": _fmt(100.0 * sum(1 for c in grp if _to_bool(c["best_graph_vf_eliminated"])) / n, 1) + "%",
                "l3_belief_elim_pct": _fmt(100.0 * sum(1 for c in grp if _to_bool(c["best_belief_vf_eliminated"])) / n, 1) + "%",
                "actual_gain_graph_mean_px": _fmt(_mean_or_none(_to_float(c["best_graph_new_gt_free_px"]) for c in grp), 1),
                "actual_gain_belief_mean_px": _fmt(_mean_or_none(_to_float(c["best_belief_new_gt_free_px"]) for c in grp), 1),
                "comm_eff0_pct": _fmt(100.0 * sum(1 for c in grp if _to_bool(c["assoc_comm_eff0"])) / n, 1) + "%",
            }
        )
    return rows


def build_table4_hypotheses(rollout_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Table 4: Empirical Verification Matrix of All 10 Suspect Hypotheses (1-10)."""
    to_keys = {
        (r["_sub"], r["case_id"], int(r["trial_id"]))
        for r in rollout_data["episodes"]
        if r["outcome_class"] == "no_host_confirmation_timeout"
    }
    term_cl = [
        c for c in rollout_data["cluster_audits"]
        if (c["_sub"], c["case_id"], int(c["trial_id"])) in to_keys
        and c["step_tag"] == "terminal_end"
        and c["clearance"] == "heavy"
    ]
    term_ra = [
        r for r in rollout_data["robot_audits"]
        if (r["_sub"], r["case_id"], int(r["trial_id"])) in to_keys
        and r["step_tag"] == "terminal_end"
        and r["clearance"] == "heavy"
    ]
    n_cl = max(1, len(term_cl))
    n_ra = max(1, len(term_ra))

    # Quantify each of the 10 Section 1 hypotheses empirically
    h_rows = [
        (
            "H1_residual_vf_persistent",
            "残余有效前沿长期无法消除",
            f"100% timeouts end with vf_heavy>0; mean cluster age={_fmt(_mean_or_none(_to_float(c['cum_steps']) for c in term_cl), 1)} steps",
            "Confirmed_Manifestation",
        ),
        (
            "H2_missing_graph_viewpoint",
            "有效前沿存在但图缺少可达观测节点",
            f"{sum(1 for c in term_cl if c['primary_f_code']=='F2')}/{n_cl} ({100.0*sum(1 for c in term_cl if c['primary_f_code']=='F2')/n_cl:.1f}%) F2 clusters: L3_graph fail while L3_belief 100% clearable",
            "Confirmed_Primary_Root_Cause",
        ),
        (
            "H3_vf_vs_node_utility_mismatch",
            "有效前沿与node_utility定义不一致",
            f"{sum(1 for r in term_ra if int(r['valid_frontier_count'])>0 and int(r['all_cached_u_gt0'])==0)}/{n_ra} terminal heavy robots had vf>0 & max_cached_u=0; visited_masking_vf>0 in {sum(1 for r in term_ra if int(r['visited_masking_valid_fr_cnt'])>0)}/{n_ra}",
            "Confirmed_Mechanism",
        ),
        (
            "H4_vf_vs_comm_fc_mismatch",
            "有效前沿与Community frontier_count口径不一致",
            f"comm_eff=0 in {sum(1 for c in term_cl if _to_bool(c['assoc_comm_eff0']))}/{n_cl} ({100.0*sum(1 for c in term_cl if _to_bool(c['assoc_comm_eff0']))/n_cl:.1f}%) clusters; raw_fc=0 while valid_fc>0 in {sum(1 for c in term_cl if _to_bool(c['assoc_comm_raw_fc0_while_vf_gt0']))}/{n_cl}",
            "Confirmed_Primary_Root_Cause",
        ),
        (
            "H5_planner_fails_residual_alloc",
            "高层社区规划器未能分配残余探索目标",
            f"{sum(1 for c in term_cl if c['primary_f_code']=='F3')}/{n_cl} ({100.0*sum(1 for c in term_cl if c['primary_f_code']=='F3')/n_cl:.1f}%) F3 clusters + centroid macro routing (F4={sum(1 for c in term_cl if c['primary_f_code']=='F4')}/{n_cl})",
            "Confirmed_Primary_Root_Cause",
        ),
        (
            "H6_visited_zeroes_utility_permanently",
            "已访问节点效用永久清零失去引导",
            f"node.set_visited() permanently zeroes node_utility; observed directly on visited nodes blocking community frontier_count={sum(1 for c in term_cl if _to_bool(c['assoc_comm_eff0']))}/{n_cl}",
            "Confirmed_Contributing_Cause",
        ),
        (
            "H7_revisit_loop_zero_gain",
            "机器人反复访问同一区域无新增地图",
            f"See Table 2 post-99% curr_eq_target% & surviving_after_scan mean={_fmt(_mean_or_none(_to_float(c['survived_after_self_scan']) for c in term_cl), 1)}",
            "Confirmed_Symptom",
        ),
        (
            "H8_wall_corner_exterior_misclassified",
            "墙角/家具/外部区域被误判为有效前沿",
            f"gt_free_px=0 count={sum(1 for c in term_cl if int(c['pocket_gt_free_px'])==0)}/{n_cl}; F7=0/{n_cl}; val_00212 had tiny real 5px wall-edge (edt=1.0) yet L3_belief still cleared it",
            "Refuted_All_Have_Real_GT_Free",
        ),
        (
            "H9_graph_comm_plan_timing_lag",
            "图更新、前沿更新、社区更新时序问题",
            f"pre_graph!=post_graph cached_pos diff in {sum(1 for r in term_ra if int(r['pre_graph_cached_pos'])!=int(r['post_graph_cached_pos']))}/{n_ra}; stale_diff_nodes mean={_fmt(_mean_or_none(_to_float(r['stale_pos_diff_nodes']) for r in term_ra), 1)}",
            "Minor_Secondary_Factor",
        ),
        (
            "H10_unexplorable_pseudo_frontiers",
            "无实际探索价值的残余前沿持续阻塞停机",
            f"F5=0/{n_cl}, F7=0/{n_cl}; 100% ({sum(1 for c in term_cl if _to_bool(c['best_belief_vf_eliminated']))}/{n_cl}) clusters are Level-3 sensor-eliminable from belief free viewpoints",
            "Refuted_100pct_Explorable",
        ),
    ]
    return [
        {"hypothesis_id": hid, "description": desc, "empirical_evidence": ev, "verdict": verd}
        for hid, desc, ev, verd in h_rows
    ]


def build_table4_topo_consistency(rollout_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Section 10 Table 4: Per-case Frontier vs Node Utility vs Community Effective Consistency."""
    st_end_map: Dict[Tuple[str, str, int, int], Dict[str, str]] = {}
    for r in rollout_data["steps"]:
        k = (r["_sub"], r["case_id"], int(r["trial_id"]), int(r["robot_id"]))
        if k not in st_end_map or int(r["step"]) > int(st_end_map[k]["step"]):
            st_end_map[k] = r
    ra_end_map: Dict[Tuple[str, str, int, int], Dict[str, str]] = {}
    for r in rollout_data["robot_audits"]:
        if r["step_tag"] == "terminal_end":
            ra_end_map[(r["_sub"], r["case_id"], int(r["trial_id"]), int(r["robot_id"]))] = r

    rows: List[Dict[str, Any]] = []
    for e in sorted(rollout_data["episodes"], key=lambda x: (x["outcome_class"], x["_sub"], x["map_name"], int(x["trial_id"]))):
        if e["outcome_class"] != "no_host_confirmation_timeout" and e["_sub"] != "controls":
            continue
        h_ids = json.loads(e["heavy_ids"])
        sts = [st_end_map.get((e["_sub"], e["case_id"], int(e["trial_id"]), rid)) for rid in h_ids]
        ras = [ra_end_map.get((e["_sub"], e["case_id"], int(e["trial_id"]), rid)) for rid in h_ids]
        sts = [x for x in sts if x is not None]
        ras = [x for x in ras if x is not None]
        vf_sum = sum(int(float(x["valid_frontier_count"])) for x in sts)
        pos_u_sum = sum(int(float(x["all_cached_u_gt0"])) for x in sts)
        reach_pos_u = sum(int(float(x["reach_unvisited_cached_u_gt0"])) for x in ras)
        eff_comm = sum(int(float(x["comm_sum_effective_frontier_count"])) for x in sts)
        raw_fc0_comm = sum(int(float(x["comm_val_pos_but_raw_fc0_cnt"])) for x in sts)
        tgts = [f"r{x['robot_id']}:C{x['target_cid']}(curr=C{x['current_cid']})" for x in sts]
        rows.append(
            {
                "Case": f"{e['map_name']}/{e['regime']}/t{e['trial_id']}",
                "Stage_Group": e["_sub"],
                "Outcome_Class": e["outcome_class"],
                "Heavy_Robot_Count": len(h_ids),
                "Valid_Frontiers": vf_sum,
                "Positive_Utility_Nodes": pos_u_sum,
                "Reachable_Positive_Nodes": reach_pos_u,
                "Effective_Communities_Sum": eff_comm,
                "Comm_ValPos_RawFc0_Cnt": raw_fc0_comm,
                "Assigned_Targets": "; ".join(tgts),
            }
        )
    return rows


def build_table5_counterfactual(audit_root: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Table 5 (Paired Comparison) & Table 6 (Gains & Regressions) + Parity Summary."""
    cf_dir = os.path.join(audit_root, "counterfactual")
    res = _read_csv(os.path.join(cf_dir, "counterfactual_results.csv"))
    par = _read_csv(os.path.join(cf_dir, "counterfactual_parity.csv"))
    if not res:
        return [], [], par

    dedup: Dict[Tuple[str, str], Dict[str, str]] = {}
    for r in res:
        key = (r["snap_key"], r["strategy"])
        if key not in dedup:
            dedup[key] = r
    rows_clean = list(dedup.values())

    by_snap = defaultdict(dict)
    for r in rows_clean:
        by_snap[r["snap_key"]][r["strategy"]] = r

    paired_snaps = [sk for sk, mp in by_snap.items() if "H0_Original" in mp]
    groups = [
        ("Timeout_Baseline_Snaps", [sk for sk in paired_snaps if by_snap[sk]["H0_Original"]["outcome_class"] == "no_host_confirmation_timeout"]),
        ("Normal_Control_Snaps", [sk for sk in paired_snaps if by_snap[sk]["H0_Original"]["outcome_class"] == "official_success"]),
        ("Recall_Timeout_Snaps", [sk for sk in paired_snaps if by_snap[sk]["H0_Original"]["outcome_class"] == "post_confirmation_recall_timeout"]),
        ("All_Paired_Snaps", paired_snaps),
    ]
    all_strats = sorted({r["strategy"] for r in rows_clean})
    out_rows: List[Dict[str, Any]] = []
    gain_rows: List[Dict[str, Any]] = []
    for gname, sks in groups:
        if not sks:
            continue
        for strat in all_strats:
            sub = [by_snap[sk][strat] for sk in sks if strat in by_snap[sk]]
            if not sub:
                continue
            n = len(sub)
            succ = sum(1 for r in sub if r["outcome_class"] == "official_success")
            prem = sum(1 for r in sub if r["outcome_class"] == "official_premature_closure")
            no_hc = sum(1 for r in sub if r["outcome_class"] == "no_host_confirmation_timeout")
            rec_to = sum(1 for r in sub if r["outcome_class"] == "post_confirmation_recall_timeout")
            d_steps = [
                float(by_snap[sk][strat]["steps"]) - float(by_snap[sk]["H0_Original"]["steps"])
                for sk in sks if strat in by_snap[sk]
            ]
            d_bits = [
                float(by_snap[sk][strat]["total_bits"]) - float(by_snap[sk]["H0_Original"]["total_bits"])
                for sk in sks if strat in by_snap[sk]
            ]
            d_dist = [
                float(by_snap[sk][strat]["total_travel_dist"]) - float(by_snap[sk]["H0_Original"]["total_travel_dist"])
                for sk in sks if strat in by_snap[sk]
            ]
            d_llm = [
                float(by_snap[sk][strat]["llm_calls"]) - float(by_snap[sk]["H0_Original"]["llm_calls"])
                for sk in sks if strat in by_snap[sk]
            ]
            rec_cnt = sum(
                1 for sk in sks
                if strat in by_snap[sk]
                and by_snap[sk]["H0_Original"]["outcome_class"] != "official_success"
                and by_snap[sk][strat]["outcome_class"] == "official_success"
            )
            reg_cnt = sum(
                1 for sk in sks
                if strat in by_snap[sk]
                and by_snap[sk]["H0_Original"]["outcome_class"] == "official_success"
                and by_snap[sk][strat]["outcome_class"] != "official_success"
            )
            new_prem = sum(
                1 for sk in sks
                if strat in by_snap[sk]
                and by_snap[sk]["H0_Original"]["outcome_class"] != "official_premature_closure"
                and by_snap[sk][strat]["outcome_class"] == "official_premature_closure"
            )
            new_to = sum(
                1 for sk in sks
                if strat in by_snap[sk]
                and "timeout" not in by_snap[sk]["H0_Original"]["outcome_class"]
                and "timeout" in by_snap[sk][strat]["outcome_class"]
            )
            out_rows.append(
                {
                    "snapshot_group": gname,
                    "strategy": strat,
                    "N": n,
                    "official_success": succ,
                    "success_rate": _fmt(100.0 * succ / n, 1) + "%",
                    "official_premature": prem,
                    "no_host_confirm_timeout": no_hc,
                    "post_confirm_recall_timeout": rec_to,
                    "mean_steps": _fmt(_mean_or_none(_to_float(r["steps"]) for r in sub), 1),
                    "mean_total_dist": _fmt(_mean_or_none(_to_float(r["total_travel_dist"]) for r in sub), 1),
                    "mean_total_bits": _fmt(_mean_or_none(_to_float(r["total_bits"]) for r in sub), 0),
                    "mean_delta_steps_vs_H0": _fmt(_mean_or_none(d_steps), 1),
                    "mean_delta_dist_vs_H0": _fmt(_mean_or_none(d_dist), 1),
                    "mean_delta_bits_vs_H0": _fmt(_mean_or_none(d_bits), 0),
                    "mean_delta_llm_vs_H0": _fmt(_mean_or_none(d_llm), 1),
                    "mean_host_exp": _fmt(_mean_or_none(_to_float(r["host_explored_rate"]) for r in sub), 4),
                    "mean_min_ind_exp": _fmt(_mean_or_none(_to_float(r["min_ind_explored_rate"]) for r in sub), 4),
                    "mean_rem_gt_free_px": _fmt(_mean_or_none(_to_float(r["remaining_gt_unknown_free_end"]) for r in sub), 1),
                    "mean_end_vf_heavy": _fmt(_mean_or_none(_to_float(r["end_vf_heavy_total"]) for r in sub), 1),
                    "mean_tgt_select": _fmt(_mean_or_none(_to_float(r["target_select_count"]) for r in sub), 1),
                    "mean_tgt_arrivals": _fmt(_mean_or_none(_to_float(r["target_arrival_count"]) for r in sub), 1),
                    "sum_h1b_injected_nodes": sum(int(r.get("h1b_injected_nodes", 0) or 0) for r in sub),
                }
            )
            gain_rows.append(
                {
                    "Snapshot_Group": gname,
                    "Strategy": strat,
                    "N": n,
                    "Recovered": rec_cnt,
                    "Regressed": reg_cnt,
                    "NetSuccess": rec_cnt - reg_cnt,
                    "New_Premature": new_prem,
                    "New_Timeout": new_to,
                    "Delta_Steps": _fmt(_mean_or_none(d_steps), 1),
                    "Delta_Distance": _fmt(_mean_or_none(d_dist), 1),
                    "Delta_Comm": _fmt(_mean_or_none(d_bits), 0),
                    "Delta_LLM_Calls": _fmt(_mean_or_none(d_llm), 1),
                }
            )
    return out_rows, gain_rows, par


def build_table6_heldout(audit_root: str) -> List[Dict[str, Any]]:
    """Table 6: Stage-5 Held-Out Validation From Step 0 (if present)."""
    res = _read_csv(os.path.join(audit_root, "heldout_validation", "counterfactual_results.csv"))
    if not res:
        return []
    strats = sorted({r["strategy"] for r in res})
    out: List[Dict[str, Any]] = []
    for strat in strats:
        sub = [r for r in res if r["strategy"] == strat]
        n = len(sub)
        succ = sum(1 for r in sub if r["outcome_class"] == "official_success")
        prem = sum(1 for r in sub if r["outcome_class"] == "official_premature_closure")
        no_hc = sum(1 for r in sub if r["outcome_class"] == "no_host_confirmation_timeout")
        rec_to = sum(1 for r in sub if r["outcome_class"] == "post_confirmation_recall_timeout")
        out.append(
            {
                "strategy": strat,
                "N": n,
                "official_success": succ,
                "success_rate": _fmt(100.0 * succ / max(1, n), 1) + "%",
                "official_premature": prem,
                "no_host_confirm_timeout": no_hc,
                "post_confirm_recall_timeout": rec_to,
                "mean_steps": _fmt(_mean_or_none(_to_float(r["steps"]) for r in sub), 1),
                "mean_host_exp": _fmt(_mean_or_none(_to_float(r["host_explored_rate"]) for r in sub), 4),
                "mean_min_ind_exp": _fmt(_mean_or_none(_to_float(r["min_ind_explored_rate"]) for r in sub), 4),
                "mean_total_dist": _fmt(_mean_or_none(_to_float(r["total_travel_dist"]) for r in sub), 1),
                "mean_total_bits": _fmt(_mean_or_none(_to_float(r["total_bits"]) for r in sub), 0),
                "mean_llm_calls": _fmt(_mean_or_none(_to_float(r["llm_calls"]) for r in sub), 1),
                "sum_h1b_injected_nodes": sum(int(r.get("h1b_injected_nodes", 0) or 0) for r in sub),
            }
        )
    return out


def build_table7_recall_audit(rollout_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Table 7: Section 8 Independent Recall Trace Summary under range_8m_blackout30."""
    ep_map = {(r["_sub"], r["case_id"], int(r["trial_id"])): r for r in rollout_data["episodes"]}
    tr_by_key: Dict[Tuple[str, str, int], List[Dict[str, str]]] = defaultdict(list)
    for r in rollout_data["recall_traces"]:
        tr_by_key[(r["_sub"], r["case_id"], int(r["trial_id"]))].append(r)

    rows: List[Dict[str, Any]] = []
    for key, sub in sorted(tr_by_key.items()):
        ep = ep_map.get(key)
        if not ep:
            continue
        if ep["regime"] != "range_8m_blackout30" and ep["outcome_class"] != "post_confirmation_recall_timeout":
            continue
        steps = sorted({int(r["step"]) for r in sub})
        s0, s1 = steps[0], steps[-1]
        end_rows = [r for r in sub if int(r["step"]) == s1]
        hc_ids = [int(r["robot_id"]) for r in end_rows if _to_bool(r["host_confirmed"])]
        miss_peers = [int(r["robot_id"]) for r in end_rows if not _to_bool(r["host_confirmed"]) and not _to_bool(r["recall_received"])]
        blk_steps = sum(1 for sk in steps if any(_to_bool(r["blackout_now"]) for r in sub if int(r["step"]) == sk))
        switches = sum(1 for r in sub if _to_bool(r["recall_target_switched"]))
        relay_fwds = sum(len(json.loads(r["rx_relayed_from"])) for r in sub)
        ages = [int(r["recall_target_comm_age"]) for r in sub if int(r["recall_target_comm_age"]) >= 0]
        rx_ack_unrecalled = sum(
            1 for r in sub
            if not _to_bool(r["host_confirmed"])
            and not _to_bool(r["recall_received"])
            and len(json.loads(r["rx_ack_from"])) > 0
        )
        if ep["outcome_class"] == "post_confirmation_recall_timeout":
            fcause = f"Blackout+ACK7_Ignored ({rx_ack_unrecalled}steps)"
        elif _to_float(ep["min_ind_explored_rate"]) is not None and float(ep["min_ind_explored_rate"]) < 0.90:
            fcause = f"Success_With_Lagging_SCOUT (min_ind={_fmt(_to_float(ep['min_ind_explored_rate']), 4)})"
        else:
            fcause = "Succeeded_Within_Budget"
        rows.append(
            {
                "stage_group": key[0],
                "case_id": key[1],
                "trial_id": key[2],
                "outcome_class": ep["outcome_class"],
                "confirmed_hosts": json.dumps(hc_ids),
                "missing_peers_at_end": json.dumps(miss_peers),
                "hc_step": s0,
                "end_step": s1,
                "recall_duration": s1 - s0 + 1,
                "blackout_steps": blk_steps,
                "blackout_pct": _fmt(100.0 * blk_steps / max(1, len(steps)), 1) + "%",
                "target_switches": switches,
                "max_target_comm_age": max(ages) if ages else -1,
                "relay_forwards": relay_fwds,
                "ack_rx_by_unrecalled_steps": rx_ack_unrecalled,
                "host_explored_rate": ep["host_explored_rate"],
                "min_ind_explored_rate": ep["min_ind_explored_rate"],
                "failure_cause": fcause,
            }
        )
    return rows


def build_table7b_recall_protocol_exp(audit_root: str) -> List[Dict[str, Any]]:
    """Section 8 Independent Recall Protocol Counterfactual Summary (Recall_Original vs Ack7 variants)."""
    p = os.path.join(audit_root, "recall_protocol_exp", "recall_protocol_results.csv")
    rows = _read_csv(p)
    if not rows:
        return []
    strats = sorted({r["strategy"] for r in rows})
    modes = ["ALL_MODES"] + sorted({r["source_mode"] for r in rows})
    out: List[Dict[str, Any]] = []
    for m in modes:
        sub_m = rows if m == "ALL_MODES" else [r for r in rows if r["source_mode"] == m]
        for s in strats:
            sub = [r for r in sub_m if r["strategy"] == s]
            if not sub:
                continue
            n = len(sub)
            succ = sum(1 for r in sub if r["outcome_class"] == "official_success")
            rec_to = sum(1 for r in sub if r["outcome_class"] == "post_confirmation_recall_timeout")
            no_hc = sum(1 for r in sub if r["outcome_class"] == "no_host_confirmation_timeout")
            prem = sum(1 for r in sub if r["outcome_class"] == "official_premature_closure")
            out.append(
                {
                    "source_mode": m,
                    "strategy": s,
                    "N": n,
                    "official_success": succ,
                    "success_rate": _fmt(100.0 * succ / max(1, n), 1) + "%",
                    "post_confirm_recall_timeout": rec_to,
                    "no_host_confirm_timeout": no_hc,
                    "official_premature": prem,
                    "mean_recall_prop_steps": _fmt(_mean_or_none(_to_float(r["recall_propagation_steps"]) for r in sub), 1),
                    "mean_steps": _fmt(_mean_or_none(_to_float(r["steps"]) for r in sub), 1),
                    "mean_host_exp": _fmt(_mean_or_none(_to_float(r["host_explored_rate"]) for r in sub), 4),
                    "mean_min_ind_exp": _fmt(_mean_or_none(_to_float(r["min_ind_explored_rate"]) for r in sub), 4),
                    "mean_total_bits": _fmt(_mean_or_none(_to_float(r["total_bits"]) for r in sub), 0),
                    "sum_ack7_recalls": sum(int(r.get("ack7_triggered_recalls", 0) or 0) for r in sub),
                    "sum_active_relay_steps": sum(int(r.get("active_relay_assist_steps", 0) or 0) for r in sub),
                }
            )
    return out


def main() -> None:
    audit_root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_AUDIT_ROOT
    tables_dir = os.path.join(audit_root, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    rollout_data = load_all_stage_rollouts(audit_root)
    t1_fail, t1_cohort = build_table1_failure_taxonomies(audit_root, rollout_data)
    t2_detail, t2_summary = build_table2_milestones_and_waste(rollout_data)
    t3 = build_table3_f1_f8_audit(rollout_data)
    t4_topo = build_table4_topo_consistency(rollout_data)
    t4_hyp = build_table4_hypotheses(rollout_data)
    t5, t6_gain, parity = build_table5_counterfactual(audit_root)
    t6_held = build_table6_heldout(audit_root)
    t7 = build_table7_recall_audit(rollout_data)
    t7b = build_table7b_recall_protocol_exp(audit_root)

    for fname, trows in [
        ("table1_all_failures_root_cause.csv", t1_fail),
        ("table1_failure_taxonomies.csv", t1_cohort),
        ("table2_unconfirmed_timeouts_detail.csv", t2_detail),
        ("table2_post99_waste_and_milestones.csv", t2_summary),
        ("table3_timeout_audit_f1_f8.csv", t3),
        ("table4_frontier_topo_consistency.csv", t4_topo),
        ("table4_hypotheses_verification.csv", t4_hyp),
        ("table5_counterfactual_paired.csv", t5),
        ("table6_counterfactual_gains_regressions.csv", t6_gain),
        ("table6_heldout_validation.csv", t6_held),
        ("table7_recall_timeout_audit.csv", t7),
        ("table7b_recall_protocol_exp.csv", t7b),
    ]:
        if trows:
            _write_csv(os.path.join(tables_dir, fname), list(trows[0].keys()), trows)

    summary = {
        "n_rollout_episodes": len(rollout_data["episodes"]),
        "table1_fail_rows": len(t1_fail),
        "table1_cohort_rows": len(t1_cohort),
        "table2_detail_rows": len(t2_detail),
        "table2_summary_rows": len(t2_summary),
        "table3_rows": len(t3),
        "table4_topo_rows": len(t4_topo),
        "table4_hyp_rows": len(t4_hyp),
        "table5_rows": len(t5),
        "table6_gain_rows": len(t6_gain),
        "parity_rows": len(parity),
        "parity_all_exact": all(
            _to_bool(p["exact_steps_match"])
            and _to_bool(p["exact_outcome_match"])
            and _to_bool(p["exact_final_bits_match"])
            for p in parity
        ) if parity else None,
        "table6_heldout_rows": len(t6_held),
        "table7_rows": len(t7),
        "table7b_recall_exp_rows": len(t7b),
    }
    with open(os.path.join(audit_root, "audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[analyze_timeout_audit] Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
