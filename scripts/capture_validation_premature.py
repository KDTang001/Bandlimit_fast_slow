"""Separate Supplemental Premature-Closure Capture Queue (Stage 3 Extension).

Probes repeated live async vLLM trials on the 5 focus Ours configurations (up to
`--max-trials` = 8 additional trials each) without mixing results into the
unconditional Stage-3 `repeated_trials/` dataset.

Saves:
  results_closure_validation/premature_capture/
    capture_trials.csv
    episode_summary.csv
    branch_results.csv
    step_measurements.csv
    replay_consistency.csv
    cases_json/ & cases_masks/
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import multiprocessing as mp
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

torch.set_num_threads(1)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.modules.setdefault("TRAINING", False)

from planner.llm_slow_planner import LLMSlowPlanner  # noqa: E402
from scripts.closure_diag_utils import measure_robot_snapshot  # noqa: E402
from scripts.closure_validation_utils import (  # noqa: E402
    audit_gt_and_frontier_correspondence,
    classify_coverage_gap,
    evaluate_r4d_rule,
    extract_official_outcome,
)
from scripts.diagnose_closure_mechanism import (  # noqa: E402
    _apply_pending_closures,
    choose_actions,
    load_cohort_and_scenarios,
)
from scripts.run_closure_validation import (  # noqa: E402
    BRANCH_RESULTS_FIELDS,
    EPISODE_SUMMARY_FIELDS,
    FOCUS_REPEATED_SPECS,
    REPLAY_CONSISTENCY_FIELDS,
    STEP_MEAS_FIELDS,
    STRATEGIES,
    ValidationLLMProxy,
    _append_rows,
    _compare_replay_traces,
    build_env_for_scenario,
    capture_full_snapshot,
    run_counterfactual_branch,
)
from train_and_eval.eval_comm_stress import (  # noqa: E402
    LLM_ABLATION_SPECS,
    _check_vllm_health,
    _load_fs_policy,
    _resolve_procthor_building,
    build_eval_scenarios,
)

CAPTURE_TRIAL_FIELDS: List[str] = [
    "capture_key",
    "case_id",
    "snapshot_id",
    "regime",
    "seed_idx",
    "seed",
    "map_name",
    "trial_id",
    "triggered_closure",
    "T_c",
    "T_end",
    "first_host_id",
    "first_host_exp_Tc",
    "union_exp_Tc",
    "baseline_termination_reason",
    "baseline_premature_closure",
    "baseline_host_exp",
    "captured_for_counterfactuals",
    "wall_sec",
]


def _run_capture_target_queue(item: Dict[str, Any]) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    meta = item["meta"]
    sc = copy.deepcopy(item["scenario"])
    sc["building"] = _resolve_procthor_building(sc["building_split"], sc["house_id"], limit=180)
    policy_net = _load_fs_policy(item["checkpoint"])
    spec = LLM_ABLATION_SPECS["Ours"]
    base_llm = LLMSlowPlanner(
        base_url=item["vllm_url"],
        model_name=item["vllm_model"],
        timeout_sec=45.0,
        temperature=0.0,
        max_tokens=420,
        allow_rendezvous=bool(spec["allow_rendezvous"]),
        allow_closure_rdv=bool(spec["allow_closure_rdv"]),
        use_forecast_mode_mod=bool(spec["use_forecast_mode_mod"]),
        use_guided_json=True,
        enable_tom_packet=True,
    )

    cap_dir = item["capture_dir"]
    t_csv = os.path.join(cap_dir, "capture_trials.csv")
    e_csv = os.path.join(cap_dir, "episode_summary.csv")
    b_csv = os.path.join(cap_dir, "branch_results.csv")
    s_csv = os.path.join(cap_dir, "step_measurements.csv")
    r_csv = os.path.join(cap_dir, "replay_consistency.csv")

    captured_cnt = 0
    try:
        for t_idx in range(1, int(item["max_trials"]) + 1):
            if int(item["stop_after_captures"]) > 0 and captured_cnt >= int(item["stop_after_captures"]):
                break

            t0 = time.perf_counter()
            # Run prefix cleanly using real async vLLM until T_c
            env, proxy, _ = build_env_for_scenario(meta, sc, base_llm, replay_mode="async")
            assert proxy is not None
            snap_id = f"{meta['case_id']}__cap_{item['branch_mode']}__c{t_idx}"

            intercept: Dict[str, Any] = {}

            def _intercept_closure() -> None:
                for r in range(env.n_agent):
                    env._sync_valid_frontiers(r)
                    if env.host_confirmed[r]:
                        continue
                    if env.recall_received[r] or env.role_specs[r].clearance != "heavy":
                        env.closure_confirm_streak[r] = 0
                        continue
                    if env.step_count >= 15 and len(env.valid_frontiers[r]) == 0:
                        env.closure_confirm_streak[r] += 1
                        if env.closure_confirm_streak[r] >= 2 and "host_id" not in intercept:
                            intercept["host_id"] = int(r)
                            intercept["T_c"] = int(env.step_count)
                    else:
                        env.closure_confirm_streak[r] = 0

            env._update_host_closure_state = _intercept_closure  # type: ignore[method-assign]
            obs_list = env.prepare_step_observations(policy_net=policy_net, device="cpu")
            snap_Tc: Optional[Dict[str, Any]] = None
            diag_Tc: Optional[Dict[str, Any]] = None
            gt_audit_Tc: Optional[Dict[str, Any]] = None

            while not env.done:
                actions = choose_actions(env, obs_list, policy_net, greedy=True, device="cpu")
                env.step(actions)
                if intercept and snap_Tc is None:
                    h_id = int(intercept["host_id"])
                    env.__dict__.pop("_update_host_closure_state", None)
                    snap_Tc = capture_full_snapshot(env, include_comm_log=True, copy_nodes_list=True)
                    diag_Tc = measure_robot_snapshot(env, h_id, "Tc_post_gg", include_gt_components=False, include_fresh_topo_sync=False)
                    gt_audit_Tc = audit_gt_and_frontier_correspondence(env, h_id, map_name=meta["map_name"])
                    break
                if not env.done:
                    obs_list = env.prepare_step_observations(policy_net=policy_net, device="cpu")

            if not intercept or snap_Tc is None or diag_Tc is None or gt_audit_Tc is None:
                proxy.drain_inflight_outcomes()
                off_nc = extract_official_outcome(env, first_host_id=0)
                t_row = {
                    "capture_key": f"{meta['case_id']}_c{t_idx}",
                    "case_id": meta["case_id"],
                    "snapshot_id": snap_id,
                    "regime": meta["regime"],
                    "seed_idx": meta["seed_idx"],
                    "seed": meta["seed"],
                    "map_name": meta["map_name"],
                    "trial_id": t_idx,
                    "triggered_closure": False,
                    "T_c": off_nc["steps"],
                    "T_end": off_nc["steps"],
                    "first_host_id": -1,
                    "first_host_exp_Tc": off_nc["official_host_explored_rate"],
                    "union_exp_Tc": off_nc["team_union_explored_rate"],
                    "baseline_termination_reason": off_nc["termination_reason"],
                    "baseline_premature_closure": False,
                    "baseline_host_exp": off_nc["official_host_explored_rate"],
                    "captured_for_counterfactuals": False,
                    "wall_sec": float(time.perf_counter() - t0),
                }
                _append_rows(t_csv, CAPTURE_TRIAL_FIELDS, [t_row])
                continue

            host_id = int(intercept["host_id"])
            T_c = int(intercept["T_c"])
            gt_free = env.ground_truth == 255
            denom = float(max(1, int(env.total_gt_free)))
            first_h_Tc = float(np.count_nonzero((env.robot_beliefs[host_id] == 255) & gt_free)) / denom
            union_Tc = float(np.count_nonzero((env._team_union_belief == 255) & gt_free)) / denom

            # Run A_Original first (switch proxy to target branch_mode after T_c)
            proxy.replay_mode = str(item["branch_mode"])
            proxy.record_to_shared_cache = (item["branch_mode"] == "controlled")

            an = diag_Tc["all_nodes"]
            gn = diag_Tc["global_graph"]
            cbr = diag_Tc["cluster_counts_by_reason"]
            diag_Tc_meta = {
                "first_host_explored_rate_Tc": first_h_Tc,
                "official_host_explored_rate_Tc": float(env._compute_host_explored_rate()),
                "team_union_explored_rate_Tc": union_Tc,
                "min_ind_explored_rate_Tc": float(min(np.count_nonzero((env.robot_beliefs[r] == 255) & gt_free) / denom for r in range(env.n_agent))),
                "gap_type_Tc": classify_coverage_gap(first_h_Tc, union_Tc),
                "raw_frontier_count_Tc": int(diag_Tc["raw_frontier_count"]),
                "valid_frontier_count_Tc": int(diag_Tc["valid_frontier_count"]),
                "all_cached_u_gt0_Tc": int(an["cached"]["cnt_gt0"]),
                "gg_cached_u_gt0_Tc": int(gn["cached"]["cnt_gt0"]),
                "all_cached_u_max_Tc": float(an["cached"]["max"]),
                "all_cached_u_sum_Tc": float(an["cached"]["sum"]),
                "reachable_positive_nodes_Tc": int(an["reach_cached_gt0"]),
                "reachable_dedup_frontiers_Tc": int(an["dedup_fr_on_reach_cached_gt0"]),
                "rej_exterior_hull_clusters_Tc": int(cbr.get("rej_exterior_hull", 0)),
                "rej_small_int_pocket_clusters_Tc": int(cbr.get("rej_small_int_pocket", 0)),
                "rej_wall_clearance_clusters_Tc": int(cbr.get("rej_wall_clearance", 0)),
                "unsynced_peers_count_Tc": int(diag_Tc["unsynced_peers_cnt"]),
                "last_sync_lag_Tc": int(T_c - int(env.last_highbw_sync_step[host_id])),
            }
            diag_Tc_meta["r4d_triggered"] = evaluate_r4d_rule(
                {
                    "rej_exterior_hull_clusters": diag_Tc_meta["rej_exterior_hull_clusters_Tc"],
                    "all_cached_u_gt0": diag_Tc_meta["all_cached_u_gt0_Tc"],
                }
            )

            res_a = run_counterfactual_branch(
                case_meta=meta,
                snapshot_id=snap_id,
                trial_id=t_idx,
                replay_mode=item["branch_mode"],
                seen_in_round1=True,
                snap_Tc=snap_Tc,
                diag_Tc_meta=diag_Tc_meta,
                gt_audit_Tc=gt_audit_Tc,
                proxy=proxy,
                policy_net=policy_net,
                strategy_name="A_Original",
                first_host_id=host_id,
                T_c=T_c,
                greedy=True,
                record_trace=(item["branch_mode"] == "controlled"),
            )
            row_a = res_a["branch_row"]
            is_prem_or_sub99 = bool(row_a["premature_closure"] or first_h_Tc < 0.99)

            if not is_prem_or_sub99:
                t_row = {
                    "capture_key": f"{meta['case_id']}_c{t_idx}",
                    "case_id": meta["case_id"],
                    "snapshot_id": snap_id,
                    "regime": meta["regime"],
                    "seed_idx": meta["seed_idx"],
                    "seed": meta["seed"],
                    "map_name": meta["map_name"],
                    "trial_id": t_idx,
                    "triggered_closure": True,
                    "T_c": T_c,
                    "T_end": row_a["T_end"],
                    "first_host_id": host_id,
                    "first_host_exp_Tc": first_h_Tc,
                    "union_exp_Tc": union_Tc,
                    "baseline_termination_reason": row_a["termination_reason"],
                    "baseline_premature_closure": bool(row_a["premature_closure"]),
                    "baseline_host_exp": float(row_a["official_host_explored_rate"]),
                    "captured_for_counterfactuals": False,
                    "wall_sec": float(time.perf_counter() - t0),
                }
                _append_rows(t_csv, CAPTURE_TRIAL_FIELDS, [t_row])
                print(
                    f"  [cap {meta['case_id']} c{t_idx}] normal T_c={T_c} A={row_a['official_host_explored_rate']*100:.2f}%",
                    flush=True,
                )
                continue

            # Captured sub-99% or official premature! Run B, C, D + A->A check (if controlled)
            captured_cnt += 1
            res_by_s: Dict[str, Dict[str, Any]] = {"A_Original": res_a}
            replay_rows = []
            if item["branch_mode"] == "controlled":
                proxy.record_to_shared_cache = False
                res_a2 = run_counterfactual_branch(
                    case_meta=meta,
                    snapshot_id=snap_id,
                    trial_id=t_idx,
                    replay_mode="controlled",
                    seen_in_round1=True,
                    snap_Tc=snap_Tc,
                    diag_Tc_meta=diag_Tc_meta,
                    gt_audit_Tc=gt_audit_Tc,
                    proxy=proxy,
                    policy_net=policy_net,
                    strategy_name="A_Original",
                    first_host_id=host_id,
                    T_c=T_c,
                    greedy=True,
                    record_trace=True,
                )
                replay_rows.append(
                    _compare_replay_traces(res_a, res_a2, meta, snap_id, t_idx, "controlled", T_c)
                )

            for strat in ("B_Delay20", "C_MaxUtil20", "D_Sync20"):
                res_by_s[strat] = run_counterfactual_branch(
                    case_meta=meta,
                    snapshot_id=snap_id,
                    trial_id=t_idx,
                    replay_mode=item["branch_mode"],
                    seen_in_round1=True,
                    snap_Tc=snap_Tc,
                    diag_Tc_meta=diag_Tc_meta,
                    gt_audit_Tc=gt_audit_Tc,
                    proxy=proxy,
                    policy_net=policy_net,
                    strategy_name=strat,
                    first_host_id=host_id,
                    T_c=T_c,
                    greedy=True,
                    record_trace=False,
                )

            a_succ = bool(row_a["success"])
            a_prem = bool(row_a["premature_closure"])
            br_rows = []
            st_rows = []
            for strat in STRATEGIES:
                rb = res_by_s[strat]["branch_row"]
                rb["recovered_official_success"] = bool(a_prem and rb["success"])
                rb["successful_baseline_regressed"] = bool(a_succ and (not rb["success"]))
                rb["delta_steps_vs_A"] = int(rb["T_end"]) - int(row_a["T_end"])
                rb["delta_host_dist_vs_A"] = float(rb["host_dist_total"]) - float(row_a["host_dist_total"])
                rb["delta_team_dist_vs_A"] = float(rb["team_dist_total"]) - float(row_a["team_dist_total"])
                rb["delta_comm_bits_vs_A"] = int(rb["total_bits"]) - int(row_a["total_bits"])
                rb["delta_comm_kb_vs_A"] = float(rb["delta_comm_bits_vs_A"]) / 8192.0
                rb["delta_llm_calls_vs_A"] = int(rb["llm_calls"]) - int(row_a["llm_calls"])
                br_rows.append(rb)
                st_rows.extend(res_by_s[strat]["horizon_rows"])

            ep_row = {
                "case_id": meta["case_id"],
                "snapshot_id": snap_id,
                "cohort_tag": meta["cohort_tag"],
                "config": meta["config"],
                "regime": meta["regime"],
                "seed_idx": int(meta["seed_idx"]),
                "seed": int(meta["seed"]),
                "map_name": meta["map_name"],
                "n_agent": int(meta["n_agent"]),
                "max_steps": int(meta["max_steps"]),
                "trial_id": int(t_idx),
                "replay_mode": item["branch_mode"],
                "seen_in_round1": True,
                "triggered_closure": True,
                "T_c": int(T_c),
                "T_end": int(row_a["T_end"]),
                "first_host_id": int(host_id),
                "confirmed_host_ids": row_a["confirmed_host_ids"],
                "recall_host_id": int(row_a["recall_host_id"]),
                "csv_host_explored_rate": float(meta.get("csv_host_explored_rate", -1.0)),
                "csv_premature_closure": meta.get("csv_premature_closure", "unknown"),
                **diag_Tc_meta,
                "unexplored_union_gt_free_px_Tc": int(gt_audit_Tc["team_unexplored_px"]),
                "host_unsynced_gt_free_px_Tc": int(gt_audit_Tc["host_only_unsynced_px"]),
                "largest_comp_px_Tc": int(gt_audit_Tc["largest_comp_px"]),
                "largest_comp_sim_m2_Tc": float(gt_audit_Tc["largest_comp_sim_m2"]),
                "largest_comp_procthor_m2_Tc": float(gt_audit_Tc["largest_comp_procthor_m2"]),
                "largest_comp_geom_cat_Tc": str(gt_audit_Tc["largest_comp_geom_cat"]),
                "largest_comp_truth_cat_Tc": str(gt_audit_Tc["largest_comp_truth_cat"]),
                "sim_px_per_m": float(gt_audit_Tc["sim_px_per_m"]),
                "procthor_px_per_m": float(gt_audit_Tc["procthor_px_per_m"]),
                "baseline_termination_reason": row_a["termination_reason"],
                "baseline_success": a_succ,
                "baseline_premature_closure": a_prem,
                "baseline_host_exp": float(row_a["official_host_explored_rate"]),
                "baseline_union_exp": float(row_a["team_union_explored_rate"]),
                "baseline_llm_calls": int(row_a["llm_calls"]),
                "baseline_llm_success": int(row_a["llm_success_calls"]),
                "baseline_llm_fallback": int(row_a["llm_fallback_calls"]),
                "wall_time": float(time.perf_counter() - t0),
            }
            t_row = {
                "capture_key": f"{meta['case_id']}_c{t_idx}",
                "case_id": meta["case_id"],
                "snapshot_id": snap_id,
                "regime": meta["regime"],
                "seed_idx": meta["seed_idx"],
                "seed": meta["seed"],
                "map_name": meta["map_name"],
                "trial_id": t_idx,
                "triggered_closure": True,
                "T_c": T_c,
                "T_end": row_a["T_end"],
                "first_host_id": host_id,
                "first_host_exp_Tc": first_h_Tc,
                "union_exp_Tc": union_Tc,
                "baseline_termination_reason": row_a["termination_reason"],
                "baseline_premature_closure": a_prem,
                "baseline_host_exp": float(row_a["official_host_explored_rate"]),
                "captured_for_counterfactuals": True,
                "wall_sec": float(time.perf_counter() - t0),
            }
            _append_rows(t_csv, CAPTURE_TRIAL_FIELDS, [t_row])
            _append_rows(e_csv, EPISODE_SUMMARY_FIELDS, [ep_row])
            _append_rows(b_csv, BRANCH_RESULTS_FIELDS, br_rows)
            _append_rows(s_csv, STEP_MEAS_FIELDS, st_rows)
            _append_rows(r_csv, REPLAY_CONSISTENCY_FIELDS, replay_rows)
            print(
                f"  [CAPTURED {meta['case_id']} c{t_idx}] T_c={T_c} Tc_host={first_h_Tc*100:.2f}% "
                f"A={row_a['termination_reason']} B={res_by_s['B_Delay20']['branch_row']['termination_reason']} "
                f"C={res_by_s['C_MaxUtil20']['branch_row']['termination_reason']} D={res_by_s['D_Sync20']['branch_row']['termination_reason']}",
                flush=True,
            )
    finally:
        base_llm._loop_thread.close()

    return {"case_id": meta["case_id"], "captured_cnt": captured_cnt}


def main() -> None:
    parser = argparse.ArgumentParser(description="Separate Supplemental Premature Capture Queue")
    parser.add_argument("--csv-path", type=str, default=os.path.join(_PROJECT_ROOT, "results_v2", "eval_episodes.csv"))
    parser.add_argument("--checkpoint", type=str, default=os.path.join(_PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint_best.pth"))
    parser.add_argument("--capture-dir", type=str, default=os.path.join(_PROJECT_ROOT, "results_closure_validation", "premature_capture"))
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--vllm-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--branch-mode", type=str, default="controlled", choices=["controlled", "async"])
    parser.add_argument("--max-trials", type=int, default=8)
    parser.add_argument("--stop-after-captures", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    os.makedirs(args.capture_dir, exist_ok=True)
    with open(args.csv_path, "r", encoding="utf-8") as f:
        csv_lookup = {(r["config"], r["regime"], int(r["seed_idx"])): r for r in csv.DictReader(f)}
    sc_by_idx = {int(s["seed_idx"]): s for s in build_eval_scenarios(n_seeds=30, base_seed=4200)}
    served_model = _check_vllm_health(args.vllm_url, args.vllm_model)

    items = []
    for cfg, reg, sid, tag in FOCUS_REPEATED_SPECS:
        sc = copy.deepcopy(sc_by_idx[sid])
        sc["building"] = None
        csv_r = csv_lookup.get((cfg, reg, sid), {})
        meta = {
            "case_id": f"Ours_{reg}_s{sid}_{sc['map_name']}",
            "config": cfg,
            "regime": reg,
            "seed_idx": int(sid),
            "seed": int(sc["seed"]),
            "map_name": sc["map_name"],
            "n_agent": int(sc["n_agent"]),
            "max_steps": int(sc["max_steps"]),
            "cohort_tag": f"premature_capture_{tag}",
            "csv_host_explored_rate": float(csv_r["host_explored_rate"]) if csv_r else -1.0,
            "csv_premature_closure": csv_r.get("premature_closure", "unknown"),
        }
        items.append(
            {
                "meta": meta,
                "scenario": sc,
                "checkpoint": args.checkpoint,
                "capture_dir": args.capture_dir,
                "vllm_url": args.vllm_url,
                "vllm_model": served_model,
                "branch_mode": args.branch_mode,
                "max_trials": int(args.max_trials),
                "stop_after_captures": int(args.stop_after_captures),
            }
        )

    if args.workers <= 1:
        for it in items:
            _run_capture_target_queue(it)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(int(args.workers), len(items)), mp_context=ctx) as ex:
            for fut in as_completed([ex.submit(_run_capture_target_queue, it) for it in items]):
                fut.result()


if __name__ == "__main__":
    main()
