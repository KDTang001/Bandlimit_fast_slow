"""Targeted Premature-Capture Stress Probe for the 4 CSV-premature Ours cases.

Runs repeated live-vLLM trials ONLY on the 4 original CSV-premature (regime, seed_idx)
cases under identical settings (greedy=True, checkpoint_best.pth) without altering the
primary 18-case benchmark CSVs. Saves all trial logs + full Phase-1/Counterfactual A-E
data & diagnostics for every captured premature (<99% at T_c) episode into
results_closure_diagnosis/premature_capture/.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import json
import multiprocessing as mp
import sys
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

torch.set_num_threads(1)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.modules.setdefault("TRAINING", False)

from config.fs_config import FSConfig  # noqa: E402
from env.fs_env import FastSlowEnv  # noqa: E402
from planner.llm_slow_planner import LLMSlowPlanner  # noqa: E402
from planner.reflection_manager import ReflectionManager  # noqa: E402
from scripts.closure_diag_utils import (  # noqa: E402
    measure_robot_snapshot,
    render_case_diagnostic_figure,
)
from scripts.diagnose_closure_mechanism import (  # noqa: E402
    COUNTERFACTUAL_FIELDS,
    EPISODE_MEAS_FIELDS,
    _append_csv_rows,
    _apply_pending_closures,
    _flatten_meas_row,
    _restore_snapshot_env,
    _run_counterfactual_branch,
    _snapshot_env,
    choose_actions,
    load_cohort_and_scenarios,
)
from train_and_eval.eval_comm_stress import (  # noqa: E402
    LLM_ABLATION_SPECS,
    _check_vllm_health,
    _load_fs_policy,
    _resolve_procthor_building,
)


def run_one_trial(
    meta: Dict[str, Any],
    sc: Dict[str, Any],
    trial_idx: int,
    policy_net: Any,
    llm_planner: LLMSlowPlanner,
    out_dir: str,
) -> Dict[str, Any]:
    building = sc["building"]
    if building is None:
        building = _resolve_procthor_building(sc["building_split"], sc["house_id"], limit=180)
        sc["building"] = building

    regime = meta["regime"]
    spec = LLM_ABLATION_SPECS["Ours"]
    fs_cfg = FSConfig.for_regime(
        regime=regime,
        enable_narrowband=True,
        enable_ddcl=True,
        packet_bits=32,
        enable_surprise_gate=True,
    )
    fs_cfg.llm.plan_interval_max = int(spec["plan_interval_max"])

    llm_planner.reset()
    refl_mgr = ReflectionManager(
        enabled_event_a=bool(spec["enable_event_a"]),
        enabled_event_b=bool(spec["enable_event_b"]),
        enable_memory=bool(spec["enable_memory"]),
    )
    refl_mgr.reset()

    env = FastSlowEnv(
        n_agent=int(sc["n_agent"]),
        building=building,
        team_roles=list(sc["team_roles"]),
        mission_directive=str(sc["mission_directive"]),
        regime=regime,
        fs_config=fs_cfg,
        max_steps=int(sc["max_steps"]),
        seed=int(sc["seed"]),
        slow_planner=llm_planner,
        reflection_manager=refl_mgr,
        enable_reward_shaping=False,
        enable_tom_packet=True,
        enable_slow_rdv=True,
        enable_reconnect_refl=True,
        enable_lipschitz_portal=True,
        enable_ddcl=bool(fs_cfg.comm.enable_ddcl),
        enable_surprise_comm=bool(fs_cfg.comm.enable_surprise_gate),
        packet_bits=32,
        done_explored_thresh=0.99,
        topo_update_interval=5,
        record_history=True,
    )

    pre_snaps: Deque[Dict[str, Any]] = deque(maxlen=5)
    intercept: Dict[str, Any] = {}
    orig_closure_method = FastSlowEnv._update_host_closure_state.__get__(env, FastSlowEnv)

    def _intercepting_closure() -> None:
        if intercept:
            orig_closure_method()
            return
        for i in range(env.n_agent):
            env._sync_valid_frontiers(i)
            if env.host_confirmed[i]:
                continue
            if env.recall_received[i] or env.role_specs[i].clearance != "heavy":
                env.closure_confirm_streak[i] = 0
                continue
            if env.step_count >= 15 and len(env.valid_frontiers[i]) == 0:
                env.closure_confirm_streak[i] += 1
                if env.closure_confirm_streak[i] >= 2 and "host_id" not in intercept:
                    intercept["host_id"] = int(i)
                    intercept["T_c"] = int(env.step_count)
                    intercept["diag_pre_gg"] = measure_robot_snapshot(
                        env,
                        int(i),
                        "Tc_pre_gg",
                        include_gt_components=True,
                        include_fresh_topo_sync=False,
                    )
            else:
                env.closure_confirm_streak[i] = 0

    env._update_host_closure_state = _intercepting_closure  # type: ignore[method-assign]

    obs_list = env.prepare_step_observations(policy_net=policy_net, device="cpu")
    snap_Tc: Optional[Dict[str, Any]] = None
    diag_pre = None
    diag_post = None
    snap_m5 = None
    snap_m1 = None
    aborted_as_normal = False

    while not env.done:
        if (not intercept) and env.step_count >= 9:
            pre_snaps.append(_snapshot_env(env, include_comm_log=False, copy_nodes_list=False))
        actions = choose_actions(env, obs_list, policy_net, greedy=True, device="cpu")
        env.step(actions)

        if intercept and snap_Tc is None:
            h_id = intercept["host_id"]
            host_rate_Tc = float(np.count_nonzero(env.robot_beliefs[h_id] == 255)) / float(env.total_gt_free)
            if host_rate_Tc >= 0.99:
                # Normal closure at T_c: no need to waste counterfactual time
                aborted_as_normal = True
                env._update_host_closure_state = orig_closure_method  # type: ignore[method-assign]
                _apply_pending_closures(env)
                while not env.done:
                    if not env.done:
                        obs_list = env.prepare_step_observations(policy_net=policy_net, device="cpu")
                    actions = choose_actions(env, obs_list, policy_net, greedy=True, device="cpu")
                    env.step(actions)
                break

            diag_pre = intercept["diag_pre_gg"]
            diag_post = measure_robot_snapshot(
                env,
                h_id,
                "Tc_post_gg",
                include_gt_components=True,
                include_fresh_topo_sync=True,
            )
            snap_Tc = _snapshot_env(env)
            if len(pre_snaps) > 0:
                snap_m5 = pre_snaps[0]
                if len(pre_snaps) > 1:
                    snap_m1 = pre_snaps[-1]
            pre_snaps.clear()
            env._update_host_closure_state = orig_closure_method  # type: ignore[method-assign]
            _apply_pending_closures(env)

        if not env.done:
            obs_list = env.prepare_step_observations(policy_net=policy_net, device="cpu")

    llm_planner.drain_inflight_outcomes()
    ep_metrics = env.get_episode_metrics()
    host_exp = float(ep_metrics["host_explored_rate"])
    union_exp = float(ep_metrics["team_union_explored_rate"])
    is_prem = bool(ep_metrics["premature_closure"])

    if not intercept:
        return {
            "trial": trial_idx,
            "triggered_closure": False,
            "premature": False,
            "T_c": int(ep_metrics["steps"]),
            "T_end": int(ep_metrics["steps"]),
            "host_exp": host_exp,
            "union_exp": union_exp,
            "meas_rows": [],
            "cf_rows": [],
        }

    if aborted_as_normal or not is_prem:
        return {
            "trial": trial_idx,
            "triggered_closure": True,
            "premature": is_prem,
            "T_c": int(intercept["T_c"]),
            "T_end": int(ep_metrics["steps"]),
            "host_exp": host_exp,
            "union_exp": union_exp,
            "meas_rows": [],
            "cf_rows": [],
        }

    # Captured a genuine <99% Ours premature episode! Run full diagnostics + A-E!
    host_id = int(intercept["host_id"])
    T_c = int(intercept["T_c"])
    trial_meta = dict(meta)
    trial_meta["case_id"] = f"{meta['case_id']}_premT{trial_idx}"
    trial_meta["replay_class"] = "premature"
    replay_summary = {
        "triggered_closure": True,
        "replay_class": "premature",
        "replay_matches_csv_class": True,
        "host_id": host_id,
        "T_c": T_c,
        "T_end": int(ep_metrics["steps"]),
        "final_host_exp": host_exp,
        "final_union_exp": union_exp,
        "final_min_ind_exp": float(ep_metrics["min_ind_explored_rate"]),
        "final_premature": True,
        "llm_calls": int(ep_metrics["llm_calls"]),
        "llm_success": int(llm_planner.llm_success_calls),
        "llm_fallback": int(llm_planner.llm_fallback_calls),
    }

    meas_rows: List[Dict[str, Any]] = []
    if snap_m5 is not None:
        env_m5 = _restore_snapshot_env(snap_m5, None, attach_llm=False)
        diag_m5 = measure_robot_snapshot(env_m5, host_id, f"Tc_minus_{T_c - env_m5.step_count}", include_gt_components=True)
        meas_rows.append(_flatten_meas_row(trial_meta, replay_summary, diag_m5))
    if snap_m1 is not None:
        env_m1 = _restore_snapshot_env(snap_m1, None, attach_llm=False)
        diag_m1 = measure_robot_snapshot(env_m1, host_id, "Tc_minus_1", include_gt_components=True)
        meas_rows.append(_flatten_meas_row(trial_meta, replay_summary, diag_m1))
    meas_rows.append(_flatten_meas_row(trial_meta, replay_summary, diag_pre))
    meas_rows.append(_flatten_meas_row(trial_meta, replay_summary, diag_post))
    diag_end = measure_robot_snapshot(env, host_id, "T_end", include_gt_components=True)
    meas_rows.append(_flatten_meas_row(trial_meta, replay_summary, diag_end))

    env_vis = _restore_snapshot_env(snap_Tc, None, attach_llm=False)
    render_case_diagnostic_figure(
        os.path.join(out_dir, "figures_cases", f"{trial_meta['case_id']}.png"),
        trial_meta,
        env_vis,
        host_id,
        diag_pre,
        diag_post,
    )

    cf_rows: List[Dict[str, Any]] = []
    for strat in ("A_Original", "B_Delay10", "C_MaxUtil", "D_UtilDist", "E_ResPocket"):
        cf_rows.extend(
            _run_counterfactual_branch(
                case_meta=trial_meta,
                replay_summary=replay_summary,
                snap_Tc=snap_Tc,
                shared_llm_planner=llm_planner,
                policy_net=policy_net,
                strategy_name=strat,
                greedy=True,
            )
        )

    return {
        "trial": trial_idx,
        "triggered_closure": True,
        "premature": True,
        "T_c": T_c,
        "T_end": int(ep_metrics["steps"]),
        "host_exp": host_exp,
        "union_exp": union_exp,
        "meas_rows": meas_rows,
        "cf_rows": cf_rows,
    }


def _worker_capture_target(task: Dict[str, Any]) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    meta = task["meta"]
    sc = task["scenario"]
    policy_net = _load_fs_policy(task["checkpoint"])
    spec = LLM_ABLATION_SPECS["Ours"]
    llm_planner = LLMSlowPlanner(
        base_url=task["vllm_url"],
        model_name=task["vllm_model"],
        timeout_sec=45.0,
        temperature=0.0,
        max_tokens=420,
        allow_rendezvous=bool(spec["allow_rendezvous"]),
        allow_closure_rdv=bool(spec["allow_closure_rdv"]),
        use_forecast_mode_mod=bool(spec["use_forecast_mode_mod"]),
        use_guided_json=True,
        enable_tom_packet=True,
    )
    trials_rows: List[Dict[str, Any]] = []
    meas_rows: List[Dict[str, Any]] = []
    cf_rows: List[Dict[str, Any]] = []
    try:
        for t in range(1, task["max_trials"] + 1):
            t0 = time.perf_counter()
            res = run_one_trial(meta, sc, t, policy_net, llm_planner, task["output_dir"])
            dt = time.perf_counter() - t0
            trials_rows.append(
                {
                    "case_id": meta["case_id"],
                    "regime": meta["regime"],
                    "seed_idx": meta["seed_idx"],
                    "map_name": meta["map_name"],
                    "trial": t,
                    "triggered_closure": res["triggered_closure"],
                    "premature": res["premature"],
                    "T_c": res["T_c"],
                    "T_end": res["T_end"],
                    "host_exp": res["host_exp"],
                    "union_exp": res["union_exp"],
                    "wall_sec": round(dt, 2),
                }
            )
            print(
                f"  [{meta['case_id']}] trial {t}/{task['max_trials']} in {dt:.1f}s: "
                f"prem={res['premature']} T_c={res['T_c']} host={res['host_exp']*100:.2f}%",
                flush=True,
            )
            if res["premature"]:
                meas_rows = res["meas_rows"]
                cf_rows = res["cf_rows"]
                break
        return {
            "case_id": meta["case_id"],
            "trials_rows": trials_rows,
            "meas_rows": meas_rows,
            "cf_rows": cf_rows,
        }
    finally:
        llm_planner._loop_thread.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture real <99% Ours premature episodes")
    parser.add_argument("--csv-path", type=str, default=os.path.join(_PROJECT_ROOT, "results_v2", "eval_episodes.csv"))
    parser.add_argument("--checkpoint", type=str, default=os.path.join(_PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint_best.pth"))
    parser.add_argument("--output-dir", type=str, default=os.path.join(_PROJECT_ROOT, "results_closure_diagnosis", "premature_capture"))
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--vllm-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--max-trials", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    meas_csv = os.path.join(args.output_dir, "premature_measurements.csv")
    cf_csv = os.path.join(args.output_dir, "premature_counterfactuals.csv")
    trials_csv = os.path.join(args.output_dir, "capture_trials.csv")

    items = load_cohort_and_scenarios(args.csv_path)[:4]  # First 4 are the 4 Ours CSV-premature cases!
    served_model = _check_vllm_health(args.vllm_url, args.vllm_model)

    tasks = [
        {
            "meta": m,
            "scenario": {k: v for k, v in s.items() if k != "building"} | {"building": None},
            "checkpoint": args.checkpoint,
            "output_dir": args.output_dir,
            "vllm_url": args.vllm_url,
            "vllm_model": served_model,
            "max_trials": int(args.max_trials),
        }
        for m, s in items
    ]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(tasks)), mp_context=ctx) as ex:
        for res in as_completed([ex.submit(_worker_capture_target, t) for t in tasks]):
            out = res.result()
            _append_csv_rows(
                trials_csv,
                ["case_id", "regime", "seed_idx", "map_name", "trial", "triggered_closure", "premature", "T_c", "T_end", "host_exp", "union_exp", "wall_sec"],
                out["trials_rows"],
            )
            _append_csv_rows(meas_csv, EPISODE_MEAS_FIELDS, out["meas_rows"])
            _append_csv_rows(cf_csv, COUNTERFACTUAL_FIELDS, out["cf_rows"])
            for cf_r in out["cf_rows"]:
                if cf_r["phase"] in ("post_release_final", "final") or (cf_r["horizon_k"] == 10 and cf_r["strategy"] == "B_Delay10") or cf_r["horizon_k"] == 20:
                    print(
                        f"    [{out['case_id']}] CF {cf_r['strategy']}@{cf_r['horizon_k']} ({cf_r['phase']}): "
                        f"host_delta=+{cf_r['host_delta_pp']:.2f}pp (scan={cf_r['host_scan_new_gt_free_px']}px, sync={cf_r['host_sync_only_gt_free_px']}px) "
                        f"| end_host={cf_r['post_release_host_exp']*100:.2f}% rec={cf_r['recovered_from_premature']}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
