"""Section 8 Independent Single-Factor Recall Protocol Diagnostic Runner.

Tests strictly zero-GT, zero-extra-bit single-factor recall improvements under
the original 32-bit CommChannel and range_8m_blackout30 blackout physics,
completely decoupled from H1/H1b/H2 residual-frontier interventions:

  - Recall_Original: Unmodified recall state machine.
  - Recall_Ack7_Closure: Received ANOMALY_RECALL_ACK(7) from an already-closed
    peer also triggers recall_received=True on non-confirmed peers (0 extra bits).
  - Recall_Ack7_ActiveRelay: Adds mobile RELAY assist -- a RELAY that received
    recall stays mobile via _manage_host_recall_sweep until its unacked peer list
    is cleared or episode completes (still keeps formal host_confirmed unchanged).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import gzip
import json
import os
import pickle
import sys
import time
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from env.comm_channel import ANOMALY_RECALL_ACK  # noqa: E402


RECALL_STRATEGIES = (
    "Recall_Original",
    "Recall_Ack7_Closure",
    "Recall_Ack7_ActiveRelay",
)

RECALL_RESULT_FIELDS = [
    "run_key",
    "source_mode",
    "case_id",
    "map_name",
    "regime",
    "seed_idx",
    "trial_id",
    "strategy",
    "branch_step_start",
    "outcome_class",
    "success",
    "decentralized_done",
    "premature_closure",
    "any_host_confirmed",
    "confirmed_host_ids",
    "host_explored_rate",
    "team_union_explored_rate",
    "min_ind_explored_rate",
    "steps",
    "steps_to_host_closure",
    "recall_propagation_steps",
    "total_travel_dist",
    "max_travel_dist",
    "total_bits",
    "llm_calls",
    "ack7_triggered_recalls",
    "active_relay_assist_steps",
    "wall_sec",
]


class RecallProtocolHook:
    """Non-invasive runtime hook isolating single-factor recall protocol variants."""

    def __init__(self, env: Any, strategy: str) -> None:
        if strategy not in RECALL_STRATEGIES:
            raise ValueError(f"Unknown recall strategy: {strategy}")
        self.env = env
        self.strategy = strategy
        self._orig_handle_recall = env._handle_received_recall_packet
        self._orig_update_comms = env._update_communities_and_slow_plans
        self._attached = False
        self.stats = {
            "ack7_triggered_recalls": 0,
            "active_relay_assist_steps": 0,
        }

    def attach(self) -> None:
        if self._attached:
            return
        env = self.env
        strategy = self.strategy
        stats = self.stats
        orig_handle = self._orig_handle_recall
        orig_update_comms = self._orig_update_comms

        def _hooked_handle_recall(
            env_self: Any,
            robot_id: int,
            sender_id: int,
            pkt_dict: Dict[str, Any],
            wx: float,
            wy: float,
        ) -> None:
            orig_handle(robot_id, sender_id, pkt_dict, wx, wy)
            if strategy == "Recall_Original":
                return
            anom_k = int(pkt_dict.get("anomaly_flag", 0))
            if (
                anom_k == ANOMALY_RECALL_ACK
                and (not env_self.host_confirmed[robot_id])
                and (not env_self.recall_received[robot_id])
            ):
                env_self.recall_received[robot_id] = True
                env_self.stand_down[robot_id] = True
                if env_self.recall_source_anchor[robot_id] is None:
                    env_self.recall_source_anchor[robot_id] = (float(wx), float(wy))
                env_self.events_log.append(
                    {
                        "step": int(env_self.step_count),
                        "event": "recall_received_via_ack7",
                        "robot_id": int(robot_id),
                        "from_peer": int(sender_id),
                    }
                )
                stats["ack7_triggered_recalls"] += 1

        def _hooked_update_comms(
            env_self: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            res = orig_update_comms(*args, **kwargs)
            if strategy == "Recall_Ack7_ActiveRelay":
                for i in range(env_self.n_agent):
                    role_nm = getattr(
                        env_self.role_specs[i],
                        "name",
                        getattr(env_self.role_specs[i], "role_name", None),
                    )
                    if (
                        role_nm == "RELAY"
                        and env_self.recall_received[i]
                        and (not env_self.host_confirmed[i])
                    ):
                        unacked = env_self._get_unacked_recall_peers(i)
                        if unacked:
                            env_self.stand_down[i] = False
                            pos_xy = (
                                float(env_self.robot_positions[i][0]),
                                float(env_self.robot_positions[i][1]),
                            )
                            env_self._manage_host_recall_sweep(
                                i,
                                env_self.topo_managers[i].community_graph,
                                pos_xy,
                                unacked,
                            )
                            stats["active_relay_assist_steps"] += 1
            return res

        env._handle_received_recall_packet = types.MethodType(_hooked_handle_recall, env)
        if strategy == "Recall_Ack7_ActiveRelay":
            env._update_communities_and_slow_plans = types.MethodType(_hooked_update_comms, env)
        self._attached = True

    def detach(self) -> None:
        if not self._attached:
            return
        self.env._handle_received_recall_packet = self._orig_handle_recall
        self.env._update_communities_and_slow_plans = self._orig_update_comms
        self._attached = False


def _run_env_with_recall_strategy(
    env: Any,
    proxy: Optional[ValidationLLMProxy],
    policy_net: Any,
    strategy: str,
    run_key: str,
    source_mode: str,
    meta: Dict[str, Any],
    trial_id: int,
    branch_step_start: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    from scripts.run_timeout_audit import choose_actions
    from scripts.timeout_audit_utils import classify_episode_outcome
    hook = RecallProtocolHook(env, strategy=strategy)
    hook.attach()
    obs = env.prepare_step_observations(policy_net=policy_net, device="cpu")
    while not env.done:
        actions = choose_actions(env, obs, policy_net, greedy=True, device="cpu")
        _, done, _ = env.step(actions)
        if not done:
            obs = env.prepare_step_observations(policy_net=policy_net, device="cpu")
    if proxy is not None:
        proxy.drain_inflight_outcomes()
    hook.detach()
    out_cls = classify_episode_outcome(env)
    return {
        "run_key": run_key,
        "source_mode": source_mode,
        "case_id": meta["case_id"],
        "map_name": str(meta.get("map_name") or meta.get("house_id") or ""),
        "regime": meta["regime"],
        "seed_idx": int(meta["seed_idx"]),
        "trial_id": int(trial_id),
        "strategy": strategy,
        "branch_step_start": int(branch_step_start),
        "outcome_class": out_cls["outcome_class"],
        "success": out_cls["success"],
        "decentralized_done": out_cls["decentralized_done"],
        "premature_closure": out_cls["premature_closure"],
        "any_host_confirmed": out_cls["any_host_confirmed"],
        "confirmed_host_ids": json.dumps(out_cls["confirmed_host_ids"]),
        "host_explored_rate": round(out_cls["host_explored_rate"], 6),
        "team_union_explored_rate": round(out_cls["team_union_explored_rate"], 6),
        "min_ind_explored_rate": round(out_cls["min_ind_explored_rate"], 6),
        "steps": out_cls["steps"],
        "steps_to_host_closure": out_cls["steps_to_host_closure"],
        "recall_propagation_steps": out_cls["recall_propagation_steps"],
        "total_travel_dist": round(out_cls["total_travel_dist"], 2),
        "max_travel_dist": round(out_cls["max_travel_dist"], 2),
        "total_bits": out_cls["total_bits"],
        "llm_calls": out_cls["llm_calls"],
        "ack7_triggered_recalls": int(hook.stats["ack7_triggered_recalls"]),
        "active_relay_assist_steps": int(hook.stats["active_relay_assist_steps"]),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def _worker_exec(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    from scripts.run_closure_validation import ValidationLLMProxy
    from scripts.run_timeout_audit import (
        _load_fs_policy,
        _make_base_llm,
        _resolve_procthor_building,
        build_env_for_scenario,
    )
    from scripts.timeout_audit_utils import (
        load_portable_snapshot,
        restore_audit_snapshot,
    )

    policy_net = _load_fs_policy(item["checkpoint"])
    base_llm = _make_base_llm(item["vllm_url"], item["vllm_model"])
    rows: List[Dict[str, Any]] = []
    try:
        task = item["task"]
        if task["source_mode"] == "snapshot_controlled":
            building = _resolve_procthor_building(task["building_split"], task["house_id"], limit=180)
            snap, smeta = load_portable_snapshot(task["snap_path"], building=building)
            shared_cache = dict(smeta.get("shared_trace_cache") or {})
            proxy = (
                ValidationLLMProxy(
                    base_llm=base_llm,
                    replay_mode="controlled",
                    shared_trace_cache=shared_cache,
                    record_to_shared_cache=True,
                    force_sync_miss=True,
                )
                if snap.get("sp_kind") == "proxy"
                else None
            )
            for strat in task["strategies"]:
                if proxy is not None:
                    proxy.replay_mode = "controlled"
                    proxy.record_to_shared_cache = (strat == "Recall_Original")
                env_b = restore_audit_snapshot(snap, proxy=proxy, attach_proxy=(proxy is not None))
                rows.append(
                    _run_env_with_recall_strategy(
                        env=env_b,
                        proxy=proxy,
                        policy_net=policy_net,
                        strategy=strat,
                        run_key=task["run_key"],
                        source_mode=task["source_mode"],
                        meta=smeta,
                        trial_id=int(smeta["trial_id"]),
                        branch_step_start=int(env_b.step_count),
                    )
                )
        else:
            for strat in task["strategies"]:
                env, proxy, _ = build_env_for_scenario(
                    task["meta"], task["scenario"], base_llm, replay_mode="async"
                )
                rows.append(
                    _run_env_with_recall_strategy(
                        env=env,
                        proxy=proxy,
                        policy_net=policy_net,
                        strategy=strat,
                        run_key=task["run_key"],
                        source_mode=task["source_mode"],
                        meta=task["meta"],
                        trial_id=int(task["trial_id"]),
                        branch_step_start=0,
                    )
                )
    finally:
        base_llm._loop_thread.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 8 Independent Recall Protocol Diagnostics")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--step0-repeats", type=int, default=4)
    parser.add_argument("--checkpoint", type=str, default=os.path.join(_PROJECT_ROOT, "model", "fast_slow_v2", "checkpoint_best.pth"))
    parser.add_argument("--output-dir", type=str, default=os.path.join(_PROJECT_ROOT, "results_closure_timeout_audit", "recall_protocol_exp"))
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--vllm-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--strategies", nargs="+", default=list(RECALL_STRATEGIES))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    res_csv = os.path.join(args.output_dir, "recall_protocol_results.csv")
    done_keys = set()
    if args.resume and os.path.isfile(res_csv):
        with open(res_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done_keys.add((r["run_key"], r["strategy"]))

    audit_root = os.path.join(_PROJECT_ROOT, "results_closure_timeout_audit")
    tasks: List[Dict[str, Any]] = []

    # Part A: Paired snapshots from range_8m_blackout30 (val_00012 timeout + test_00068)
    seen_snap_fns = set()
    for d in (
        os.path.join(audit_root, "full_timeout", "snapshots"),
        os.path.join(audit_root, "controls", "snapshots"),
        os.path.join(audit_root, "recall_audit", "snapshots"),
    ):
        if not os.path.isdir(d):
            continue
        sub_lbl = os.path.basename(os.path.dirname(d))
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".pkl.gz"):
                continue
            if not ("val_00012" in fn or "test_00068" in fn or "test_00070" in fn):
                continue
            if "range_8m_blackout30" not in fn:
                continue
            if fn in seen_snap_fns:
                continue
            seen_snap_fns.add(fn)
            full_p = os.path.join(d, fn)
            with gzip.open(full_p, "rb") as f:
                pl = pickle.load(f)
            smeta = pl["meta"]
            rk = f"snap_{sub_lbl}__{fn.replace('.pkl.gz', '')}"
            rem = [s for s in args.strategies if (rk, s) not in done_keys]
            if rem:
                tasks.append(
                    {
                        "source_mode": "snapshot_controlled",
                        "run_key": rk,
                        "snap_path": full_p,
                        "building_split": smeta["building_split"],
                        "house_id": smeta["house_id"],
                        "meta": smeta,
                        "trial_id": int(smeta["trial_id"]),
                        "strategies": rem,
                    }
                )

    # Part B: Fresh Step-0 repeats on val_00012(s10), test_00068(s24), test_00070(s28) under blackout30
    from scripts.run_timeout_audit import _check_vllm_health
    from train_and_eval.eval_comm_stress import build_eval_scenarios
    scenarios = {int(sc["seed_idx"]): sc for sc in build_eval_scenarios(n_seeds=30, base_seed=4200)}
    for sid in (10, 24, 28):
        sc = copy.deepcopy(scenarios[sid])
        sc["building"] = None
        cid = f"Ours_range_8m_blackout30_s{sid}_{sc['map_name']}"
        meta = {
            "case_id": cid,
            "cohort_tag": "section8_recall_step0",
            "config": "Ours",
            "regime": "range_8m_blackout30",
            "seed_idx": sid,
            "seed": int(sc["seed"]),
            "map_name": sc["map_name"],
            "n_agent": int(sc["n_agent"]),
            "max_steps": int(sc["max_steps"]),
        }
        for tid in range(1, int(args.step0_repeats) + 1):
            rk = f"step0__{cid}__t{tid}"
            for s in args.strategies:
                if (rk, s) not in done_keys:
                    tasks.append(
                        {
                            "source_mode": "step0_async",
                            "run_key": rk,
                            "meta": meta,
                            "scenario": sc,
                            "trial_id": tid,
                            "strategies": [s],
                        }
                    )

    if not tasks:
        print("[recall_exp] Nothing left to run.")
        return

    served_model = _check_vllm_health(args.vllm_url, args.vllm_model)
    print(f"[recall_exp] pending={len(tasks)} workers={args.workers} model={served_model}", flush=True)
    work_items = [
        {
            "task": t,
            "checkpoint": args.checkpoint,
            "vllm_url": args.vllm_url,
            "vllm_model": served_model,
        }
        for t in tasks
    ]

    need_header = not os.path.isfile(res_csv) or os.path.getsize(res_csv) == 0
    done_cnt = 0
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
        futs = [ex.submit(_worker_exec, it) for it in work_items]
        for fut in as_completed(futs):
            done_cnt += 1
            rows = fut.result()
            with open(res_csv, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=RECALL_RESULT_FIELDS)
                if need_header:
                    w.writeheader()
                    need_header = False
                for r in rows:
                    w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in RECALL_RESULT_FIELDS})
            r0 = rows[0] if rows else {}
            print(f"  [{done_cnt}/{len(work_items)}] {r0.get('run_key', '')} n={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
