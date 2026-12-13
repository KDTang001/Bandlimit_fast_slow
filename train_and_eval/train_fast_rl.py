"""Ray + SAC Fast-RL Training Loop for Bandlimit_fast_slow (R2).

Strictly zero LLM calls: runs MockSlowPlanner + RewardShaper + FastSlowEnv.
Uses 1-thread CPU Ray rollout workers + 1 global GPU SAC learner (< 3 GiB VRAM).
"""

from __future__ import annotations

import os

# Must be set before importing numpy / torch / ray to avoid 256-core thread contention
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import math
import random
import sys
import time
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import ray
import torch
import torch.nn as nn
import torch.optim as optim

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.modules.setdefault("TRAINING", False)

from config.fs_config import (  # noqa: E402
    CO_FEATURE_DIM,
    EMBEDDING_DIM,
    FSConfig,
    K_SIZE,
    MAX_TEAMMATES,
    NODE_INPUT_DIM,
)
from env.fs_env import FastSlowEnv  # noqa: E402
from model.attention_net import AttentionPolicyNet, AttentionQNet  # noqa: E402
from planner.mock_slow_planner import (  # noqa: E402
    MockSlowPlanner,
    SlowPlan,
    _astar_community_path,
    _dijkstra_all,
    _extract_communities_and_adj,
    _nearest_community,
)
from train_and_eval.reward_shaper import RewardShaper  # noqa: E402


class _CurriculumSlowPlanner(MockSlowPlanner):
    """Training-only MockSlowPlanner variant injecting distant-target corridor traversals."""

    def __init__(self, rng_seed: int = 0, distant_prob: float = 0.35, **kwargs: Any) -> None:
        super().__init__(rng_seed=rng_seed, **kwargs)
        self.distant_prob = float(distant_prob)

    def plan(
        self,
        robot_id: int,
        community_graph: Any,
        own_pos: Sequence[float],
        step: int,
        teammate_beliefs: Optional[Any] = None,
        frontier_sub_clusters: Optional[Dict[int, List[Tuple[float, float]]]] = None,
    ) -> SlowPlan:
        plan = super().plan(
            robot_id=robot_id,
            community_graph=community_graph,
            own_pos=own_pos,
            step=step,
            teammate_beliefs=teammate_beliefs,
            frontier_sub_clusters=frontier_sub_clusters,
        )
        if plan.mode != "EXPLORE" or float(self.rng.random()) >= self.distant_prob:
            return plan

        communities, adj = _extract_communities_and_adj(community_graph)
        if len(communities) < 4:
            return plan
        pos_xy = (float(own_pos[0]), float(own_pos[1]))
        curr_cid = _nearest_community(pos_xy, communities)
        geo_dists, _ = _dijkstra_all(curr_cid, communities, adj)
        far_frontiers = [
            cid
            for cid, info in communities.items()
            if info["frontier_count"] > 0 and geo_dists.get(cid, 0.0) >= 180.0
        ]
        if not far_frontiers:
            return plan

        far_frontiers.sort(key=lambda c: geo_dists.get(c, 0.0), reverse=True)
        chosen_cid = int(far_frontiers[int(self.rng.integers(0, min(3, len(far_frontiers))))])
        cid_path = _astar_community_path(curr_cid, chosen_cid, communities, adj)
        macro_path = [communities[c]["centroid"] for c in cid_path if c in communities]
        if not macro_path:
            return plan

        distant_plan = SlowPlan(
            mode="EXPLORE",
            target_sequence=[chosen_cid],
            rendezvous_hub=None,
            predicted_teammate_cleared=plan.predicted_teammate_cleared,
            switch_to_rdv_after_first_comm=False,
            reason_summary=f"curriculum_distant: cid={chosen_cid}",
            macro_path=macro_path,
            created_step=int(step),
        )
        t_plan = int(self.rng.integers(self.replan_interval_range[0], self.replan_interval_range[1] + 1))
        self._robot_state[robot_id] = {"plan": distant_plan, "next_replan_step": int(step) + t_plan}
        return distant_plan


CSV_FIELDS = [
    "episode",
    "stage",
    "n_agent",
    "map_dir",
    "map_name",
    "comm_regime",
    "steps",
    "explored_rate",
    "mean_ind_explored_rate",
    "reward",
    "max_travel_dist",
    "mean_travel_dist",
    "overlap_ratio",
    "steps_to_95_coverage",
    "bits_per_step",
    "policy_loss",
    "q_loss",
    "entropy",
    "log_alpha",
    "rollout_wall_s",
    "elapsed_wall_s",
]


def _list_maps(rel_dir: str) -> List[str]:
    full = os.path.join(_PROJECT_ROOT, rel_dir)
    if not os.path.isdir(full):
        return []
    return sorted(
        os.path.join(full, f)
        for f in os.listdir(full)
        if f.lower().endswith((".png", ".jpg", ".bmp"))
    )


def _select_curriculum_spec(
    episode_idx: int,
    total_episodes: int,
    stage_a_frac: float,
    rng: random.Random,
    stage_a_pools: Sequence[Tuple[str, List[str]]],
    stage_b_pools: Sequence[Tuple[str, List[str]]],
) -> Dict[str, Any]:
    """Choose curriculum stage, map path, robot count, max_steps, and comm regime."""
    stage_a_end = int(round(total_episodes * stage_a_frac))
    if episode_idx <= stage_a_end:
        stage = "stage_a"
        pools = [(name, paths) for name, paths in stage_a_pools if paths]
        if not pools:
            pools = [(name, paths) for name, paths in stage_b_pools if paths]
        pool_name, paths = rng.choice(pools)
        map_path = rng.choice(paths)
        n_agent = rng.choice([3, 4])
        max_steps = 160
        regime = "ideal" if rng.random() < 0.70 else "range_25m"
    else:
        stage = "stage_b"
        pools = [(name, paths) for name, paths in stage_b_pools if paths]
        if not pools:
            pools = [(name, paths) for name, paths in stage_a_pools if paths]
        pool_name, paths = rng.choice(pools)
        map_path = rng.choice(paths)
        n_agent = rng.choice([4, 5])
        max_steps = 220 if ("complex" in pool_name or "difficult" in pool_name) else 190
        u = rng.random()
        if u < 0.30:
            regime = "ideal"
        elif u < 0.60:
            regime = "range_25m"
        elif u < 0.80:
            regime = "range_12m_drop50"
        else:
            regime = "range_8m_blackout30"

    return {
        "stage": stage,
        "pool_name": pool_name,
        "map_path": map_path,
        "n_agent": n_agent,
        "max_steps": max_steps,
        "regime": regime,
    }


@ray.remote(num_cpus=1, num_gpus=0)
class FastRLRolloutWorker:
    """CPU-only Ray actor running decentralized FastSlowEnv rollouts."""

    def __init__(self, worker_id: int, base_seed: int = 2026, distant_prob: float = 0.35) -> None:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        torch.set_num_threads(1)

        self.worker_id = int(worker_id)
        self.base_seed = int(base_seed)
        self.distant_prob = float(distant_prob)
        self.policy_net = AttentionPolicyNet(
            node_input_dim=NODE_INPUT_DIM,
            embedding_dim=EMBEDDING_DIM,
            co_feature_dim=CO_FEATURE_DIM,
            k_size=K_SIZE,
            max_teammates=MAX_TEAMMATES,
        )
        self.policy_net.eval()
        self.fs_config = FSConfig()
        self.reward_shaper = RewardShaper(config=self.fs_config.reward)

    def rollout(
        self,
        policy_weights: Dict[str, torch.Tensor],
        episode_spec: Dict[str, Any],
        episode_idx: int,
    ) -> Dict[str, Any]:
        self.policy_net.load_state_dict(policy_weights)
        self.policy_net.eval()

        ep_seed = self.base_seed + episode_idx * 31 + self.worker_id
        slow_planner = _CurriculumSlowPlanner(rng_seed=ep_seed, distant_prob=self.distant_prob, d0=400.0)
        env = FastSlowEnv(
            n_agent=int(episode_spec["n_agent"]),
            map_path=str(episode_spec["map_path"]),
            regime=str(episode_spec["regime"]),
            fs_config=self.fs_config,
            max_steps=int(episode_spec["max_steps"]),
            seed=ep_seed,
            slow_planner=slow_planner,
            reward_shaper=self.reward_shaper,
            enable_reward_shaping=True,
            enable_tom_packet=True,
            enable_slow_rdv=True,
            enable_reconnect_refl=True,
            enable_lipschitz_portal=True,
            done_explored_thresh=0.97,
            topo_update_interval=5,
            record_history=False,
        )
        res = env.run_episode(
            policy_net=self.policy_net,
            greedy=False,
            device="cpu",
            collect_experience=True,
        )
        metrics = res["metrics"]
        metrics["stage"] = episode_spec["stage"]
        metrics["map_dir"] = episode_spec["pool_name"]
        metrics["comm_regime"] = episode_spec["regime"]
        return {
            "worker_id": self.worker_id,
            "episode": int(episode_idx),
            "metrics": metrics,
            "buffer": res["buffer"],
        }


def _sac_update_step(
    policy_net: AttentionPolicyNet,
    q_net1: AttentionQNet,
    q_net2: AttentionQNet,
    target_q_net1: AttentionQNet,
    target_q_net2: AttentionQNet,
    log_alpha: torch.Tensor,
    policy_opt: optim.Optimizer,
    q1_opt: optim.Optimizer,
    q2_opt: optim.Optimizer,
    alpha_opt: optim.Optimizer,
    batch: List[torch.Tensor],
    device: torch.device,
    gamma: float,
    entropy_target: float,
) -> Tuple[float, float, float]:
    (
        node_inputs,
        edge_inputs,
        current_index,
        node_padding_mask,
        edge_padding_mask,
        edge_mask,
        f_co_nbrs,
        coop_mask,
        action,
        reward,
        done,
        next_node_inputs,
        next_edge_inputs,
        next_current_index,
        next_node_padding_mask,
        next_edge_padding_mask,
        next_edge_mask,
        next_f_co_nbrs,
        next_coop_mask,
    ) = [t.to(device, non_blocking=True) for t in batch]

    # Dynamically trim padding columns on GPU for 2-4x faster attention without altering outputs
    max_n = max(1, int((node_padding_mask == 0).sum(dim=-1).max().item()))
    max_nn = max(1, int((next_node_padding_mask == 0).sum(dim=-1).max().item()))

    node_inputs = node_inputs[:, :max_n, :]
    node_padding_mask = node_padding_mask[:, :, :max_n]
    edge_mask = edge_mask[:, :max_n, :max_n]

    next_node_inputs = next_node_inputs[:, :max_nn, :]
    next_node_padding_mask = next_node_padding_mask[:, :, :max_nn]
    next_edge_mask = next_edge_mask[:, :max_nn, :max_nn]

    with torch.no_grad():
        q1_eval = q_net1(
            node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask, f_co_nbrs, coop_mask
        )
        q2_eval = q_net2(
            node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask, f_co_nbrs, coop_mask
        )
        min_q = torch.min(q1_eval, q2_eval)

    logp = policy_net(
        node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask, f_co_nbrs, coop_mask
    )
    alpha = log_alpha.exp().detach()
    policy_loss = torch.sum(
        logp.exp().unsqueeze(2) * (alpha * logp.unsqueeze(2) - min_q.detach()), dim=1
    ).mean()

    with torch.no_grad():
        next_logp = policy_net(
            next_node_inputs,
            next_edge_inputs,
            next_current_index,
            next_node_padding_mask,
            next_edge_padding_mask,
            next_edge_mask,
            next_f_co_nbrs,
            next_coop_mask,
        )
        nq1 = target_q_net1(
            next_node_inputs,
            next_edge_inputs,
            next_current_index,
            next_node_padding_mask,
            next_edge_padding_mask,
            next_edge_mask,
            next_f_co_nbrs,
            next_coop_mask,
        )
        nq2 = target_q_net2(
            next_node_inputs,
            next_edge_inputs,
            next_current_index,
            next_node_padding_mask,
            next_edge_padding_mask,
            next_edge_mask,
            next_f_co_nbrs,
            next_coop_mask,
        )
        next_q = torch.min(nq1, nq2)
        value_prime = torch.sum(
            next_logp.exp().unsqueeze(2) * (next_q - alpha * next_logp.unsqueeze(2)), dim=1
        ).unsqueeze(1)
        target_q = reward + gamma * (1.0 - done) * value_prime

    q1_pred = q_net1(
        node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask, f_co_nbrs, coop_mask
    )
    q2_pred = q_net2(
        node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask, f_co_nbrs, coop_mask
    )
    q1_act = torch.gather(q1_pred, 1, action)
    q2_act = torch.gather(q2_pred, 1, action)

    mse = nn.MSELoss()
    q1_loss = mse(q1_act, target_q.detach())
    q2_loss = mse(q2_act, target_q.detach())

    policy_opt.zero_grad()
    policy_loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=5.0)
    policy_opt.step()

    q1_opt.zero_grad()
    q1_loss.backward()
    torch.nn.utils.clip_grad_norm_(q_net1.parameters(), max_norm=200.0)
    q1_opt.step()

    q2_opt.zero_grad()
    q2_loss.backward()
    torch.nn.utils.clip_grad_norm_(q_net2.parameters(), max_norm=200.0)
    q2_opt.step()

    neg_entropy = (logp * logp.exp()).sum(dim=-1)
    alpha_loss = -(log_alpha * (neg_entropy.detach() + entropy_target)).mean()
    alpha_opt.zero_grad()
    alpha_loss.backward()
    alpha_opt.step()

    # Clamp log_alpha to sensible range to prevent premature entropy collapse
    with torch.no_grad():
        log_alpha.clamp_(-2.6, 1.0)

    return float(policy_loss.item()), float(0.5 * (q1_loss.item() + q2_loss.item())), float((-neg_entropy).mean().item())


def train_fast_rl(
    episodes: int = 500,
    workers: int = 16,
    batch_size: int = 128,
    lr: float = 5e-5,
    gamma: float = 0.995,
    replay_size: int = 20000,
    min_buffer_size: int = 1000,
    updates_per_episode: int = 12,
    stage_a_frac: float = 0.50,
    seed: int = 2026,
    checkpoint_path: str = os.path.join(_PROJECT_ROOT, "model", "fast_slow", "checkpoint.pth"),
    log_csv_path: str = os.path.join(_PROJECT_ROOT, "results", "rl_training_log.csv"),
    resume_checkpoint: Optional[str] = None,
    append_log: bool = False,
    distant_prob: float = 0.35,
    reset_alpha: Optional[float] = None,
) -> Dict[str, Any]:
    """Run Ray + SAC multi-stage curriculum Fast-RL training."""
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    os.makedirs(os.path.dirname(log_csv_path), exist_ok=True)

    stage_a_pools = [
        ("train/easy", _list_maps(os.path.join("DungeonMaps", "train", "easy"))),
        ("generated/hybrid_gen", _list_maps(os.path.join("DungeonMaps", "generated", "hybrid_gen"))),
    ]
    stage_b_pools = [
        ("train/difficult", _list_maps(os.path.join("DungeonMaps", "train", "difficult"))),
        ("generated/complex_gen", _list_maps(os.path.join("DungeonMaps", "generated", "complex_gen"))),
    ]

    policy_net = AttentionPolicyNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    ).to(device)
    q_net1 = AttentionQNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    ).to(device)
    q_net2 = AttentionQNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    ).to(device)
    target_q_net1 = AttentionQNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    ).to(device)
    target_q_net2 = AttentionQNet(
        node_input_dim=NODE_INPUT_DIM,
        embedding_dim=EMBEDDING_DIM,
        co_feature_dim=CO_FEATURE_DIM,
        k_size=K_SIZE,
        max_teammates=MAX_TEAMMATES,
    ).to(device)

    log_alpha = torch.tensor([-2.0], dtype=torch.float32, device=device, requires_grad=True)
    policy_opt = optim.Adam(policy_net.parameters(), lr=lr)
    q1_opt = optim.Adam(q_net1.parameters(), lr=lr)
    q2_opt = optim.Adam(q_net2.parameters(), lr=lr)
    alpha_opt = optim.Adam([log_alpha], lr=3e-4)

    start_ep_offset = 0
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        ckpt = torch.load(resume_checkpoint, map_location=device)
        policy_net.load_state_dict(ckpt["policy_model"])
        q_net1.load_state_dict(ckpt["q_net1_model"])
        q_net2.load_state_dict(ckpt["q_net2_model"])
        if reset_alpha is not None:
            with torch.no_grad():
                log_alpha.fill_(float(reset_alpha))
        elif "log_alpha" in ckpt:
            with torch.no_grad():
                log_alpha.copy_(ckpt["log_alpha"].to(device))
        start_ep_offset = int(ckpt.get("episode", 0)) if append_log else 0

    target_q_net1.load_state_dict(q_net1.state_dict())
    target_q_net2.load_state_dict(q_net2.state_dict())
    target_q_net1.eval()
    target_q_net2.eval()

    entropy_target = 0.05 * (-math.log(1.0 / float(K_SIZE)))

    if not ray.is_initialized():
        ray.init(
            ignore_reinit_error=True,
            include_dashboard=False,
            runtime_env={
                "env_vars": {
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1",
                }
            },
        )

    n_workers = max(1, min(int(workers), int(episodes)))
    rollout_workers = [
        FastRLRolloutWorker.remote(i, base_seed=seed, distant_prob=distant_prob)
        for i in range(n_workers)
    ]

    def _cpu_policy_weights() -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in policy_net.state_dict().items()}

    rng_sched = random.Random(seed)
    replay_buffer: List[deque] = [deque(maxlen=replay_size) for _ in range(19)]

    weights_ref = ray.put(_cpu_policy_weights())
    pending = {}
    next_ep_to_launch = 1

    for wid in range(n_workers):
        if next_ep_to_launch <= episodes:
            spec = _select_curriculum_spec(
                next_ep_to_launch, episodes, stage_a_frac, rng_sched, stage_a_pools, stage_b_pools
            )
            fut = rollout_workers[wid].rollout.remote(weights_ref, spec, next_ep_to_launch)
            pending[fut] = wid
            next_ep_to_launch += 1

    t0_wall = time.perf_counter()
    completed = 0
    grad_steps = 0
    best_eval_score = -1e9
    recent_metrics: deque = deque(maxlen=25)
    all_rows: List[Dict[str, Any]] = []

    csv_mode = "a" if (append_log and os.path.exists(log_csv_path)) else "w"
    with open(log_csv_path, csv_mode, newline="") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=CSV_FIELDS)
        if csv_mode == "w":
            writer.writeheader()
            csv_f.flush()

        try:
            while pending:
                done_refs, _ = ray.wait(list(pending.keys()), num_returns=1)
                done_ref = done_refs[0]
                wid = pending.pop(done_ref)
                res = ray.get(done_ref)
                completed += 1

                ep_buf = res["buffer"]
                if ep_buf and len(ep_buf[0]) > 0:
                    for slot in range(19):
                        replay_buffer[slot].extend(ep_buf[slot])

                # SAC gradient updates
                p_loss_val, q_loss_val, ent_val = 0.0, 0.0, 0.0
                buf_len = len(replay_buffer[0])
                if buf_len >= min_buffer_size:
                    p_losses, q_losses, ents = [], [], []
                    b_sz = min(batch_size, buf_len)
                    for _ in range(updates_per_episode):
                        sample_idx = random.sample(range(buf_len), b_sz)
                        batch = [
                            torch.stack([replay_buffer[slot][idx] for idx in sample_idx], dim=0)
                            for slot in range(19)
                        ]
                        pl, ql, ent = _sac_update_step(
                            policy_net=policy_net,
                            q_net1=q_net1,
                            q_net2=q_net2,
                            target_q_net1=target_q_net1,
                            target_q_net2=target_q_net2,
                            log_alpha=log_alpha,
                            policy_opt=policy_opt,
                            q1_opt=q1_opt,
                            q2_opt=q2_opt,
                            alpha_opt=alpha_opt,
                            batch=batch,
                            device=device,
                            gamma=gamma,
                            entropy_target=entropy_target,
                        )
                        p_losses.append(pl)
                        q_losses.append(ql)
                        ents.append(ent)
                        grad_steps += 1
                        if grad_steps % 64 == 0:
                            target_q_net1.load_state_dict(q_net1.state_dict())
                            target_q_net2.load_state_dict(q_net2.state_dict())
                            target_q_net1.eval()
                            target_q_net2.eval()

                    p_loss_val = float(np.mean(p_losses))
                    q_loss_val = float(np.mean(q_losses))
                    ent_val = float(np.mean(ents))
                    weights_ref = ray.put(_cpu_policy_weights())

                # Launch next episode on freed worker
                if next_ep_to_launch <= episodes:
                    spec = _select_curriculum_spec(
                        next_ep_to_launch, episodes, stage_a_frac, rng_sched, stage_a_pools, stage_b_pools
                    )
                    fut = rollout_workers[wid].rollout.remote(weights_ref, spec, next_ep_to_launch)
                    pending[fut] = wid
                    next_ep_to_launch += 1

                m = res["metrics"]
                elapsed_s = time.perf_counter() - t0_wall
                global_ep = start_ep_offset + completed
                row = {
                    "episode": global_ep,
                    "stage": m["stage"],
                    "n_agent": m["n_agent"],
                    "map_dir": m["map_dir"],
                    "map_name": m["map_name"],
                    "comm_regime": m["comm_regime"],
                    "steps": m["steps"],
                    "explored_rate": round(float(m["explored_rate"]), 5),
                    "mean_ind_explored_rate": round(float(m["mean_ind_explored_rate"]), 5),
                    "reward": round(float(m["reward"]), 4),
                    "max_travel_dist": round(float(m["max_travel_dist"]), 2),
                    "mean_travel_dist": round(float(m["mean_travel_dist"]), 2),
                    "overlap_ratio": round(float(m["overlap_ratio"]), 5),
                    "steps_to_95_coverage": int(m["steps_to_95_coverage"]),
                    "bits_per_step": round(float(m["bits_per_step"]), 2),
                    "policy_loss": round(p_loss_val, 5),
                    "q_loss": round(q_loss_val, 5),
                    "entropy": round(ent_val, 5),
                    "log_alpha": round(float(log_alpha.item()), 4),
                    "rollout_wall_s": round(float(m["episode_wall_sec"]), 3),
                    "elapsed_wall_s": round(elapsed_s, 2),
                }
                writer.writerow(row)
                csv_f.flush()
                all_rows.append(row)
                recent_metrics.append(row)

                if completed % 25 == 0 or completed == episodes:
                    mean_exp = float(np.mean([r["explored_rate"] for r in recent_metrics]))
                    mean_rew = float(np.mean([r["reward"] for r in recent_metrics]))
                    mean_dist = float(np.mean([r["max_travel_dist"] for r in recent_metrics]))
                    print(
                        f"[Ep {global_ep}/{start_ep_offset + episodes} | {m['stage']} | {elapsed_s:.1f}s] "
                        f"buf={buf_len} exp={mean_exp:.3f} rew={mean_rew:.2f} "
                        f"max_dist={mean_dist:.1f} p_loss={p_loss_val:.4f} q_loss={q_loss_val:.4f} "
                        f"ent={ent_val:.3f} alpha={math.exp(float(log_alpha.item())):.4f}",
                        flush=True,
                    )

                if completed % 40 == 0 or completed == episodes:
                    mean_exp = float(np.mean([r["explored_rate"] for r in recent_metrics]))
                    mean_rew = float(np.mean([r["reward"] for r in recent_metrics]))
                    score = mean_exp * 100.0 + mean_rew * 0.1
                    ckpt_payload = {
                        "policy_model": policy_net.state_dict(),
                        "q_net1_model": q_net1.state_dict(),
                        "q_net2_model": q_net2.state_dict(),
                        "log_alpha": log_alpha.detach().cpu(),
                        "policy_optimizer": policy_opt.state_dict(),
                        "q_net1_optimizer": q1_opt.state_dict(),
                        "q_net2_optimizer": q2_opt.state_dict(),
                        "log_alpha_optimizer": alpha_opt.state_dict(),
                        "episode": global_ep,
                        "stage": m["stage"],
                        "mean_explored_rate_25": mean_exp,
                        "mean_reward_25": mean_rew,
                    }
                    torch.save(ckpt_payload, checkpoint_path)
                    if score > best_eval_score and completed >= 40:
                        best_eval_score = score
                        best_path = checkpoint_path.replace(".pth", "_best.pth")
                        torch.save(ckpt_payload, best_path)
        finally:
            for w in rollout_workers:
                try:
                    ray.kill(w)
                except Exception:
                    pass
            ray.shutdown()

    total_wall_s = time.perf_counter() - t0_wall
    init_window = all_rows[: min(25, len(all_rows))]
    final_window = all_rows[max(0, len(all_rows) - 25) :]
    summary = {
        "episodes": completed,
        "wall_time_s": round(total_wall_s, 2),
        "init_explored_rate": float(np.mean([r["explored_rate"] for r in init_window])) if init_window else 0.0,
        "final_explored_rate": float(np.mean([r["explored_rate"] for r in final_window])) if final_window else 0.0,
        "init_reward": float(np.mean([r["reward"] for r in init_window])) if init_window else 0.0,
        "final_reward": float(np.mean([r["reward"] for r in final_window])) if final_window else 0.0,
        "init_max_travel_dist": float(np.mean([r["max_travel_dist"] for r in init_window])) if init_window else 0.0,
        "final_max_travel_dist": float(np.mean([r["max_travel_dist"] for r in final_window])) if final_window else 0.0,
        "checkpoint_path": checkpoint_path,
        "log_csv_path": log_csv_path,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Fast-RL policy for Bandlimit_fast_slow.")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--replay-size", type=int, default=20000)
    parser.add_argument("--min-buffer-size", type=int, default=1000)
    parser.add_argument("--updates-per-ep", type=int, default=12)
    parser.add_argument("--stage-a-frac", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=os.path.join(_PROJECT_ROOT, "model", "fast_slow", "checkpoint.pth"),
    )
    parser.add_argument(
        "--log-csv-path",
        type=str,
        default=os.path.join(_PROJECT_ROOT, "results", "rl_training_log.csv"),
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--append-log", action="store_true")
    parser.add_argument("--distant-prob", type=float, default=0.35)
    parser.add_argument("--reset-alpha", type=float, default=None)
    args = parser.parse_args()

    summary = train_fast_rl(
        episodes=args.episodes,
        workers=args.workers,
        batch_size=args.batch_size,
        lr=args.lr,
        gamma=args.gamma,
        replay_size=args.replay_size,
        min_buffer_size=args.min_buffer_size,
        updates_per_episode=args.updates_per_ep,
        stage_a_frac=args.stage_a_frac,
        seed=args.seed,
        checkpoint_path=args.checkpoint_path,
        log_csv_path=args.log_csv_path,
        resume_checkpoint=args.resume,
        append_log=args.append_log,
        distant_prob=args.distant_prob,
        reset_alpha=args.reset_alpha,
    )
    print("Training Summary:", summary)


if __name__ == "__main__":
    main()
