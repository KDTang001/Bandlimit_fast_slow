"""Publication-grade Visualization Suite for Bandlimit_fast_slow (ProcTHOR v2).

Generates 4 figures at 300 DPI strictly from real experimental logs & outputs:
  1. results_v2/fig1_rl_convergence.png   (from results_v2/rl_training_log.csv)
  2. results_v2/fig2_comm_degradation.png (from results_v2/eval_summary.json)
  3. results_v2/fig3_ablation_metrics.png (from results_v2/eval_summary.json)
  4. results_v2/fig4_trajectories.png     (from results_v2/fig4_trajectory_showcase.json + .npz)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG_ORDER: Tuple[str, ...] = (
    "IR2 (Native)",
    "IR2",
    "Heuristic-FS",
    "Fixed-30 LLM",
    "Passive-Sync",
    "w/o MI (Event A)",
    "w/o Reflection (m)",
    "Ours",
)

REGIME_ORDER: Tuple[str, ...] = (
    "ideal",
    "range_25m",
    "range_12m_drop50",
    "range_8m_blackout30",
)

REGIME_LABELS: Dict[str, str] = {
    "ideal": "Ideal\n(Full)",
    "range_25m": "R=25m\n(32b Pkt)",
    "range_12m_drop50": "R=12m\n(50% Drop)",
    "range_8m_blackout30": "R=8m\n(30s Blackout)",
}

CONFIG_STYLES: Dict[str, Dict[str, Any]] = {
    "IR2 (Native)": {"color": "#9aa0a6", "marker": "x", "ls": ":", "lw": 1.8, "short": "IR2 (Native)"},
    "IR2": {"color": "#5f6368", "marker": "s", "ls": "--", "lw": 2.0, "short": "IR2 (Recall)"},
    "Heuristic-FS": {"color": "#17a2b8", "marker": "^", "ls": "-.", "lw": 2.0, "short": "Heuristic-FS"},
    "Fixed-30 LLM": {"color": "#d62728", "marker": "P", "ls": ":", "lw": 2.0, "short": "Fixed-30 LLM"},
    "Passive-Sync": {"color": "#9b59b6", "marker": "v", "ls": ":", "lw": 2.1, "short": "Passive-Sync"},
    "w/o MI (Event A)": {"color": "#e67e22", "marker": "D", "ls": "--", "lw": 2.1, "short": "w/o MI (Event A)"},
    "w/o Reflection (m)": {"color": "#2ca02c", "marker": "X", "ls": "--", "lw": 2.1, "short": "w/o Refl (m)"},
    "Ours": {"color": "#1f4e79", "marker": "o", "ls": "-", "lw": 2.8, "short": "Ours"},
}

ROBOT_COLORS: Tuple[str, ...] = (
    "#e41a1c",
    "#377eb8",
    "#4daf4a",
    "#984ea3",
    "#ff7f00",
    "#a65628",
)


def _apply_pub_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _rolling_stats(values: np.ndarray, window: int = 15) -> Tuple[np.ndarray, np.ndarray]:
    n = len(values)
    means = np.zeros(n, dtype=np.float64)
    stds = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - window + 1)
        seg = values[lo : i + 1]
        means[i] = float(np.mean(seg))
        stds[i] = float(np.std(seg)) if len(seg) > 1 else 0.0
    return means, stds


# ---------------------------------------------------------------------------
# Fig 1: RL Convergence Curves
# ---------------------------------------------------------------------------


def plot_fig1_rl_convergence(rl_log_csv: str, out_path: str, window: int = 15) -> bool:
    if not os.path.isfile(rl_log_csv):
        print(f"[visualize] Skipping Fig 1: missing {rl_log_csv}")
        return False

    episodes: List[int] = []
    stages: List[str] = []
    rewards: List[float] = []
    explored: List[float] = []
    host_exp: List[float] = []
    has_host_exp = False
    min_ind: List[float] = []
    max_dists: List[float] = []
    p_losses: List[float] = []
    q_losses: List[float] = []
    entropies: List[float] = []

    with open(rl_log_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or ())
        has_host_exp = "host_explored_rate" in fieldnames
        for row in reader:
            episodes.append(int(row["episode"]))
            stages.append(str(row.get("stage", "stage_a")))
            rewards.append(float(row["reward"]))
            explored.append(float(row["explored_rate"]) * 100.0)
            if has_host_exp and str(row.get("host_explored_rate", "")).strip() != "":
                host_exp.append(float(row["host_explored_rate"]) * 100.0)
            elif has_host_exp:
                has_host_exp = False
            min_ind.append(float(row.get("min_ind_explored_rate", row["explored_rate"])) * 100.0)
            max_dists.append(float(row["max_travel_dist"]))
            p_losses.append(float(row["policy_loss"]))
            q_losses.append(float(row["q_loss"]))
            entropies.append(float(row["entropy"]))

    if not episodes:
        print(f"[visualize] Skipping Fig 1: empty {rl_log_csv}")
        return False

    ep_arr = np.arange(1, len(episodes) + 1, dtype=np.int64)
    rew_arr = np.asarray(rewards, dtype=np.float64)
    exp_arr = np.asarray(explored, dtype=np.float64)
    min_arr = np.asarray(min_ind, dtype=np.float64)
    dist_arr = np.asarray(max_dists, dtype=np.float64)
    pl_arr = np.asarray(p_losses, dtype=np.float64)
    ql_arr = np.asarray(q_losses, dtype=np.float64)
    ent_arr = np.asarray(entropies, dtype=np.float64)

    stage_b_ep: Optional[int] = None
    for idx_ep, st in enumerate(stages, start=1):
        if st == "stage_b":
            stage_b_ep = idx_ep
            break

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), constrained_layout=True)

    # (a) Episode Reward
    ax = axes[0, 0]
    m, s = _rolling_stats(rew_arr, window=window)
    ax.plot(ep_arr, rew_arr, color="#a6cee3", alpha=0.30, lw=0.8, label="Raw Episode")
    ax.plot(ep_arr, m, color="#1f78b4", lw=2.2, label=f"Rolling Mean (w={window})")
    ax.fill_between(ep_arr, m - s, m + s, color="#1f78b4", alpha=0.18, label="±1 Std")
    if stage_b_ep is not None:
        ax.axvline(stage_b_ep, color="#d95f02", ls="--", lw=1.4, label="Stage B (Hard/800)")
    ax.set_title("(a) Episode Total Reward")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.legend(loc="best", frameon=True, framealpha=0.9)

    # (b) Team Union, Host & Min Individual Exploration Coverage (%)
    ax = axes[0, 1]
    m_u, s_u = _rolling_stats(exp_arr, window=window)
    m_i, s_i = _rolling_stats(min_arr, window=window)
    ax.plot(ep_arr, exp_arr, color="#b2df8a", alpha=0.25, lw=0.7)
    ax.plot(ep_arr, m_u, color="#33a02c", lw=2.2, label=f"Team Union Mean (w={window})")
    ax.fill_between(ep_arr, np.clip(m_u - s_u, 0, 100), np.clip(m_u + s_u, 0, 100), color="#33a02c", alpha=0.14)
    if has_host_exp and len(host_exp) == len(ep_arr):
        host_arr = np.asarray(host_exp, dtype=np.float64)
        m_h, _ = _rolling_stats(host_arr, window=window)
        ax.plot(ep_arr, m_h, color="#ff7f00", lw=2.1, ls="-", label=f"Host Explored Mean (w={window})")
    ax.plot(ep_arr, m_i, color="#1f4e79", lw=2.0, ls="-.", label=f"Min Indiv. Mean (w={window})")
    ax.axhline(99.0, color="#666666", ls=":", lw=1.3, label="99% Closure Target")
    if stage_b_ep is not None:
        ax.axvline(stage_b_ep, color="#d95f02", ls="--", lw=1.4)
    ax.set_title("(b) Exploration & Closure Coverage (%)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Coverage (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # (c) Max Travel Distance
    ax = axes[1, 0]
    m, s = _rolling_stats(dist_arr, window=window)
    ax.plot(ep_arr, dist_arr, color="#cab2d6", alpha=0.30, lw=0.8, label="Raw Episode")
    ax.plot(ep_arr, m, color="#6a3d9a", lw=2.2, label=f"Rolling Mean (w={window})")
    ax.fill_between(ep_arr, np.maximum(0, m - s), m + s, color="#6a3d9a", alpha=0.18)
    if stage_b_ep is not None:
        ax.axvline(stage_b_ep, color="#d95f02", ls="--", lw=1.4)
    ax.set_title("(c) Max Robot Travel Distance (px)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Max Travel Distance (px)")
    ax.legend(loc="best", frameon=True, framealpha=0.9)

    # (d) SAC Losses & Policy Entropy
    ax = axes[1, 1]
    ql_m, _ = _rolling_stats(ql_arr, window=window)
    pl_m, _ = _rolling_stats(pl_arr, window=window)
    ent_m, _ = _rolling_stats(ent_arr, window=window)
    l1 = ax.plot(ep_arr, ql_m, color="#e31a1c", lw=2.0, label="Critic Q-Loss")
    l2 = ax.plot(ep_arr, pl_m, color="#1f4e79", lw=2.0, label="Policy Loss")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(ep_arr, ent_m, color="#ff7f00", ls="--", lw=1.8, label="Policy Entropy")
    ax2.set_ylabel("Entropy (nats)", color="#ff7f00")
    ax2.tick_params(axis="y", colors="#ff7f00")
    if stage_b_ep is not None:
        ax.axvline(stage_b_ep, color="#d95f02", ls="--", lw=1.4)
    ax.set_title("(d) SAC Actor-Critic Losses & Entropy")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Loss")
    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="best", frameon=True, framealpha=0.9)

    fig.suptitle("Fast-System 11-Dim Attention MARL Convergence on ProcTHOR-10K (Zero-LLM Training)", y=1.04)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] Saved {out_path}", flush=True)
    return True


# ---------------------------------------------------------------------------
# Fig 2: Communication Stress Degradation Curves
# ---------------------------------------------------------------------------


def plot_fig2_comm_degradation(summary_json_path: str, out_path: str) -> bool:
    if not os.path.isfile(summary_json_path):
        print(f"[visualize] Skipping Fig 2: missing {summary_json_path}")
        return False

    with open(summary_json_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    cells = summary.get("cells", {})
    configs = [c for c in CONFIG_ORDER if c in cells] + [c for c in summary.get("configs", []) if c not in CONFIG_ORDER and c in cells]
    regimes = [r for r in REGIME_ORDER if any(r in cells.get(c, {}) for c in configs)]
    if not configs or not regimes:
        print("[visualize] Skipping Fig 2: no populated cells")
        return False

    x = np.arange(len(regimes), dtype=np.float64)
    x_labels = [REGIME_LABELS.get(r, r) for r in regimes]

    done_pct = int(round(float(summary.get("done_thresh", 0.99)) * 100.0))
    has_host_key = any(
        "host_explored_rate" in cells.get(c, {}).get(r, {})
        for c in configs
        for r in regimes
    )
    has_steps_key = any(
        "steps" in cells.get(c, {}).get(r, {})
        for c in configs
        for r in regimes
    )
    cov_key = "host_explored_rate" if has_host_key else "min_ind_explored_rate"
    cov_title = "(b) Host Explored Coverage (%)" if has_host_key else "(b) Min Individual Explored Rate (%)"
    cov_ylabel = "Host Explored Rate (%)" if has_host_key else "Min Individual Coverage (%)"
    step_key = "steps" if has_steps_key else "steps_to_full_merge"
    step_title = "(c) Episode Stop Step (Closure / Halt)" if has_steps_key else f"(c) Steps to Full Merge (min_ind >= {done_pct}%)"
    step_ylabel = "Steps to Stop" if has_steps_key else "Steps to Full Merge"

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), constrained_layout=True)
    panel_specs = [
        (axes[0, 0], "success_rate", 100.0, f"(a) Task Success Rate (% @ {done_pct}% Target)", "Task Success Rate (%)", (0, 108)),
        (axes[0, 1], cov_key, 100.0, cov_title, cov_ylabel, (65, 105)),
        (axes[1, 0], step_key, 1.0, step_title, step_ylabel, None),
        (axes[1, 1], "max_travel_dist", 1.0, "(d) Max Robot Travel Distance (px)", "Max Travel Distance (px)", None),
    ]

    for ax, metric_key, scale, title, ylabel, ylim in panel_specs:
        for idx, cfg in enumerate(configs):
            st = CONFIG_STYLES.get(cfg, {"color": f"C{idx}", "marker": "o", "ls": "-", "lw": 2.0, "short": cfg})
            means = []
            stds = []
            has_any_std = False
            valid_x = []
            for xi, reg in enumerate(regimes):
                cell = cells.get(cfg, {}).get(reg)
                if not cell or metric_key not in cell:
                    continue
                entry = cell[metric_key]
                if isinstance(entry, dict):
                    if entry.get("mean") is None:
                        continue
                    m_val = float(entry["mean"]) * scale
                    s_val = float(entry.get("std") or 0.0) * scale
                    has_any_std = True
                elif entry is not None:
                    m_val = float(entry) * scale
                    s_val = 0.0
                else:
                    continue
                valid_x.append(xi + (idx - (len(configs) - 1) / 2.0) * 0.025)
                means.append(m_val)
                stds.append(s_val)
            if not valid_x:
                continue
            if has_any_std:
                ax.errorbar(
                    valid_x,
                    means,
                    yerr=stds,
                    color=st["color"],
                    marker=st["marker"],
                    linestyle=st["ls"],
                    linewidth=st["lw"],
                    markersize=6.0,
                    capsize=3.0,
                    elinewidth=1.05,
                    alpha=0.95,
                    label=st["short"],
                    zorder=5 if cfg == "Ours" else 3,
                )
            else:
                ax.plot(
                    valid_x,
                    means,
                    color=st["color"],
                    marker=st["marker"],
                    linestyle=st["ls"],
                    linewidth=st["lw"],
                    markersize=6.2,
                    alpha=0.95,
                    label=st["short"],
                    zorder=5 if cfg == "Ours" else 3,
                )
        if ylim is not None:
            ax.set_ylim(*ylim)
            if scale == 100.0 and ("host_explored" in metric_key or "min_ind" in metric_key):
                ax.axhline(float(done_pct), color="#444444", lw=1.0, ls=":")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_ylabel(ylabel)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.075),
        ncol=min(4, len(configs)),
        frameon=True,
        framealpha=0.95,
    )
    fig.suptitle("ProcTHOR-10K Stress Evaluation Across Physical RF Link Regimes (Mean ± Std)", y=1.135)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] Saved {out_path}", flush=True)
    return True


# ---------------------------------------------------------------------------
# Fig 3: Ablation Metrics Comparison
# ---------------------------------------------------------------------------


def plot_fig3_ablation_metrics(summary_json_path: str, out_path: str) -> bool:
    if not os.path.isfile(summary_json_path):
        print(f"[visualize] Skipping Fig 3: missing {summary_json_path}")
        return False

    with open(summary_json_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    cells = summary.get("cells", {})
    configs = [c for c in CONFIG_ORDER if c in cells] + [c for c in summary.get("configs", []) if c not in CONFIG_ORDER and c in cells]
    regimes = [r for r in REGIME_ORDER if any(r in cells.get(c, {}) for c in configs)]
    if not configs or not regimes:
        print("[visualize] Skipping Fig 3: no populated cells")
        return False

    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.2), constrained_layout=True)

    def _grouped_bars(
        ax,
        metric_key: str,
        title: str,
        ylabel: str,
        log_y: bool = False,
        scale: float = 1.0,
        ylim: Optional[Tuple[float, float]] = None,
    ) -> None:
        x = np.arange(len(regimes), dtype=np.float64)
        plot_cfgs = [
            c for c in configs
            if any(
                cells.get(c, {}).get(r, {}).get(metric_key, {}).get("mean") is not None
                for r in regimes
            )
        ]
        n_cfg = len(plot_cfgs)
        if n_cfg == 0:
            ax.set_title(title)
            return
        width = 0.80 / max(1, n_cfg)
        for idx, cfg in enumerate(plot_cfgs):
            st = CONFIG_STYLES.get(cfg, {"color": f"C{idx}", "short": cfg})
            means = []
            stds = []
            for reg in regimes:
                cell = cells.get(cfg, {}).get(reg, {})
                val = cell.get(metric_key, {"mean": None, "std": None})
                raw_m = val.get("mean")
                raw_s = val.get("std")
                m = 0.0 if raw_m is None else float(raw_m) * scale
                s = 0.0 if raw_s is None else float(raw_s) * scale
                if log_y:
                    m = max(m, 1.0)
                    s = min(s, m * 0.85)
                means.append(m)
                stds.append(s)
            offset = (idx - (n_cfg - 1) / 2.0) * width
            edge_lw = 1.3 if cfg == "Ours" else 0.5
            ax.bar(
                x + offset,
                means,
                width=width * 0.92,
                yerr=stds,
                capsize=2.0,
                color=st["color"],
                edgecolor="black" if cfg == "Ours" else "#333333",
                linewidth=edge_lw,
                alpha=0.92,
                label=st["short"],
                error_kw={"elinewidth": 0.8},
            )
        if log_y:
            ax.set_yscale("log")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([REGIME_LABELS.get(r, r) for r in regimes])
        ax.set_ylabel(ylabel)

    _grouped_bars(axes[0, 0], "target_overlap_rate_pct", "(a) Macro Target Overlap Rate (%) (Lower Better)", "Target Overlap (%)", ylim=(0.0, 115.0))
    _grouped_bars(axes[0, 1], "total_comm_mb", "(b) Total Communication Volume (MB) (Lower Better)", "Total Comm (MB)")
    _grouped_bars(axes[0, 2], "high_bw_sync_pair_steps", "(c) High-BW Sync Pair-Steps (Lower Better)", "High-BW Pair-Steps")
    _grouped_bars(axes[1, 0], "total_travel_dist", "(d) Team Total Travel Distance (px) (Lower Better)", "Total Travel Dist (px)")
    _grouped_bars(axes[1, 1], "overlap_ratio", "(e) Spatial Map Redundant Overlap Ratio", "Overlap Ratio")

    # (f) LLM Overhead: LLM Calls + Async Compute vs Blocking Wait Ratio
    ax = axes[1, 2]
    llm_cfgs = [c for c in configs if c not in ("IR2 (Native)", "IR2", "Heuristic-FS")]
    if not llm_cfgs:
        llm_cfgs = configs
    x_c = np.arange(len(llm_cfgs), dtype=np.float64)
    calls_m, calls_s = [], []
    async_pct_m, block_pct_m = [], []
    for cfg in llm_cfgs:
        reg_cells = [cells[cfg][r] for r in regimes if r in cells.get(cfg, {})]
        cm = [float(c["llm_calls"]["mean"]) for c in reg_cells if c.get("llm_calls", {}).get("mean") is not None]
        am = [float(c["async_llm_compute_ratio"]["mean"]) * 100.0 for c in reg_cells if c.get("async_llm_compute_ratio", {}).get("mean") is not None]
        bm = [float(c["blocking_wait_ratio"]["mean"]) * 100.0 for c in reg_cells if c.get("blocking_wait_ratio", {}).get("mean") is not None]
        calls_m.append(float(np.mean(cm)) if cm else 0.0)
        calls_s.append(float(np.std(cm)) if len(cm) > 1 else 0.0)
        async_pct_m.append(float(np.mean(am)) if am else 0.0)
        block_pct_m.append(float(np.mean(bm)) if bm else 0.0)

    bar_colors = [CONFIG_STYLES.get(c, {}).get("color", "#555555") for c in llm_cfgs]
    ax.bar(
        x_c - 0.16,
        calls_m,
        width=0.32,
        yerr=calls_s,
        capsize=3,
        color=bar_colors,
        edgecolor="#222222",
        alpha=0.90,
        label="Mean LLM Calls / Ep",
    )
    ax.set_ylabel("Mean LLM Calls / Episode")
    ax.set_xticks(x_c)
    ax.set_xticklabels([CONFIG_STYLES.get(c, {}).get("short", c) for c in llm_cfgs], rotation=18, ha="right")
    max_calls_top = max((m + s for m, s in zip(calls_m, calls_s)), default=1.0)
    ax.set_ylim(0, max(10.0, max_calls_top * 1.48))
    ax.set_title("(f) Async Slow-Planner Calls & Non-Blocking Wait")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(
        x_c + 0.16,
        async_pct_m,
        width=0.28,
        color="#2ca02c",
        alpha=0.72,
        edgecolor="#1b5e20",
        label="Async LLM Time (%)",
    )
    ax2.plot(
        x_c + 0.16,
        block_pct_m,
        color="#d62728",
        marker="X",
        markersize=7,
        lw=1.8,
        label="Blocking Wait (%)",
    )
    ax2.set_ylabel("Compute / Wait Ratio (%)", color="#2ca02c")
    ax2.set_ylim(0, max(5.0, max(async_pct_m + [1.0]) * 1.48))

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=7.6)

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.072),
        ncol=min(4, len(configs)),
        frameon=True,
        framealpha=0.95,
    )
    fig.suptitle("Ablation Analysis: Target Overlap, Total Comm (MB), Sync Pairs, Team Distance & Async LLM", y=1.132)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] Saved {out_path}", flush=True)
    return True


# ---------------------------------------------------------------------------
# Fig 4: Side-by-Side Multi-Robot Trajectories + Room Structure + RDV/Closure
# ---------------------------------------------------------------------------


def _render_explored_bg(
    gt: np.ndarray,
    explored_union: np.ndarray,
    room_type: Optional[np.ndarray] = None,
    hazard_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render clean RGB background with optional ProcTHOR room tinting and hazard highlights."""
    h, w = gt.shape[:2]
    rgb = np.full((h, w, 3), 215, dtype=np.uint8)
    rgb[explored_union == 255] = [252, 252, 252]

    if room_type is not None and room_type.shape[:2] == (h, w):
        # Soft architectural tints per semantic room class inside explored free space
        room_palette = {
            1: [244, 246, 250],  # CORRIDOR
            2: [252, 247, 236],  # LIVING_HALL
            3: [252, 244, 238],  # KITCHEN
            4: [242, 250, 244],  # BEDROOM
            5: [252, 242, 246],  # BATHROOM
            6: [246, 242, 252],  # OFFICE_STUDY
            7: [245, 243, 238],  # UTILITY_STORAGE
        }
        exp_free = explored_union == 255
        for rid_val, col_val in room_palette.items():
            mask = exp_free & (room_type == rid_val)
            if np.any(mask):
                rgb[mask] = col_val

    if hazard_grid is not None and hazard_grid.shape[:2] == (h, w):
        exp_free = explored_union == 255
        debris_m = exp_free & (hazard_grid == 1)
        heavy_m = exp_free & (hazard_grid == 2)
        if np.any(debris_m):
            rgb[debris_m] = [253, 231, 195]  # soft amber tint for slow debris
        if np.any(heavy_m):
            rgb[heavy_m] = [250, 212, 212]  # soft rose tint for heavy-only blockage

    rgb[explored_union == 1] = [45, 52, 64]
    undisc_wall = (gt == 1) & (explored_union == 127)
    rgb[undisc_wall] = [145, 152, 162]
    return rgb


def plot_fig4_trajectories(showcase_json: str, showcase_npz: str, out_path: str) -> bool:
    if not (os.path.isfile(showcase_json) and os.path.isfile(showcase_npz)):
        print(f"[visualize] Skipping Fig 4: missing {showcase_json} or {showcase_npz}")
        return False

    with open(showcase_json, "r", encoding="utf-8") as f:
        sc = json.load(f)
    npz = np.load(showcase_npz)

    configs_data = sc.get("configs", {})
    panels: List[Tuple[str, str, Dict[str, Any]]] = []
    if "IR2" in configs_data and "ir2_ground_truth" in npz:
        panels.append(("IR2", "ir2", configs_data["IR2"]))
    if "Ours" in configs_data and "ours_ground_truth" in npz:
        panels.append(("Ours", "ours", configs_data["Ours"]))

    if not panels:
        print("[visualize] Skipping Fig 4: no IR2/Ours showcase panels present")
        return False

    fig, axes = plt.subplots(1, len(panels), figsize=(7.0 * len(panels), 6.8), constrained_layout=True)
    if len(panels) == 1:
        axes = [axes]

    regime = sc.get("regime", "range_12m_drop50")

    for ax, (cname, prefix, cdata) in zip(axes, panels):
        gt = npz[f"{prefix}_ground_truth"]
        exp_u = npz[f"{prefix}_explored_union"]
        r_grid = npz[f"{prefix}_room_type"] if f"{prefix}_room_type" in npz else None
        h_grid = npz[f"{prefix}_hazard_grid"] if f"{prefix}_hazard_grid" in npz else None
        bg = _render_explored_bg(gt, exp_u, room_type=r_grid, hazard_grid=h_grid)
        ax.imshow(bg, origin="upper")

        if cname == "Ours":
            for seg in cdata.get("community_edges", []):
                p0, p1 = seg[0], seg[1]
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#ffd92f", alpha=0.55, lw=1.2, zorder=2)
            hubs = cdata.get("community_hubs", [])
            if hubs:
                hx = [h["x"] for h in hubs]
                hy = [h["y"] for h in hubs]
                ax.scatter(hx, hy, s=70, c="#ffed6f", edgecolors="#5c4600", linewidths=1.0, marker="h", alpha=0.92, zorder=4, label="Community Hub")

        trajs = cdata.get("trajectories", [])
        roles = list(cdata.get("team_roles", []))
        for rid, tr in enumerate(trajs):
            if not tr:
                continue
            arr = np.asarray(tr, dtype=np.float64)
            col = ROBOT_COLORS[rid % len(ROBOT_COLORS)]
            role_tag = f" ({roles[rid]})" if rid < len(roles) else ""
            ax.plot(arr[:, 0], arr[:, 1], color=col, lw=1.9, alpha=0.88, zorder=5, label=f"R{rid + 1}{role_tag}")
            ax.scatter([arr[0, 0]], [arr[0, 1]], color=col, marker="^", s=65, edgecolors="black", linewidths=0.8, zorder=6)
            ax.scatter([arr[-1, 0]], [arr[-1, 1]], color=col, marker="o", s=70, edgecolors="black", linewidths=1.0, zorder=7)

        if cname == "Ours":
            evs = cdata.get("rendezvous_events", [])
            rdv_pts = [e for e in evs if e.get("event") in ("switch_to_rdv_after_first_comm", "enter_rdv")]
            cls_pts = [e for e in evs if e.get("event") in ("enter_closure_rdv", "closure_rdv_hub_rotated")]
            rec_pts = [e for e in evs if e.get("event") == "reconnect"]
            if rdv_pts:
                ax.scatter(
                    [e["x"] for e in rdv_pts],
                    [e["y"] for e in rdv_pts],
                    s=120,
                    c="#00e5ff",
                    edgecolors="black",
                    linewidths=1.0,
                    marker="*",
                    zorder=8,
                    label="RDV Switch",
                )
            if cls_pts:
                ax.scatter(
                    [e["x"] for e in cls_pts],
                    [e["y"] for e in cls_pts],
                    s=85,
                    c="#ff00aa",
                    edgecolors="black",
                    linewidths=0.9,
                    marker="P",
                    zorder=9,
                    label="Closure RDV",
                )
            if rec_pts:
                ax.scatter(
                    [e["x"] for e in rec_pts],
                    [e["y"] for e in rec_pts],
                    s=28,
                    c="#76ff03",
                    edgecolors="black",
                    linewidths=0.5,
                    marker="D",
                    alpha=0.65,
                    zorder=7,
                    label="High-BW Sync",
                )

        m = cdata.get("metrics", {})
        dir_str = cdata.get("mission_directive", m.get("mission_directive", ""))
        dir_hdr = f" | Dir-{dir_str}" if dir_str and dir_str != "NONE" else ""
        host_exp_val = float(m.get("host_explored_rate", m.get("min_ind_explored_rate", 0.0)))
        raw_dec = m.get("decentralized_done", False)
        if isinstance(raw_dec, (bool, int, float, np.integer, np.floating)):
            dec_done_val = bool(raw_dec)
        else:
            dec_done_val = str(raw_dec).strip().lower() in ("true", "1", "1.0", "yes")
        raw_hc = m.get("steps_to_host_closure", m.get("steps", 0))
        if raw_hc is None:
            raw_hc = m.get("steps", 0) or 0
        hc_steps = int(float(raw_hc))
        raw_rec = m.get("recall_propagation_steps", 0)
        rec_prop = int(float(0 if raw_rec is None else raw_rec))
        raw_stop = m.get("steps", 0)
        stop_steps = int(float(0 if raw_stop is None else raw_stop))
        info_txt = (
            f"Union: {float(m.get('team_union_explored_rate', m.get('explored_rate', 0.0))) * 100:.1f}% | "
            f"Host: {host_exp_val * 100:.1f}%\n"
            f"Closure: {'Yes' if dec_done_val else 'No'} ({hc_steps}+{rec_prop} st) | "
            f"Stop: {stop_steps} st\n"
            f"Max Dist: {float(m.get('max_travel_dist', 0.0)):.0f} px | "
            f"Comp: {float(m.get('mission_compliance_rate', 1.0)) * 100:.0f}%\n"
            f"Overlap: {float(m.get('overlap_ratio', 0.0)):.2f} | "
            f"Bits/step: {float(m.get('bits_per_step', 0.0)):.0f}"
        )
        ax.text(
            0.02,
            0.02,
            info_txt,
            transform=ax.transAxes,
            fontsize=8.2,
            va="bottom",
            ha="left",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.90, "edgecolor": "#444444"},
            zorder=10,
        )
        disp_name = "IR2 (Same Recall)" if cname == "IR2" else cname
        ax.set_title(f"{disp_name} ({cdata.get('map_pool', '')}/{cdata.get('map_name', '')}{dir_hdr})")
        ax.set_xlabel("X (px)")
        ax.set_ylabel("Y (px)")
        ax.grid(False)

    # Deduplicate legend handles across panels and place cleanly outside the map canvas
    handles_all, labels_all = [], []
    seen_lbl = set()
    for ax in axes:
        hs, ls = ax.get_legend_handles_labels()
        for h, l in zip(hs, ls):
            if l not in seen_lbl:
                seen_lbl.add(l)
                handles_all.append(h)
                labels_all.append(l)
    if handles_all:
        fig.legend(
            handles_all,
            labels_all,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.015),
            ncol=min(5, len(handles_all)),
            fontsize=8.2,
            frameon=True,
            framealpha=0.95,
        )

    fig.suptitle(f"ProcTHOR Multi-Robot Trajectories, Room Topology & RDV/Closure Events ({regime})", y=1.04)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] Saved {out_path}", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures for Bandlimit_fast_slow.")
    parser.add_argument("--results-dir", type=str, default=os.path.join(_PROJECT_ROOT, "results_v2"))
    parser.add_argument("--figs", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--rolling-window", type=int, default=15)
    args = parser.parse_args()

    _apply_pub_rcparams()
    os.makedirs(args.results_dir, exist_ok=True)

    if 1 in args.figs:
        plot_fig1_rl_convergence(
            os.path.join(args.results_dir, "rl_training_log.csv"),
            os.path.join(args.results_dir, "fig1_rl_convergence.png"),
            window=args.rolling_window,
        )
    if 2 in args.figs:
        plot_fig2_comm_degradation(
            os.path.join(args.results_dir, "eval_summary.json"),
            os.path.join(args.results_dir, "fig2_comm_degradation.png"),
        )
    if 3 in args.figs:
        plot_fig3_ablation_metrics(
            os.path.join(args.results_dir, "eval_summary.json"),
            os.path.join(args.results_dir, "fig3_ablation_metrics.png"),
        )
    if 4 in args.figs:
        plot_fig4_trajectories(
            os.path.join(args.results_dir, "fig4_trajectory_showcase.json"),
            os.path.join(args.results_dir, "fig4_trajectory_maps.npz"),
            os.path.join(args.results_dir, "fig4_trajectories.png"),
        )


if __name__ == "__main__":
    main()
