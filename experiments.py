"""
experiments.py -- produces every number, table, and figure for the report
=========================================================================
Usage:
    python3 experiments.py               # full run (~few minutes)
    python3 experiments.py --quick       # small grids, ~1 minute smoke test
    python3 experiments.py --phase bandit
    python3 experiments.py --phase mdp

Figures require matplotlib (pip install matplotlib); without it, only tables
are written.

Tuning protocol (never tune on the numbers we report):
  Bandit : hyperparams tuned on seeds 1000-1019; reported on seeds [7,17,27,37,47]
  MDP    : hyperparams chosen on validation seeds 200000-200299;
           final numbers reported on held-out seeds 100000-100049

Outputs go to ./results/ as CSV, JSON, and PNG files.
"""

import argparse
import csv
import json
import os
import time

import numpy as np

import eval_harness as H
import baseline_agents as BL
import agent_bandit as AB
import agent_mdp as AM
from agent_base import BanditAgent, MDPAgent
from bandit_env import TradingBanditEnv, STRATEGIES
from trading_env import TradingEnv

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_PLT = True
except ImportError:
    HAVE_PLT = False

OUT = "results"
os.makedirs(OUT, exist_ok=True)

BANDIT_TUNE_SEEDS = list(range(1000, 1020))
MDP_VAL_SEEDS = list(range(200_000, 200_300))
PHASE_BOUNDARIES = [80, 140]      # pull indices where regime shifts
ACTION_NAMES = {0: "FLAT", 1: "HOLD", 2: "LONG"}
MOMENTUM_LABELS = ["strong down", "down", "flat", "up", "strong up"]
VOL_LABELS = ["low vol", "med vol", "high vol"]


# ===================================================================== #
# Helper: run bandit eval on a custom seed set
# ===================================================================== #

def _bandit_score(agent_class, seeds: list[int]) -> float:
    H._pin_agent_randomness()
    from bandit_env import STRATEGIES
    rewards = []
    for seed in seeds:
        agent = agent_class(len(STRATEGIES))
        env = TradingBanditEnv(total_pulls=H.BANDIT_N_PULLS)
        env.reset(seed=seed)
        total = 0.0
        for _ in range(H.BANDIT_N_PULLS):
            arm = agent.select_arm()
            r = env.pull(arm)
            agent.update(arm, r)
            total += r
        rewards.append(total)
    return float(np.mean(rewards))


# ===================================================================== #
# Helper: run MDP eval on a custom seed set (train + eval)
# ===================================================================== #

def _mdp_score_on_seeds(agent_class, train_seeds: list[int],
                        eval_seeds: list[int]) -> dict:
    H._pin_agent_randomness()
    env = TradingEnv(episode_length=H.MDP_EPISODE_LENGTH)
    agent = agent_class(TradingEnv.N_STATES, TradingEnv.N_ACTIONS)
    for seed in train_seeds:
        s = env.reset(seed=seed)
        agent.start_episode()
        done = False
        while not done:
            a = agent.act(s)
            ns, r, done, _ = env.step(a)
            agent.update(s, a, r, ns, done)
            s = ns
    agent.set_eval_mode(True)
    returns, dds = [], []
    for seed in eval_seeds:
        s = env.reset(seed=seed)
        done = False
        while not done:
            a = agent.act(s)
            ns, r, done, _ = env.step(a)
            s = ns
        summary = env.episode_summary()
        returns.append(env.portfolio_value - 1.0)
        dds.append(H._max_drawdown(summary.portfolio_values))
    mr = float(np.mean(returns))
    md = float(np.mean(dds))
    return {"score": mr - 0.5 * md, "mean_return": mr, "mean_max_drawdown": md}


# ===================================================================== #
# 1. Bandit baseline scores
# ===================================================================== #

def bandit_baselines():
    print("\n--- Phase 1 baselines ---")
    rows = []
    for cls in [BL.RandomBanditAgent, BL.EpsilonGreedyBanditAgent, AB.Agent]:
        r = H.run_bandit_eval(cls)
        rows.append({"agent": cls.__name__, "score": round(r["score"], 4),
                     **{f"seed_{s}": round(v, 4)
                        for s, v in zip(H.BANDIT_EVAL_SEEDS, r["per_seed_rewards"])}})
        print(f"  {cls.__name__:30s} {r['score']:.4f}")
    _write_csv(f"{OUT}/bandit_results.csv", rows)
    return rows


# ===================================================================== #
# 2. Bandit hyperparameter tuning (on TUNE seeds, not eval seeds)
# ===================================================================== #

def bandit_tuning(quick: bool = False):
    print("\n--- Phase 1 hyperparameter tuning ---")
    epsilons = [0.05, 0.1, 0.2] if not quick else [0.1]
    alphas = [0.1, 0.2, 0.3] if not quick else [0.2]
    windows = [20, 30, 40, 50] if not quick else [30]
    gammas = [0.85, 0.9, 0.95] if not quick else [0.9]

    rows = []

    for eps in epsilons:
        for alpha in alphas:
            class _R(AB.RecencyEpsilonGreedy):
                def __init__(self, n): super().__init__(n, epsilon=eps, alpha=alpha)
            s = _bandit_score(_R, BANDIT_TUNE_SEEDS)
            rows.append({"algo": "RecencyEG", "epsilon": eps, "alpha": alpha,
                         "window": "", "gamma": "", "score": round(s, 4)})

    for w in windows:
        for c in [0.01, 0.02, 0.03]:
            class _SW(AB.SlidingWindowUCB):
                def __init__(self, n): super().__init__(n, window=w, c=c)
            s = _bandit_score(_SW, BANDIT_TUNE_SEEDS)
            rows.append({"algo": "SlidingWindowUCB", "epsilon": "", "alpha": "",
                         "window": w, "gamma": "", "score": round(s, 4)})

    for g in gammas:
        class _DT(AB.DiscountedThompson):
            def __init__(self, n): super().__init__(n, gamma=g)
        s = _bandit_score(_DT, BANDIT_TUNE_SEEDS)
        rows.append({"algo": "DiscountedThompson", "epsilon": "", "alpha": "",
                     "window": "", "gamma": g, "score": round(s, 4)})

    rows.sort(key=lambda r: r["score"], reverse=True)
    _write_csv(f"{OUT}/bandit_tuning.csv", rows)
    best = rows[0]
    print(f"  Best on tuning seeds: {best['algo']} -> {best['score']:.4f}")
    print(f"  Agent on official eval seeds: {H.run_bandit_eval(AB.Agent)['score']:.4f}")
    return rows


# ===================================================================== #
# 3. Bandit learning curves (cumulative reward over pulls, per seed)
# ===================================================================== #

def bandit_learning_curves():
    print("\n--- Phase 1 learning curves ---")
    agents = [
        ("Random",   BL.RandomBanditAgent),
        ("EpsGreedy (baseline)", BL.EpsilonGreedyBanditAgent),
        ("Agent",    AB.Agent),
    ]
    seed = H.BANDIT_EVAL_SEEDS[0]

    if not HAVE_PLT:
        print("  matplotlib not available — skipping figure")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    for label, cls in agents:
        H._pin_agent_randomness()
        agent = cls(n_arms=len(STRATEGIES))
        env = TradingBanditEnv(total_pulls=H.BANDIT_N_PULLS)
        env.reset(seed=seed)
        cumulative = []
        total = 0.0
        for _ in range(H.BANDIT_N_PULLS):
            arm = agent.select_arm()
            r = env.pull(arm)
            agent.update(arm, r)
            total += r
            cumulative.append(total)
        ax.plot(cumulative, label=label)

    for pb in PHASE_BOUNDARIES:
        ax.axvline(pb, color="gray", linestyle="--", linewidth=0.8)
    ax.text(10, ax.get_ylim()[0], "bull", fontsize=8, color="gray")
    ax.text(90, ax.get_ylim()[0], "choppy", fontsize=8, color="gray")
    ax.text(145, ax.get_ylim()[0], "bear", fontsize=8, color="gray")
    ax.set_xlabel("Pull")
    ax.set_ylabel("Cumulative reward")
    ax.set_title("Phase 1: Cumulative reward over pulls (seed 7)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/bandit_learning_curves.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {OUT}/bandit_learning_curves.png")


# ===================================================================== #
# 4. Bandit arm choice heatmap
# ===================================================================== #

def bandit_arm_choices():
    print("\n--- Phase 1 arm choices ---")
    if not HAVE_PLT:
        print("  matplotlib not available — skipping figure")
        return

    seed = H.BANDIT_EVAL_SEEDS[0]
    H._pin_agent_randomness()
    agent = AB.Agent(n_arms=len(STRATEGIES))
    env = TradingBanditEnv(total_pulls=H.BANDIT_N_PULLS)
    env.reset(seed=seed)
    arms_over_time = []
    for _ in range(H.BANDIT_N_PULLS):
        arm = agent.select_arm()
        env.pull(arm)
        agent.update(arm, env._rng.random())  # value not important here
        arms_over_time.append(arm)

    # Redo properly: track actual chosen arm
    H._pin_agent_randomness()
    agent = AB.Agent(n_arms=len(STRATEGIES))
    env = TradingBanditEnv(total_pulls=H.BANDIT_N_PULLS)
    env.reset(seed=seed)
    arms_over_time = []
    for _ in range(H.BANDIT_N_PULLS):
        arm = agent.select_arm()
        r = env.pull(arm)
        agent.update(arm, r)
        arms_over_time.append(arm)

    # Window-based counts: 20-pull windows
    window = 20
    n_windows = H.BANDIT_N_PULLS // window
    counts = np.zeros((len(STRATEGIES), n_windows))
    for i, arm in enumerate(arms_over_time):
        counts[arm, i // window] += 1

    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(counts, aspect="auto", cmap="Blues")
    ax.set_yticks(range(len(STRATEGIES)))
    ax.set_yticklabels(STRATEGIES)
    ax.set_xlabel("20-pull window")
    ax.set_title("Phase 1: Arm selection frequency over time (Agent, seed 7)")
    plt.colorbar(im, ax=ax, label="pulls in window")
    for pb_w in [pb // window for pb in PHASE_BOUNDARIES]:
        ax.axvline(pb_w - 0.5, color="red", linewidth=1.5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/bandit_arm_choices.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {OUT}/bandit_arm_choices.png")


# ===================================================================== #
# 5. MDP baseline scores
# ===================================================================== #

def mdp_baselines():
    print("\n--- Phase 2 baselines ---")
    rows = []
    for cls in [BL.RandomMDPAgent, BL.BuyAndHoldMDPAgent,
                BL.QLearningReferenceAgent, AM.Agent]:
        r = H.run_mdp_eval(cls)
        rows.append({"agent": cls.__name__,
                     "score": round(r["score"], 4),
                     "mean_return": round(r["mean_return"], 4),
                     "mean_max_drawdown": round(r["mean_max_drawdown"], 4)})
        print(f"  {cls.__name__:28s} score={r['score']:.4f}  "
              f"return={r['mean_return']:.4f}  dd={r['mean_max_drawdown']:.4f}")
    _write_csv(f"{OUT}/mdp_results.csv", rows)
    return rows


# ===================================================================== #
# 6. MDP hyperparameter sweep (on validation seeds)
# ===================================================================== #

def mdp_sweep(quick: bool = False):
    print("\n--- Phase 2 hyperparameter sweep ---")
    gammas = [0.95, 0.97, 0.99] if not quick else [0.95]
    eps_decays = [200, 250, 280] if not quick else [250]
    dd_lambdas = [0.3, 0.5, 0.7] if not quick else [0.3]
    train_seeds = list(range(H.MDP_N_TRAIN_EPISODES))
    val_seeds = list(range(200_000, 200_050))  # 50 is enough to rank configs

    rows = []
    for cls, cname in [(AM.QLearningAgent, "Q-learning"),
                       (AM.SarsaAgent, "SARSA"),
                       (AM.ExpectedSarsaAgent, "Expected SARSA")]:
        for g in gammas:
            for ep in eps_decays:
                for dd in dd_lambdas:
                    _g, _ep, _dd = g, ep, dd
                    class _A(cls):
                        def __init__(self, ns, na):
                            super().__init__(ns, na, gamma=_g,
                                eps_start=1.0, eps_end=0.02,
                                eps_decay_episodes=_ep,
                                alpha_min=0.02, alpha_power=0.6, dd_lambda=_dd)
                    r = _mdp_score_on_seeds(_A, train_seeds, val_seeds)
                    rows.append({"algo": cname, "gamma": g, "eps_decay": ep,
                                 "dd_lambda": dd, **{k: round(v, 4) for k, v in r.items()}})

    rows.sort(key=lambda r: r["score"], reverse=True)
    _write_csv(f"{OUT}/mdp_sweep.csv", rows)
    best = rows[0]
    print(f"  Best on val seeds: {best['algo']} g={best['gamma']} "
          f"ep={best['eps_decay']} dd={best['dd_lambda']} -> {best['score']:.4f}")
    return rows


# ===================================================================== #
# 7. MDP ablations: component contributions
# ===================================================================== #

def mdp_ablations():
    print("\n--- Phase 2 ablations ---")

    configs = [
        ("QL reference (baseline)", BL.QLearningReferenceAgent, {}),
    ]

    base_kw = dict(gamma=0.95, eps_start=1.0, eps_end=0.02,
                   eps_decay_episodes=250, alpha_min=0.02,
                   alpha_power=0.6, dd_lambda=0.3)

    ablation_configs = [
        ("QL + all improvements",   AM.QLearningAgent,    base_kw),
        ("QL - eps decay",           AM.QLearningAgent,    {**base_kw, "eps_start": 0.1, "eps_end": 0.1}),
        ("QL - adaptive alpha",      AM.QLearningAgent,    {**base_kw, "alpha": 0.1}),
        ("QL - dd shaping",          AM.QLearningAgent,    {**base_kw, "dd_lambda": 0.0}),
        ("SARSA + all improvements", AM.SarsaAgent,        base_kw),
        ("ExpSARSA + improvements",  AM.ExpectedSarsaAgent, base_kw),
    ]

    rows = []
    for label, cls, kw in ablation_configs:
        _kw = kw
        class _A(cls):
            def __init__(self, ns, na): super().__init__(ns, na, **_kw)
        r = H.run_mdp_eval(_A)
        rows.append({"config": label,
                     "score": round(r["score"], 4),
                     "mean_return": round(r["mean_return"], 4),
                     "mean_max_drawdown": round(r["mean_max_drawdown"], 4)})
        print(f"  {label:35s} score={r['score']:.4f}  "
              f"return={r['mean_return']:.4f}  dd={r['mean_max_drawdown']:.4f}")

    _write_csv(f"{OUT}/mdp_ablations.csv", rows)
    return rows


# ===================================================================== #
# 8. MDP learning curves (portfolio value over training episodes)
# ===================================================================== #

def mdp_learning_curves():
    print("\n--- Phase 2 learning curves ---")
    if not HAVE_PLT:
        print("  matplotlib not available — skipping figure")
        return

    classes = [
        ("Q-learning", AM.QLearningAgent),
        ("SARSA", AM.SarsaAgent),
        ("Expected SARSA", AM.ExpectedSarsaAgent),
    ]
    kw = dict(gamma=0.95, eps_start=1.0, eps_end=0.02, eps_decay_episodes=250,
              alpha_min=0.02, alpha_power=0.6, dd_lambda=0.3)
    n_train = H.MDP_N_TRAIN_EPISODES

    fig, ax = plt.subplots(figsize=(9, 4))
    for label, cls in classes:
        H._pin_agent_randomness()
        env = TradingEnv(episode_length=H.MDP_EPISODE_LENGTH)
        agent = cls(TradingEnv.N_STATES, TradingEnv.N_ACTIONS, **kw)
        ep_returns = []
        for ep in range(n_train):
            s = env.reset(seed=ep)
            agent.start_episode()
            done = False
            while not done:
                a = agent.act(s)
                ns, r, done, _ = env.step(a)
                agent.update(s, a, r, ns, done)
                s = ns
            ep_returns.append(env.portfolio_value - 1.0)
        # 10-episode rolling mean for readability
        smoothed = np.convolve(ep_returns, np.ones(10) / 10, mode="valid")
        ax.plot(smoothed, label=label)

    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Portfolio return (10-ep rolling mean)")
    ax.set_title("Phase 2: Learning curves (training seeds 0-299)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/mdp_learning_curves.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {OUT}/mdp_learning_curves.png")


# ===================================================================== #
# 9. MDP policy table
# ===================================================================== #

def mdp_policy_table():
    print("\n--- Phase 2 policy table ---")
    H._pin_agent_randomness()
    env = TradingEnv(episode_length=H.MDP_EPISODE_LENGTH)
    agent = AM.Agent(TradingEnv.N_STATES, TradingEnv.N_ACTIONS)
    for ep in range(H.MDP_N_TRAIN_EPISODES):
        s = env.reset(seed=ep)
        agent.start_episode()
        done = False
        while not done:
            a = agent.act(s)
            ns, r, done, _ = env.step(a)
            agent.update(s, a, r, ns, done)
            s = ns
    agent.set_eval_mode(True)
    policy = agent.greedy_policy()

    rows = []
    for m in range(5):
        for v in range(3):
            for p in range(2):
                state = m * 6 + v * 2 + p
                rows.append({
                    "state": state,
                    "momentum": MOMENTUM_LABELS[m],
                    "volatility": VOL_LABELS[v],
                    "position": "long" if p else "flat",
                    "greedy_action": ACTION_NAMES[policy[state]],
                })
    _write_csv(f"{OUT}/mdp_policy_table.csv", rows)

    # optional visualisation
    if HAVE_PLT:
        grid = policy.reshape(5, 6)  # (momentum, vol*2 + pos)
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=2, aspect="auto")
        ax.set_xticks(range(6))
        ax.set_xticklabels(["low-flat", "low-long", "med-flat", "med-long",
                            "high-flat", "high-long"], rotation=30, ha="right")
        ax.set_yticks(range(5))
        ax.set_yticklabels(MOMENTUM_LABELS)
        ax.set_xlabel("Volatility + Position")
        ax.set_ylabel("Momentum bucket")
        ax.set_title("Phase 2: Greedy policy (0=FLAT, 1=HOLD, 2=LONG)")
        for i in range(5):
            for j in range(6):
                ax.text(j, i, ACTION_NAMES[grid[i, j]],
                        ha="center", va="center", fontsize=8)
        plt.colorbar(im, ax=ax, ticks=[0, 1, 2], label="Action")
        fig.tight_layout()
        fig.savefig(f"{OUT}/mdp_policy_table.png", dpi=150)
        plt.close(fig)
        print(f"  Saved {OUT}/mdp_policy_table.png")

    print(f"  Saved {OUT}/mdp_policy_table.csv")
    return rows


# ===================================================================== #
# 10. MDP: train vs held-out comparison
# ===================================================================== #

def mdp_train_vs_heldout():
    print("\n--- Phase 2 train vs held-out ---")
    H._pin_agent_randomness()
    env = TradingEnv(episode_length=H.MDP_EPISODE_LENGTH)
    kw = dict(gamma=0.95, eps_start=1.0, eps_end=0.02, eps_decay_episodes=250,
              alpha_min=0.02, alpha_power=0.6, dd_lambda=0.3)
    agent = AM.QLearningAgent(TradingEnv.N_STATES, TradingEnv.N_ACTIONS, **kw)
    train_returns = []
    for ep in range(H.MDP_N_TRAIN_EPISODES):
        s = env.reset(seed=ep)
        agent.start_episode()
        done = False
        while not done:
            a = agent.act(s)
            ns, r, done, _ = env.step(a)
            agent.update(s, a, r, ns, done)
            s = ns
        train_returns.append(env.portfolio_value - 1.0)

    agent.set_eval_mode(True)
    eval_returns = []
    for ep in range(H.MDP_N_EVAL_EPISODES):
        s = env.reset(seed=H.MDP_EVAL_SEED_START + ep)
        done = False
        while not done:
            a = agent.act(s)
            ns, r, done, _ = env.step(a)
            s = ns
        eval_returns.append(env.portfolio_value - 1.0)

    print(f"  Mean train return: {np.mean(train_returns):.4f}")
    print(f"  Mean eval return:  {np.mean(eval_returns):.4f}")

    if HAVE_PLT:
        fig, ax = plt.subplots(figsize=(9, 4))
        smoothed_train = np.convolve(train_returns, np.ones(10)/10, mode="valid")
        ax.plot(smoothed_train, label="Training (10-ep rolling mean)", alpha=0.8)
        ax.axhline(np.mean(eval_returns), color="orange",
                   linestyle="--", label=f"Eval mean = {np.mean(eval_returns):.4f}")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xlabel("Training episode")
        ax.set_ylabel("Portfolio return")
        ax.set_title("Phase 2: Training learning curve vs held-out eval mean")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{OUT}/mdp_train_vs_heldout.png", dpi=150)
        plt.close(fig)
        print(f"  Saved {OUT}/mdp_train_vs_heldout.png")


# ===================================================================== #
# CSV / JSON utilities
# ===================================================================== #

def _write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def _write_json(path: str, data) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ===================================================================== #
# Main
# ===================================================================== #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--phase", choices=["bandit", "mdp"])
    args = parser.parse_args()

    t0 = time.time()

    if args.phase in (None, "bandit"):
        bandit_baselines()
        bandit_tuning(quick=args.quick)
        bandit_learning_curves()
        bandit_arm_choices()
        summary_bandit = H.run_bandit_eval(AB.Agent)
        _write_json(f"{OUT}/summary_bandit.json", summary_bandit)
        print(f"\nBandit final score: {summary_bandit['score']:.4f}")

    if args.phase in (None, "mdp"):
        mdp_baselines()
        if not args.quick:
            mdp_sweep()
        mdp_ablations()
        mdp_learning_curves()
        mdp_policy_table()
        mdp_train_vs_heldout()
        summary_mdp = H.run_mdp_eval(AM.Agent)
        _write_json(f"{OUT}/summary_mdp.json", summary_mdp)
        print(f"\nMDP final score: {summary_mdp['score']:.4f}")

    print(f"\nDone in {time.time() - t0:.1f}s — results in ./{OUT}/")


if __name__ == "__main__":
    main()
