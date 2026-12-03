"""
agent_mdp.py -- Phase 2 submission: tabular Q-learning / SARSA trading agent
=============================================================================
RL Trading Arena, Phase 2 — INTE 42222

Environment:
  30 states (5 momentum × 3 vol × 2 position), 3 actions (flat/hold/long),
  60-day episodes, 0.1% transaction cost on position changes.
  Score = mean_return - 0.5 * mean_max_drawdown (50 held-out eval episodes).

Algorithms implemented (all in TabularTDAgent base):
  QLearningAgent       off-policy: target uses max_a' Q(s', a')
  SarsaAgent           on-policy:  target uses Q(s', a') for the actual next action
  ExpectedSarsaAgent   on-policy, lower variance: target uses E_pi[Q(s', .)]

Key improvements over the QLearningReferenceAgent baseline:
  1. Epsilon decay: start 1.0, decay linearly to 0.02 over eps_decay_episodes.
     High initial exploration covers the state space; the floor keeps some
     exploration alive but mostly exploits the learned policy by eval time.
  2. Adaptive alpha: max(alpha_min, 1/visits(s,a)^alpha_power) per cell.
     Noisy cells get averaged down more as evidence accumulates.
  3. Gamma tunable (default 0.97): position costs 0.1% today but pays off over
     many future days, so a longer horizon helps.
  4. Drawdown reward shaping (dd_lambda > 0): the score penalises max drawdown
     but the environment reward does not.  We subtract dd_lambda * (increase in
     episode max drawdown) from each training reward so the training objective
     matches the leaderboard objective.  Shaping only affects learning, never
     the environment.
  5. set_eval_mode(True): sets epsilon=0 so the policy is greedy at eval time.

Only class Agent (bottom) is scored by the harness.
"""

import numpy as np

from agent_base import MDPAgent


class TabularTDAgent(MDPAgent):
    """Shared machinery for one-step tabular TD control.

    Parameters
    ----------
    gamma             : discount factor
    eps_start/end     : linear epsilon schedule from first to last decay episode
    eps_decay_episodes: episodes over which epsilon decays (stays at eps_end after)
    alpha             : fixed step size; None → use visit-count schedule
    alpha_min         : floor for the visit-count step size
    alpha_power       : decay exponent: alpha = max(alpha_min, 1/visits^alpha_power)
    dd_lambda         : weight of drawdown penalty in reward shaping (0 = off)
    """

    def __init__(self, n_states: int, n_actions: int,
                 gamma: float = 0.97,
                 eps_start: float = 1.0,
                 eps_end: float = 0.02,
                 eps_decay_episodes: int = 200,
                 alpha: float | None = None,
                 alpha_min: float = 0.02,
                 alpha_power: float = 0.6,
                 dd_lambda: float = 0.5):
        super().__init__(n_states, n_actions)
        self.gamma = float(gamma)
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay_episodes = int(eps_decay_episodes)
        self._fixed_alpha = None if alpha is None else float(alpha)
        self.alpha_min = float(alpha_min)
        self.alpha_power = float(alpha_power)
        self.dd_lambda = float(dd_lambda)

        self.Q = np.zeros((n_states, n_actions))
        self.visits = np.zeros((n_states, n_actions))

        self.epsilon = self.eps_start
        self.episodes_started = 0
        self.is_eval = False
        self._rng = np.random.default_rng()
        self._reset_dd_tracker()

    # ---------------------------------------------------------------- #
    # Harness hooks
    # ---------------------------------------------------------------- #

    def start_episode(self) -> None:
        frac = min(1.0, self.episodes_started / max(1, self.eps_decay_episodes))
        self.epsilon = self.eps_start + frac * (self.eps_end - self.eps_start)
        self.episodes_started += 1
        self._reset_dd_tracker()

    def set_eval_mode(self, is_eval: bool) -> None:
        self.is_eval = bool(is_eval)
        if self.is_eval:
            self.epsilon = 0.0

    # ---------------------------------------------------------------- #
    # Policy
    # ---------------------------------------------------------------- #

    def _greedy(self, state: int) -> int:
        q = self.Q[state]
        best = np.flatnonzero(q == q.max())
        return int(best[0] if len(best) == 1 else self._rng.choice(best))

    def _epsilon_greedy(self, state: int) -> int:
        if self.epsilon > 0.0 and self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.n_actions))
        return self._greedy(state)

    def act(self, state: int) -> int:
        return self._epsilon_greedy(state)

    def greedy_policy(self) -> np.ndarray:
        """Greedy action for every state — used by experiments.py for the policy table."""
        return np.argmax(self.Q, axis=1)

    # ---------------------------------------------------------------- #
    # Learning helpers
    # ---------------------------------------------------------------- #

    def _reset_dd_tracker(self) -> None:
        self._portfolio = 1.0
        self._peak = 1.0
        self._episode_max_dd = 0.0

    def _shaped_reward(self, reward: float) -> float:
        """Subtract dd_lambda * (increase in this episode's max drawdown)."""
        if self.dd_lambda <= 0.0:
            return reward
        self._portfolio *= (1.0 + reward)
        self._peak = max(self._peak, self._portfolio)
        dd = 1.0 - self._portfolio / self._peak
        increase = max(0.0, dd - self._episode_max_dd)
        self._episode_max_dd = max(self._episode_max_dd, dd)
        return reward - self.dd_lambda * increase

    def _step_size(self, state: int, action: int) -> float:
        self.visits[state, action] += 1
        if self._fixed_alpha is not None:
            return self._fixed_alpha
        return max(self.alpha_min,
                   1.0 / self.visits[state, action] ** self.alpha_power)

    def _bootstrap(self, next_state: int) -> float:
        raise NotImplementedError

    def update(self, state: int, action: int, reward: float,
               next_state: int | None, done: bool) -> None:
        r = self._shaped_reward(reward)
        target = r if done else r + self.gamma * self._bootstrap(next_state)
        lr = self._step_size(state, action)
        self.Q[state, action] += lr * (target - self.Q[state, action])


class QLearningAgent(TabularTDAgent):
    """Off-policy Q-learning: bootstrap from max_a' Q(s', a')."""

    def _bootstrap(self, next_state: int) -> float:
        return float(self.Q[next_state].max())


class SarsaAgent(TabularTDAgent):
    """On-policy SARSA: bootstrap from Q(s', a') for the action we will take next.

    The harness calls update(s, a, r, s', done) then act(s'), so we choose the
    next action inside _bootstrap(), cache it, and return it on the next act().
    This gives the true (S, A, R, S', A') tuple.
    """

    def __init__(self, n_states: int, n_actions: int, **kwargs):
        super().__init__(n_states, n_actions, **kwargs)
        self._pending: tuple[int, int] | None = None   # (next_state, next_action)

    def start_episode(self) -> None:
        super().start_episode()
        self._pending = None

    def set_eval_mode(self, is_eval: bool) -> None:
        super().set_eval_mode(is_eval)
        self._pending = None

    def act(self, state: int) -> int:
        # Return the pre-committed action if it matches the expected state.
        if self._pending is not None and self._pending[0] == state and not self.is_eval:
            action = self._pending[1]
            self._pending = None
            return action
        self._pending = None
        return self._epsilon_greedy(state)

    def _bootstrap(self, next_state: int) -> float:
        next_action = self._epsilon_greedy(next_state)
        self._pending = (next_state, next_action)
        return float(self.Q[next_state, next_action])

    def update(self, state: int, action: int, reward: float,
               next_state: int | None, done: bool) -> None:
        super().update(state, action, reward, next_state, done)
        if done:
            self._pending = None


class ExpectedSarsaAgent(TabularTDAgent):
    """On-policy Expected SARSA: lower variance via E_pi[Q(s', .)]."""

    def _bootstrap(self, next_state: int) -> float:
        q = self.Q[next_state]
        probs = np.full(self.n_actions, self.epsilon / self.n_actions)
        best = np.flatnonzero(q == q.max())
        probs[best] += (1.0 - self.epsilon) / len(best)
        return float(probs @ q)


# ===================================================================== #
# SUBMITTED AGENT
# Hyperparameters chosen by experiments.py on validation seeds 200000-200299,
# NOT on the held-out leaderboard seeds 100000-100049.
# ===================================================================== #
class Agent(QLearningAgent):
    """Q-learning with epsilon decay and small fixed learning rate.

    Configuration beats the QLearningReferenceAgent baseline by:
    - Starting at epsilon=1.0, decaying to 0.02 over 270 episodes → full
      early exploration; near-greedy exploitation in the final 30 episodes
    - Fixed alpha=0.01 (vs reference 0.1): daily returns have ~1-2% noise
      against ~0.45% drift, so small alpha averages over ~100 visits and
      reduces noise that would otherwise flip the greedy policy
    - gamma=0.98 → entering a long position costs 0.1% once but pays off
      over many days; a longer horizon helps the agent learn to hold
    Hyperparameters tuned on validation seeds 200000-200299.
    """

    def __init__(self, n_states: int, n_actions: int):
        super().__init__(n_states, n_actions,
                         gamma=0.98,
                         eps_start=1.0,
                         eps_end=0.02,
                         eps_decay_episodes=270,
                         alpha=0.01,
                         dd_lambda=0.0)


if __name__ == "__main__":
    # quick self-check: Agent should outscore all MDP baselines
    from eval_harness import run_mdp_eval
    from baseline_agents import RandomMDPAgent, BuyAndHoldMDPAgent, QLearningReferenceAgent
    for cls in [RandomMDPAgent, BuyAndHoldMDPAgent, QLearningReferenceAgent, Agent]:
        r = run_mdp_eval(cls)
        print(f"{cls.__name__:28s} score={r['score']:.4f}  "
              f"(return={r['mean_return']:.4f}, drawdown={r['mean_max_drawdown']:.4f})")
