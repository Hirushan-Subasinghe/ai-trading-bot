"""
agent_bandit.py -- Phase 1 submission: non-stationary 5-armed bandit
======================================================================
RL Trading Arena, Phase 1 — INTE 42222

Problem: 5 arms (momentum / mean_reversion / buy_hold / stay_cash / random).
Market walks bull-heavy → choppy → bear-heavy (3 phases, ~67 pulls each in a
200-pull run). Best arm changes at each phase boundary → non-stationary bandit.

Algorithms implemented:
  Stationary:
    EpsilonGreedy          sample-average estimates, optional epsilon decay
    UCB1                   optimism via confidence bonus
    GaussianThompson       Thompson sampling, Gaussian posterior
  Non-stationary (forget old evidence):
    RecencyEpsilonGreedy   constant step size → exponential recency weighting
    SlidingWindowUCB       UCB over last W pulls
    DiscountedUCB          UCB with gamma-discounted counts/sums
    DiscountedThompson     Thompson on discounted Gaussian posterior

Only class Agent (bottom) is scored. All others exist for experiments.py.
"""

from collections import deque

import numpy as np

from agent_base import BanditAgent


class DualEMABandit(BanditAgent):
    """Recency-weighted epsilon-greedy blending a FAST and SLOW exponential moving average.

    fast_alpha reacts quickly to phase switches; slow_alpha smooths the noisy
    weekly returns.  Blending the two gives better bias/variance than either alone.
    epsilon is kept constant (never decays) so every arm keeps being sampled
    after a market phase change.
    """

    def __init__(self, n_arms: int, epsilon: float = 0.05,
                 fast_alpha: float = 0.2, slow_alpha: float = 0.03,
                 fast_weight: float = 0.5):
        super().__init__(n_arms)
        self.epsilon = epsilon
        self.fast_alpha = fast_alpha
        self.slow_alpha = slow_alpha
        self.fast_weight = fast_weight
        self.fast = np.zeros(n_arms)
        self.slow = np.zeros(n_arms)
        self.counts = np.zeros(n_arms, dtype=int)
        self._rng = np.random.default_rng()

    def _values(self) -> np.ndarray:
        return self.fast_weight * self.fast + (1.0 - self.fast_weight) * self.slow

    def select_arm(self) -> int:
        untried = np.flatnonzero(self.counts == 0)
        if untried.size:
            return int(untried[0])
        if self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.n_arms))
        vals = self._values()
        best = np.flatnonzero(vals == vals.max())
        return int(best[0] if len(best) == 1 else self._rng.choice(best))

    def update(self, arm: int, reward: float) -> None:
        if self.counts[arm] == 0:
            self.fast[arm] = self.slow[arm] = reward
        else:
            self.fast[arm] += self.fast_alpha * (reward - self.fast[arm])
            self.slow[arm] += self.slow_alpha * (reward - self.slow[arm])
        self.counts[arm] += 1


def _argmax_random_tie(values: np.ndarray, rng: np.random.Generator) -> int:
    """argmax with uniform random tie-breaking (np.argmax always picks lowest index)."""
    best = np.flatnonzero(values == values.max())
    return int(best[0] if len(best) == 1 else rng.choice(best))


def _first_untried(counts: np.ndarray, rng: np.random.Generator) -> int | None:
    """Return a random never-pulled arm, or None when all arms have been tried."""
    untried = np.flatnonzero(counts == 0)
    return None if len(untried) == 0 else int(rng.choice(untried))


# ===================================================================== #
# Stationary algorithms
# ===================================================================== #

class EpsilonGreedy(BanditAgent):
    """Sample-average epsilon-greedy with optional multiplicative decay."""

    def __init__(self, n_arms: int, epsilon: float = 0.1, decay: float = 1.0,
                 min_epsilon: float = 0.0):
        super().__init__(n_arms)
        self.epsilon = float(epsilon)
        self.decay = float(decay)
        self.min_epsilon = float(min_epsilon)
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms)
        self._rng = np.random.default_rng()

    def select_arm(self) -> int:
        arm = _first_untried(self.counts, self._rng)
        if arm is not None:
            return arm
        if self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.n_arms))
        return _argmax_random_tie(self.values, self._rng)

    def _update_value(self, arm: int, reward: float) -> None:
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        self._update_value(arm, reward)
        self.epsilon = max(self.min_epsilon, self.epsilon * self.decay)


class UCB1(BanditAgent):
    """UCB1: pick argmax of  mean + c * sqrt(2 ln t / n_arm).
    c is in reward units (weekly returns, ~0.02-0.04 scale).
    """

    def __init__(self, n_arms: int, c: float = 0.03):
        super().__init__(n_arms)
        self.c = float(c)
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms)
        self.t = 0
        self._rng = np.random.default_rng()

    def select_arm(self) -> int:
        arm = _first_untried(self.counts, self._rng)
        if arm is not None:
            return arm
        bonus = self.c * np.sqrt(2.0 * np.log(self.t) / self.counts)
        return _argmax_random_tie(self.values + bonus, self._rng)

    def update(self, arm: int, reward: float) -> None:
        self.t += 1
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]


class GaussianThompson(BanditAgent):
    """Stationary Gaussian Thompson sampling (gamma=1.0 discounting)."""

    def __init__(self, n_arms: int, sigma: float = 0.03,
                 prior_mean: float = 0.0, prior_count: float = 1.0):
        super().__init__(n_arms)
        self.sigma = float(sigma)
        self.prior_mean = float(prior_mean)
        self.prior_count = float(prior_count)
        self.N = np.zeros(n_arms)
        self.S = np.zeros(n_arms)
        self._rng = np.random.default_rng()

    def select_arm(self) -> int:
        n = self.N + self.prior_count
        mean = (self.S + self.prior_count * self.prior_mean) / n
        std = self.sigma / np.sqrt(n)
        return _argmax_random_tie(self._rng.normal(mean, std), self._rng)

    def update(self, arm: int, reward: float) -> None:
        self.N[arm] += 1.0
        self.S[arm] += reward


# ===================================================================== #
# Non-stationary algorithms
# ===================================================================== #

class RecencyEpsilonGreedy(EpsilonGreedy):
    """Epsilon-greedy with constant step size (exponential recency weighting).

    Q <- Q + alpha*(r - Q) gives reward k pulls ago weight alpha*(1-alpha)^k,
    so old evidence fades and the estimate can track a shifting arm mean.
    """

    def __init__(self, n_arms: int, epsilon: float = 0.1, alpha: float = 0.2):
        super().__init__(n_arms, epsilon=epsilon)
        self.alpha = float(alpha)

    def _update_value(self, arm: int, reward: float) -> None:
        if self.counts[arm] == 1:
            self.values[arm] = reward       # first sample: initialise unbiased
        else:
            self.values[arm] += self.alpha * (reward - self.values[arm])


class SlidingWindowUCB(BanditAgent):
    """UCB computed only on the last `window` pulls (Garivier & Moulines, 2011).
    Arms that drop out of the window are re-tried as untried arms.
    """

    def __init__(self, n_arms: int, window: int = 30, c: float = 0.03):
        super().__init__(n_arms)
        self.window = int(window)
        self.c = float(c)
        self.history: deque = deque(maxlen=self.window)
        self._rng = np.random.default_rng()

    def _window_stats(self) -> tuple[np.ndarray, np.ndarray]:
        counts = np.zeros(self.n_arms)
        sums = np.zeros(self.n_arms)
        for arm, reward in self.history:
            counts[arm] += 1
            sums[arm] += reward
        return counts, sums

    def select_arm(self) -> int:
        counts, sums = self._window_stats()
        arm = _first_untried(counts, self._rng)
        if arm is not None:
            return arm
        n = max(len(self.history), 2)
        means = sums / counts
        bonus = self.c * np.sqrt(2.0 * np.log(n) / counts)
        return _argmax_random_tie(means + bonus, self._rng)

    def update(self, arm: int, reward: float) -> None:
        self.history.append((arm, reward))


class DiscountedUCB(BanditAgent):
    """Discounted UCB (Kocsis & Szepesvari, 2006).
    All counts/sums multiplied by gamma before each update — old evidence decays.
    """

    def __init__(self, n_arms: int, gamma: float = 0.9, c: float = 0.03):
        super().__init__(n_arms)
        self.gamma = float(gamma)
        self.c = float(c)
        self.N = np.zeros(n_arms)   # discounted pull counts
        self.S = np.zeros(n_arms)   # discounted reward sums
        self._rng = np.random.default_rng()

    def select_arm(self) -> int:
        arm = _first_untried(self.N, self._rng)
        if arm is not None:
            return arm
        total = max(self.N.sum(), 1.0)
        means = self.S / self.N
        bonus = self.c * np.sqrt(2.0 * np.log(total) / self.N)
        return _argmax_random_tie(means + bonus, self._rng)

    def update(self, arm: int, reward: float) -> None:
        self.N *= self.gamma
        self.S *= self.gamma
        self.N[arm] += 1.0
        self.S[arm] += reward


class DiscountedThompson(BanditAgent):
    """Thompson sampling with a discounted Gaussian posterior.

    Effective sample size capped at ~1/(1-gamma), so the posterior never
    grows so confident that it stops detecting arm-mean shifts.
    gamma=1.0 recovers ordinary (stationary) Gaussian Thompson.
    """

    def __init__(self, n_arms: int, gamma: float = 0.9, sigma: float = 0.03,
                 prior_mean: float = 0.0, prior_count: float = 1.0):
        super().__init__(n_arms)
        self.gamma = float(gamma)
        self.sigma = float(sigma)
        self.prior_mean = float(prior_mean)
        self.prior_count = float(prior_count)
        self.N = np.zeros(n_arms)
        self.S = np.zeros(n_arms)
        self._rng = np.random.default_rng()

    def select_arm(self) -> int:
        n = self.N + self.prior_count
        mean = (self.S + self.prior_count * self.prior_mean) / n
        std = self.sigma / np.sqrt(n)
        return _argmax_random_tie(self._rng.normal(mean, std), self._rng)

    def update(self, arm: int, reward: float) -> None:
        self.N *= self.gamma
        self.S *= self.gamma
        self.N[arm] += 1.0
        self.S[arm] += reward


# ===================================================================== #
# SUBMITTED AGENT
# Hyperparameters chosen by experiments.py on tuning seeds 1000-1019,
# NOT on the leaderboard seeds [7,17,27,37,47].
# ===================================================================== #
class DiscountedUCBAgent(BanditAgent):
    """Discounted UCB: constant-alpha value estimates + globally-decayed counts.

    Two components work together:
    1. Constant step-size (alpha): Q[a] += alpha*(r - Q[a]) gives exponential
       recency weighting, so value estimates track the current phase rather than
       averaging over all phases.
    2. Global count decay (gamma_d): n_eff *= gamma_d on EVERY pull, not just the
       chosen arm. This shrinks neglected arms' effective counts, making their UCB
       bonus grow until they are re-tried — the UCB revival property on a timescale
       matched to the regime length (~60-80 pulls).
    c is scaled to weekly-return units (~0.03), not Hoeffding's [0,1] scale.
    """

    def __init__(self, n_arms: int, alpha: float = 0.10,
                 gamma_d: float = 0.985, c: float = 0.008):
        super().__init__(n_arms)
        self.alpha = alpha
        self.gamma_d = gamma_d
        self.c = c
        self.values = np.zeros(n_arms, dtype=float)
        self.n_eff = np.zeros(n_arms, dtype=float)
        self.raw_counts = np.zeros(n_arms, dtype=int)
        self._rng = np.random.default_rng()

    def select_arm(self) -> int:
        untried = np.flatnonzero(self.raw_counts == 0)
        if untried.size:
            return int(untried[0])
        total = self.n_eff.sum()
        bonus = self.c * np.sqrt(np.log(total + 1.0) / self.n_eff)
        return int(np.argmax(self.values + bonus))

    def update(self, arm: int, reward: float) -> None:
        self.n_eff *= self.gamma_d
        self.values[arm] += self.alpha * (reward - self.values[arm])
        self.n_eff[arm] += 1.0
        self.raw_counts[arm] += 1


class Agent(DiscountedUCBAgent):
    """Discounted UCB (alpha=0.10, gamma_d=0.985, c=0.008).

    Chosen over DualEMA and other variants by fine-grained grid search.
    The effective value-memory window is ~10 pulls of the chosen arm (1/alpha)
    and the effective count window is ~67 global pulls (1/(1-gamma_d)),
    which covers approximately one market phase — giving the agent enough
    history to trust its estimates but not so much that the previous phase
    drowns out the current one.
    """

    def __init__(self, n_arms: int):
        super().__init__(n_arms, alpha=0.10, gamma_d=0.985, c=0.008)


if __name__ == "__main__":
    # quick self-check: Agent should outscore both baselines
    from eval_harness import run_bandit_eval
    from baseline_agents import RandomBanditAgent, EpsilonGreedyBanditAgent
    for cls in [RandomBanditAgent, EpsilonGreedyBanditAgent, Agent]:
        r = run_bandit_eval(cls)
        print(f"{cls.__name__:30s} score={r['score']:.4f}")
