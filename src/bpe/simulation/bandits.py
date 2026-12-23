"""Epsilon-greedy, UCB1, and Thompson Sampling multi-armed bandits."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Dict, List, Protocol, Sequence


class BanditPolicy(Protocol):
    """Protocol implemented by all bandit policies."""

    def select_arm(self) -> int:
        """Select the index of the next arm to pull."""
        ...

    def update(self, arm: int, reward: float) -> None:
        """Record an observed reward for ``arm``."""
        ...

    @property
    def estimated_means(self) -> List[float]:
        """Current empirical or posterior mean reward for each arm."""
        ...


@dataclass
class EpsilonGreedyBandit:
    """Epsilon-greedy bandit with optional exponential exploration decay."""

    n_arms: int
    epsilon: float = 0.10
    decay: float = 1.0
    min_epsilon: float = 0.01
    seed: int = 42
    _counts: List[int] = field(init=False, default_factory=list)
    _sums: List[float] = field(init=False, default_factory=list)
    _rng: random.Random = field(init=False)
    _step: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if self.n_arms <= 0:
            raise ValueError("n_arms must be positive")
        if not (0.0 <= self.epsilon <= 1.0) or not (0.0 <= self.min_epsilon <= 1.0):
            raise ValueError("epsilon values must lie in [0, 1]")
        if not (0.0 < self.decay <= 1.0):
            raise ValueError("decay must lie in (0, 1]")
        self._counts = [0] * self.n_arms
        self._sums = [0.0] * self.n_arms
        self._rng = random.Random(self.seed)

    @property
    def current_epsilon(self) -> float:
        return max(self.min_epsilon, self.epsilon * (self.decay ** self._step))

    @property
    def estimated_means(self) -> List[float]:
        return [(s / c) if c > 0 else 0.0 for s, c in zip(self._sums, self._counts)]

    def select_arm(self) -> int:
        if self._rng.random() < self.current_epsilon:
            return self._rng.randrange(self.n_arms)
        means = self.estimated_means
        max_val = max(means)
        best = [i for i, val in enumerate(means) if val == max_val]
        return self._rng.choice(best)

    def update(self, arm: int, reward: float) -> None:
        if not (0 <= arm < self.n_arms):
            raise IndexError("arm index out of range")
        self._counts[arm] += 1
        self._sums[arm] += float(reward)
        self._step += 1


@dataclass
class UCB1Bandit:
    """Upper Confidence Bound (UCB1) bandit for rewards bounded in [0, 1]."""

    n_arms: int
    exploration_coeff: float = math.sqrt(2.0)
    _counts: List[int] = field(init=False, default_factory=list)
    _sums: List[float] = field(init=False, default_factory=list)
    _total_pulls: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if self.n_arms <= 0:
            raise ValueError("n_arms must be positive")
        if self.exploration_coeff <= 0.0:
            raise ValueError("exploration_coeff must be positive")
        self._counts = [0] * self.n_arms
        self._sums = [0.0] * self.n_arms

    @property
    def estimated_means(self) -> List[float]:
        return [(s / c) if c > 0 else 0.0 for s, c in zip(self._sums, self._counts)]

    def ucb_scores(self) -> List[float]:
        scores: List[float] = []
        for s, c in zip(self._sums, self._counts):
            if c == 0:
                scores.append(math.inf)
            else:
                bonus = self.exploration_coeff * math.sqrt(math.log(max(1, self._total_pulls)) / c)
                scores.append((s / c) + bonus)
        return scores

    def select_arm(self) -> int:
        scores = self.ucb_scores()
        return max(range(self.n_arms), key=lambda idx: scores[idx])

    def update(self, arm: int, reward: float) -> None:
        if not (0 <= arm < self.n_arms):
            raise IndexError("arm index out of range")
        self._counts[arm] += 1
        self._sums[arm] += float(reward)
        self._total_pulls += 1


@dataclass
class ThompsonSamplingBandit:
    """Beta-Bernoulli Thompson Sampling bandit."""

    n_arms: int
    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    seed: int = 42
    _alphas: List[float] = field(init=False, default_factory=list)
    _betas: List[float] = field(init=False, default_factory=list)
    _counts: List[int] = field(init=False, default_factory=list)
    _rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        if self.n_arms <= 0:
            raise ValueError("n_arms must be positive")
        if self.prior_alpha <= 0.0 or self.prior_beta <= 0.0:
            raise ValueError("priors must be strictly positive")
        self._alphas = [self.prior_alpha] * self.n_arms
        self._betas = [self.prior_beta] * self.n_arms
        self._counts = [0] * self.n_arms
        self._rng = random.Random(self.seed)

    @property
    def estimated_means(self) -> List[float]:
        return [a / (a + b) for a, b in zip(self._alphas, self._betas)]

    def select_arm(self) -> int:
        draws = [self._rng.betavariate(a, b) for a, b in zip(self._alphas, self._betas)]
        return max(range(self.n_arms), key=lambda idx: draws[idx])

    def update(self, arm: int, reward: float) -> None:
        if not (0 <= arm < self.n_arms):
            raise IndexError("arm index out of range")
        r = max(0.0, min(1.0, float(reward)))
        self._alphas[arm] += r
        self._betas[arm] += 1.0 - r
        self._counts[arm] += 1


@dataclass(frozen=True)
class BanditSimulationResult:
    """Simulation output tracking pulls, rewards, and cumulative regret."""

    policy_name: str
    horizon: int
    total_reward: float
    cumulative_regret: float
    regret_curve: List[float]
    arm_pulls: List[int]
    estimated_means: List[float]
    best_arm_selected_share: float


def simulate_bernoulli_bandit(
    policy_name: str,
    policy: BanditPolicy,
    true_probs: Sequence[float],
    horizon: int,
    seed: int = 123,
) -> BanditSimulationResult:
    """Simulate a bandit policy against stationary Bernoulli reward probabilities."""
    if not true_probs or horizon <= 0:
        raise ValueError("true_probs must be non-empty and horizon must be positive")
    if any(not (0.0 <= p <= 1.0) for p in true_probs):
        raise ValueError("all true_probs must lie in [0, 1]")

    rng = random.Random(seed)
    optimal_prob = max(true_probs)
    best_arms = {i for i, p in enumerate(true_probs) if p == optimal_prob}

    pulls = [0] * len(true_probs)
    total_reward = 0.0
    cum_regret = 0.0
    regret_curve: List[float] = []
    best_count = 0

    for _ in range(horizon):
        arm = policy.select_arm()
        reward = 1.0 if rng.random() < true_probs[arm] else 0.0
        policy.update(arm, reward)
        pulls[arm] += 1
        total_reward += reward
        cum_regret += optimal_prob - true_probs[arm]
        regret_curve.append(cum_regret)
        if arm in best_arms:
            best_count += 1

    return BanditSimulationResult(
        policy_name=policy_name,
        horizon=horizon,
        total_reward=total_reward,
        cumulative_regret=cum_regret,
        regret_curve=regret_curve,
        arm_pulls=pulls,
        estimated_means=policy.estimated_means,
        best_arm_selected_share=best_count / horizon,
    )


def compare_bandit_policies(
    true_probs: Sequence[float],
    horizon: int = 2000,
    seed: int = 42,
) -> Dict[str, BanditSimulationResult]:
    """Benchmark Epsilon-Greedy, UCB1, and Thompson Sampling on the same bandit."""
    n = len(true_probs)
    policies: Dict[str, BanditPolicy] = {
        "epsilon_greedy": EpsilonGreedyBandit(n_arms=n, epsilon=0.10, decay=0.999, seed=seed),
        "ucb1": UCB1Bandit(n_arms=n),
        "thompson_sampling": ThompsonSamplingBandit(n_arms=n, seed=seed),
    }
    return {
        name: simulate_bernoulli_bandit(name, pol, true_probs, horizon=horizon, seed=seed + 1)
        for name, pol in policies.items()
    }
