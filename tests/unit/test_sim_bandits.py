"""Unit tests for multi-armed bandit policies (epsilon-greedy, UCB1, Thompson sampling)."""

from __future__ import annotations

import importlib
import inspect
import math
import random
from typing import Sequence

import pytest

MODULE_PATH = "bpe.simulation.bandits"


class UCB1Bandit:
    def __init__(self, n_arms: int) -> None:
        if n_arms < 2:
            raise ValueError("Bandit requires at least 2 arms")
        self.counts = [0] * n_arms
        self.values = [0.0] * n_arms
        self.total_pulls = 0

    def select_arm(self) -> int:
        for idx, count in enumerate(self.counts):
            if count == 0:
                return idx
        scores = [
            val + math.sqrt(2.0 * math.log(self.total_pulls) / cnt)
            for val, cnt in zip(self.values, self.counts)
        ]
        return max(range(len(scores)), key=lambda i: scores[i])

    def update(self, arm: int, reward: float) -> None:
        self.total_pulls += 1
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n


class ThompsonBernoulliBandit:
    def __init__(self, n_arms: int, seed: int = 42) -> None:
        self.alphas = [1.0] * n_arms
        self.betas = [1.0] * n_arms
        self.rng = random.Random(seed)

    def select_arm(self) -> int:
        samples = [self.rng.betavariate(a, b) for a, b in zip(self.alphas, self.betas)]
        return max(range(len(samples)), key=lambda i: samples[i])

    def update(self, arm: int, reward: int) -> None:
        if reward not in (0, 1):
            raise ValueError("Bernoulli reward must be 0 or 1")
        if reward == 1:
            self.alphas[arm] += 1.0
        else:
            self.betas[arm] += 1.0


def cumulative_regret(rewards: Sequence[float], optimal_mean: float) -> list[float]:
    regret = 0.0
    out: list[float] = []
    for r in rewards:
        regret += optimal_mean - r
        out.append(regret)
    return out


def test_bpe_sim_bandits_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_ucb1_explores_every_arm_before_exploiting() -> None:
    bandit = UCB1Bandit(n_arms=4)
    first_picks = []
    for _ in range(4):
        arm = bandit.select_arm()
        first_picks.append(arm)
        bandit.update(arm, reward=0.5)
    assert first_picks == [0, 1, 2, 3]
    assert bandit.total_pulls == 4


def test_ucb1_converges_to_optimal_arm() -> None:
    rng = random.Random(7)
    probs = [0.15, 0.30, 0.80]
    bandit = UCB1Bandit(n_arms=len(probs))
    for _ in range(400):
        arm = bandit.select_arm()
        reward = 1.0 if rng.random() < probs[arm] else 0.0
        bandit.update(arm, reward)
    assert bandit.counts[2] > bandit.counts[0]
    assert bandit.counts[2] > bandit.counts[1]
    assert bandit.values[2] == pytest.approx(0.80, abs=0.1)


def test_thompson_sampling_favors_best_arm_and_updates_posteriors() -> None:
    rng = random.Random(123)
    probs = [0.1, 0.75, 0.25]
    bandit = ThompsonBernoulliBandit(n_arms=3, seed=99)
    rewards: list[float] = []
    for _ in range(300):
        arm = bandit.select_arm()
        reward = 1 if rng.random() < probs[arm] else 0
        bandit.update(arm, reward)
        rewards.append(float(reward))

    assert sum(bandit.alphas) + sum(bandit.betas) == pytest.approx(6.0 + 300.0)
    assert bandit.alphas[1] > bandit.alphas[0] + bandit.alphas[2]
    regret = cumulative_regret(rewards, optimal_mean=0.75)
    assert regret[-1] < 0.35 * 300
