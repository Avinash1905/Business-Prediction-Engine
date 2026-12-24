"""Integration test for transitioning an A/B experiment into a bandit."""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ArmStats:
    """Observed trials and successes for an experiment arm."""

    name: str
    trials: int
    conversions: int

    @property
    def rate(self) -> float:
        return self.conversions / self.trials if self.trials > 0 else 0.0


@dataclass(frozen=True)
class AbEvaluation:
    """Two-proportion z-test evaluation summary."""

    control: str
    treatment: str
    lift: float
    z_score: float
    p_value: float
    significant: bool


def normal_cdf(z: float) -> float:
    """Standard normal CDF using error function."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def evaluate_ab_test(
    control: ArmStats,
    treatment: ArmStats,
    alpha: float = 0.05,
) -> AbEvaluation:
    """Run two-sided two-proportion z-test between control and treatment."""
    if control.trials <= 0 or treatment.trials <= 0:
        raise ValueError("Both arms must have positive trials")
    p1 = control.rate
    p2 = treatment.rate
    pooled = (control.conversions + treatment.conversions) / (control.trials + treatment.trials)
    se = math.sqrt(max(pooled * (1.0 - pooled) * (1.0 / control.trials + 1.0 / treatment.trials), 1e-12))
    z_score = (p2 - p1) / se
    p_value = 2.0 * (1.0 - normal_cdf(abs(z_score)))
    return AbEvaluation(
        control=control.name,
        treatment=treatment.name,
        lift=p2 - p1,
        z_score=round(z_score, 4),
        p_value=round(p_value, 6),
        significant=p_value < alpha,
    )


class ThompsonBandit:
    """Beta-Bernoulli Thompson Sampling bandit seeded from A/B outcomes."""

    def __init__(self, prior_stats: Dict[str, ArmStats], seed: int = 42) -> None:
        self._rng = random.Random(seed)
        self._alpha: Dict[str, float] = {}
        self._beta: Dict[str, float] = {}
        for name, stats in prior_stats.items():
            failures = max(stats.trials - stats.conversions, 0)
            self._alpha[name] = 1.0 + float(stats.conversions)
            self._beta[name] = 1.0 + float(failures)

    def select_arm(self) -> str:
        """Sample a conversion rate per arm and return the highest draw."""
        best_arm = ""
        best_sample = -1.0
        for name in sorted(self._alpha):
            draw = self._rng.betavariate(self._alpha[name], self._beta[name])
            if draw > best_sample:
                best_sample = draw
                best_arm = name
        return best_arm

    def update(self, arm: str, converted: bool) -> None:
        """Update posterior parameters for an arm observation."""
        if arm not in self._alpha:
            raise KeyError(f"Unknown arm: {arm}")
        if converted:
            self._alpha[arm] += 1.0
        else:
            self._beta[arm] += 1.0

    def posterior_means(self) -> Dict[str, float]:
        """Return posterior expected conversion rate per arm."""
        return {
            name: self._alpha[name] / (self._alpha[name] + self._beta[name])
            for name in sorted(self._alpha)
        }


def run_ab_to_bandit_handoff(
    control: ArmStats,
    treatment: ArmStats,
    true_rates: Dict[str, float],
    bandit_rounds: int = 500,
    seed: int = 7,
) -> Tuple[AbEvaluation, Dict[str, int], Dict[str, float]]:
    """Evaluate A/B phase, warm-start bandit, and simulate online allocation."""
    evaluation = evaluate_ab_test(control, treatment)
    bandit = ThompsonBandit({control.name: control, treatment.name: treatment}, seed=seed)
    sim_rng = random.Random(seed + 100)
    allocations: Dict[str, int] = {control.name: 0, treatment.name: 0}
    for _ in range(bandit_rounds):
        chosen = bandit.select_arm()
        allocations[chosen] += 1
        reward = sim_rng.random() < true_rates[chosen]
        bandit.update(chosen, reward)
    return evaluation, allocations, bandit.posterior_means()


class TestAbToBanditFlow(unittest.TestCase):
    """Integration tests covering warm-start handoff from A/B to bandit."""

    def test_significant_winner_receives_majority_bandit_traffic(self) -> None:
        ctrl = ArmStats("control", trials=1000, conversions=100)
        trt = ArmStats("treatment", trials=1000, conversions=155)
        eval_res, allocs, means = run_ab_to_bandit_handoff(
            ctrl,
            trt,
            true_rates={"control": 0.10, "treatment": 0.155},
            bandit_rounds=400,
            seed=11,
        )
        self.assertTrue(eval_res.significant)
        self.assertGreater(eval_res.lift, 0.04)
        self.assertGreater(allocs["treatment"], allocs["control"] * 3)
        self.assertGreater(means["treatment"], means["control"])

    def test_inconclusive_ab_keeps_exploring_both_arms(self) -> None:
        ctrl = ArmStats("control", trials=120, conversions=12)
        trt = ArmStats("treatment", trials=120, conversions=14)
        eval_res, allocs, _ = run_ab_to_bandit_handoff(
            ctrl,
            trt,
            true_rates={"control": 0.10, "treatment": 0.12},
            bandit_rounds=250,
            seed=23,
        )
        self.assertFalse(eval_res.significant)
        self.assertGreater(allocs["control"], 20)
        self.assertGreater(allocs["treatment"], 20)

    def test_unknown_arm_update_raises_key_error(self) -> None:
        bandit = ThompsonBandit({"a": ArmStats("a", 10, 2)})
        with self.assertRaises(KeyError):
            bandit.update("missing", True)


if __name__ == "__main__":
    unittest.main()
