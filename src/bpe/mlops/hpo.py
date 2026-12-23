"""Grid search, random search, and successive-halving hyperparameter tuning."""

from __future__ import annotations

import itertools
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence


@dataclass(frozen=True)
class ParamSpec:
    """Hyperparameter distribution specification for random sampling."""

    kind: str
    values: Sequence[Any] = field(default_factory=tuple)
    low: float = 0.0
    high: float = 1.0

    def sample(self, rng: random.Random) -> Any:
        if self.kind == "choice":
            return rng.choice(list(self.values))
        if self.kind == "uniform":
            return rng.uniform(self.low, self.high)
        if self.kind == "log_uniform":
            log_lo = math.log(self.low)
            log_hi = math.log(self.high)
            return math.exp(rng.uniform(log_lo, log_hi))
        if self.kind == "int_range":
            return rng.randint(int(self.low), int(self.high))
        raise ValueError(f"Unsupported ParamSpec kind: {self.kind!r}.")

    @classmethod
    def choice(cls, values: Sequence[Any]) -> "ParamSpec":
        if not values:
            raise ValueError("choice values must not be empty.")
        return cls(kind="choice", values=tuple(values))

    @classmethod
    def uniform(cls, low: float, high: float) -> "ParamSpec":
        if low > high:
            raise ValueError("low must be <= high.")
        return cls(kind="uniform", low=float(low), high=float(high))

    @classmethod
    def log_uniform(cls, low: float, high: float) -> "ParamSpec":
        if low <= 0.0 or low > high:
            raise ValueError("log_uniform requires 0 < low <= high.")
        return cls(kind="log_uniform", low=float(low), high=float(high))

    @classmethod
    def int_range(cls, low: int, high: int) -> "ParamSpec":
        if low > high:
            raise ValueError("low must be <= high.")
        return cls(kind="int_range", low=float(low), high=float(high))


@dataclass(frozen=True)
class TrialResult:
    """Outcome of a single hyperparameter evaluation trial."""

    trial_id: int
    params: Dict[str, Any]
    score: Optional[float]
    budget: float
    duration_seconds: float
    status: str = "ok"
    error: Optional[str] = None


@dataclass(frozen=True)
class SearchResult:
    """Aggregated HPO result containing best trial and full ranked history."""

    method: str
    direction: str
    best_params: Dict[str, Any]
    best_score: float
    trials: List[TrialResult]

    def leaderboard(self, top_k: int = 5) -> List[TrialResult]:
        valid = [t for t in self.trials if t.status == "ok" and t.score is not None]
        reverse = self.direction == "maximize"
        valid.sort(key=lambda t: float(t.score), reverse=reverse)
        return valid[:top_k]


def _pick_best(trials: Sequence[TrialResult], direction: str) -> TrialResult:
    valid = [t for t in trials if t.status == "ok" and t.score is not None]
    if not valid:
        raise RuntimeError("No hyperparameter trial succeeded.")
    if direction == "maximize":
        return max(valid, key=lambda t: float(t.score))
    return min(valid, key=lambda t: float(t.score))


def _run_trial(
    trial_id: int,
    params: Dict[str, Any],
    objective_fn: Callable[[Dict[str, Any]], float],
    budget: float = 1.0,
    ignore_errors: bool = False,
) -> TrialResult:
    start = time.perf_counter()
    try:
        score = float(objective_fn(dict(params)))
        elapsed = time.perf_counter() - start
        return TrialResult(
            trial_id=trial_id,
            params=dict(params),
            score=score,
            budget=budget,
            duration_seconds=elapsed,
            status="ok",
        )
    except Exception as exc:
        elapsed = time.perf_counter() - start
        if not ignore_errors:
            raise
        return TrialResult(
            trial_id=trial_id,
            params=dict(params),
            score=None,
            budget=budget,
            duration_seconds=elapsed,
            status="failed",
            error=str(exc),
        )


def grid_search(
    param_grid: Mapping[str, Sequence[Any]],
    objective_fn: Callable[[Dict[str, Any]], float],
    direction: str = "minimize",
    ignore_errors: bool = False,
) -> SearchResult:
    """Exhaustively evaluate all combinations in a parameter grid."""
    if direction not in ("minimize", "maximize"):
        raise ValueError("direction must be 'minimize' or 'maximize'.")
    if not param_grid:
        raise ValueError("param_grid must not be empty.")
    keys = list(param_grid.keys())
    value_lists = [list(param_grid[k]) for k in keys]
    if any(len(vals) == 0 for vals in value_lists):
        raise ValueError("All grid parameter lists must be non-empty.")

    trials: List[TrialResult] = []
    for idx, combo in enumerate(itertools.product(*value_lists)):
        params = dict(zip(keys, combo))
        trials.append(_run_trial(idx, params, objective_fn, budget=1.0, ignore_errors=ignore_errors))

    best = _pick_best(trials, direction)
    return SearchResult(
        method="grid_search",
        direction=direction,
        best_params=best.params,
        best_score=float(best.score),  # type: ignore[arg-type]
        trials=trials,
    )


def random_search(
    param_space: Mapping[str, ParamSpec],
    objective_fn: Callable[[Dict[str, Any]], float],
    n_trials: int = 20,
    direction: str = "minimize",
    seed: int = 42,
    ignore_errors: bool = False,
) -> SearchResult:
    """Sample hyperparameter configurations randomly from ParamSpec distributions."""
    if direction not in ("minimize", "maximize"):
        raise ValueError("direction must be 'minimize' or 'maximize'.")
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1.")
    if not param_space:
        raise ValueError("param_space must not be empty.")

    rng = random.Random(seed)
    trials: List[TrialResult] = []
    for idx in range(n_trials):
        params = {name: spec.sample(rng) for name, spec in param_space.items()}
        trials.append(_run_trial(idx, params, objective_fn, budget=1.0, ignore_errors=ignore_errors))

    best = _pick_best(trials, direction)
    return SearchResult(
        method="random_search",
        direction=direction,
        best_params=best.params,
        best_score=float(best.score),  # type: ignore[arg-type]
        trials=trials,
    )


def successive_halving(
    param_space: Mapping[str, ParamSpec],
    objective_fn: Callable[[Dict[str, Any], float], float],
    n_candidates: int = 16,
    min_budget: float = 0.125,
    max_budget: float = 1.0,
    eta: int = 2,
    direction: str = "minimize",
    seed: int = 42,
) -> SearchResult:
    """Multi-fidelity successive halving that promotes top 1/eta candidates per rung."""
    if direction not in ("minimize", "maximize"):
        raise ValueError("direction must be 'minimize' or 'maximize'.")
    if n_candidates < 1:
        raise ValueError("n_candidates must be >= 1.")
    if min_budget <= 0.0 or min_budget > max_budget:
        raise ValueError("Require 0 < min_budget <= max_budget.")
    if eta < 2:
        raise ValueError("eta must be >= 2.")

    rng = random.Random(seed)
    candidates: List[Dict[str, Any]] = [
        {name: spec.sample(rng) for name, spec in param_space.items()}
        for _ in range(n_candidates)
    ]

    all_trials: List[TrialResult] = []
    trial_counter = 0
    budget = min_budget
    last_rung: List[TrialResult] = []

    while candidates:
        rung_budget = min(budget, max_budget)
        rung_results: List[TrialResult] = []
        for params in candidates:
            trial = _run_trial(
                trial_counter,
                params,
                lambda p, b=rung_budget: objective_fn(p, b),
                budget=rung_budget,
            )
            trial_counter += 1
            rung_results.append(trial)
            all_trials.append(trial)

        last_rung = rung_results
        if rung_budget >= max_budget or len(candidates) <= 1:
            break

        reverse = direction == "maximize"
        rung_results.sort(key=lambda t: float(t.score), reverse=reverse)
        keep = max(1, len(rung_results) // eta)
        candidates = [t.params for t in rung_results[:keep]]
        budget = min(budget * eta, max_budget)

    best = _pick_best(last_rung, direction)
    return SearchResult(
        method="successive_halving",
        direction=direction,
        best_params=best.params,
        best_score=float(best.score),  # type: ignore[arg-type]
        trials=all_trials,
    )
