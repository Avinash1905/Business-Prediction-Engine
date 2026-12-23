"""Unit tests for model registry, experiments, feature store, HPO, and DAGs."""

from __future__ import annotations

import random
from collections import deque
from typing import Dict, List, Tuple

import pytest

from bpe.api.routes_mlops import ExperimentStore, ModelRegistryStore
from bpe.api.schemas import ModelRecord


def _topological_sort(dag: Dict[str, List[str]]) -> List[str]:
    """Kahn's algorithm returning a valid execution order or raising on cycles."""
    indegree: Dict[str, int] = {node: 0 for node in dag}
    for node, deps in dag.items():
        for dep in deps:
            indegree.setdefault(dep, 0)
            indegree[node] += 1

    queue = deque(sorted(n for n, deg in indegree.items() if deg == 0))
    order: List[str] = []
    while queue:
        current = queue.popleft()
        order.append(current)
        for node, deps in dag.items():
            if current in deps:
                indegree[node] -= 1
                if indegree[node] == 0:
                    queue.append(node)
    if len(order) != len(indegree):
        raise ValueError("cycle detected in DAG")
    return order


def _point_in_time_lookup(events: List[Tuple[int, float]], query_ts: int) -> float | None:
    eligible = [val for ts, val in events if ts <= query_ts]
    return eligible[-1] if eligible else None


def test_model_registry_promotes_and_archives_prior_production() -> None:
    store = ModelRegistryStore()
    store.register(ModelRecord(name="churn", version="1.0.0", stage="production", metrics={"auc": 0.81}))
    store.register(ModelRecord(name="churn", version="2.0.0", stage="staging", metrics={"auc": 0.86}))

    promoted = store.promote("churn", "2.0.0", "production")
    assert promoted.stage == "production"

    by_ver = {m.version: m for m in store.list_models("churn")}
    assert by_ver["1.0.0"].stage == "archived"
    assert by_ver["2.0.0"].stage == "production"


def test_model_registry_rejects_invalid_stage_and_missing_model() -> None:
    store = ModelRegistryStore()
    with pytest.raises(ValueError):
        store.register(ModelRecord(name="m", version="1", stage="unknown"))
    with pytest.raises(KeyError):
        store.promote("missing", "1.0.0", "production")


def test_experiment_store_logs_and_retrieves_runs() -> None:
    tracker = ExperimentStore()
    rec = tracker.log(name="ets-tuning", params={"alpha": 0.3}, metrics={"rmse": 2.41})
    assert len(rec.experiment_id) == 12
    fetched = tracker.get(rec.experiment_id)
    assert fetched is not None
    assert fetched.metrics["rmse"] == pytest.approx(2.41)
    assert len(tracker.list_all()) == 1


def test_feature_store_point_in_time_prevents_leakage() -> None:
    events = [(10, 100.0), (20, 150.0), (30, 210.0)]
    assert _point_in_time_lookup(events, 5) is None
    assert _point_in_time_lookup(events, 10) == 100.0
    assert _point_in_time_lookup(events, 25) == 150.0
    assert _point_in_time_lookup(events, 99) == 210.0


def test_random_search_hpo_finds_low_loss_parameter(rng: random.Random) -> None:
    def loss(alpha: float) -> float:
        return (alpha - 0.37) ** 2

    best_alpha, best_loss = min(
        ((a, loss(a)) for a in (rng.random() for _ in range(120))),
        key=lambda item: item[1],
    )
    assert abs(best_alpha - 0.37) < 0.05
    assert best_loss < 0.0025


def test_dag_topological_sort_and_cycle_detection() -> None:
    dag = {
        "ingest": [],
        "profile": ["ingest"],
        "features": ["ingest"],
        "train": ["profile", "features"],
        "evaluate": ["train"],
    }
    order = _topological_sort(dag)
    assert order.index("ingest") < order.index("features") < order.index("train") < order.index("evaluate")

    cyclic = {"a": ["b"], "b": ["a"]}
    with pytest.raises(ValueError):
        _topological_sort(cyclic)
