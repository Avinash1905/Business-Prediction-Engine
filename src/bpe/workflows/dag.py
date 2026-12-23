"""DAG pipeline runner with cycle detection and task dependency state machine."""

from __future__ import annotations

import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Set


class TaskState(str, Enum):
    """Lifecycle states for a DAG task execution."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    UPSTREAM_FAILED = "upstream_failed"


class DAGCycleError(ValueError):
    """Raised when a pipeline dependency graph contains a cycle."""


TaskCallable = Callable[[Dict[str, Any]], Any]


@dataclass(frozen=True)
class TaskNode:
    """Definition of a single task node in a workflow DAG."""

    task_id: str
    fn: TaskCallable
    depends_on: tuple[str, ...] = ()
    retries: int = 0
    trigger_rule: str = "all_success"  # 'all_success' | 'all_done' | 'one_success'

    def __post_init__(self) -> None:
        if not self.task_id or not self.task_id.strip():
            raise ValueError("task_id must be non-empty.")
        if self.retries < 0:
            raise ValueError("retries must be >= 0.")
        if self.trigger_rule not in ("all_success", "all_done", "one_success"):
            raise ValueError(f"Unsupported trigger_rule: {self.trigger_rule!r}.")


@dataclass(frozen=True)
class TaskExecution:
    """Outcome and timing metadata for a single executed task node."""

    task_id: str
    state: TaskState
    attempts: int
    duration_ms: float
    output: Any = None
    error: Optional[str] = None


@dataclass
class DAGRunResult:
    """Aggregate result returned by `DAGPipeline.run`."""

    run_id: str
    dag_id: str
    status: str
    started_at: str
    finished_at: str
    total_duration_ms: float
    execution_order: List[str]
    tasks: Dict[str, TaskExecution] = field(default_factory=dict)

    @property
    def outputs(self) -> Dict[str, Any]:
        return {
            tid: ex.output
            for tid, ex in self.tasks.items()
            if ex.state == TaskState.SUCCEEDED
        }

    def succeeded(self) -> bool:
        return self.status == "succeeded"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DAGPipeline:
    """Executes dependent ML pipeline tasks in validated topological order."""

    def __init__(self, dag_id: str) -> None:
        if not dag_id or not dag_id.strip():
            raise ValueError("dag_id must be non-empty.")
        self.dag_id = dag_id
        self._nodes: Dict[str, TaskNode] = {}

    def add_task(
        self,
        task_id: str,
        fn: TaskCallable,
        depends_on: Optional[Sequence[str]] = None,
        retries: int = 0,
        trigger_rule: str = "all_success",
    ) -> TaskNode:
        if task_id in self._nodes:
            raise ValueError(f"Task {task_id!r} already exists in DAG {self.dag_id!r}.")
        node = TaskNode(
            task_id=task_id,
            fn=fn,
            depends_on=tuple(depends_on or ()),
            retries=retries,
            trigger_rule=trigger_rule,
        )
        self._nodes[task_id] = node
        return node

    def _validate_references(self) -> None:
        for node in self._nodes.values():
            for dep in node.depends_on:
                if dep not in self._nodes:
                    raise KeyError(f"Task {node.task_id!r} depends on unknown task {dep!r}.")
                if dep == node.task_id:
                    raise DAGCycleError(f"Task {node.task_id!r} cannot depend on itself.")

    def topological_order(self) -> List[str]:
        """Compute deterministic topological ordering via Kahn's algorithm."""
        self._validate_references()
        in_degree: Dict[str, int] = {tid: 0 for tid in self._nodes}
        children: Dict[str, List[str]] = {tid: [] for tid in self._nodes}

        for node in self._nodes.values():
            for dep in set(node.depends_on):
                children[dep].append(node.task_id)
                in_degree[node.task_id] += 1

        queue: deque[str] = deque(sorted(tid for tid, deg in in_degree.items() if deg == 0))
        order: List[str] = []

        while queue:
            curr = queue.popleft()
            order.append(curr)
            for nxt in sorted(children[curr]):
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if len(order) != len(self._nodes):
            remaining = sorted(set(self._nodes) - set(order))
            raise DAGCycleError(f"Cycle detected involving tasks: {remaining}.")
        return order

    def upstream_of(self, task_id: str) -> Set[str]:
        if task_id not in self._nodes:
            raise KeyError(f"Unknown task {task_id!r}.")
        visited: Set[str] = set()
        stack = list(self._nodes[task_id].depends_on)
        while stack:
            curr = stack.pop()
            if curr not in visited:
                visited.add(curr)
                stack.extend(self._nodes[curr].depends_on)
        return visited

    def _should_run(self, node: TaskNode, executions: Dict[str, TaskExecution]) -> Optional[TaskState]:
        if not node.depends_on:
            return None
        states = [executions[dep].state for dep in node.depends_on]
        if node.trigger_rule == "all_success":
            if all(s == TaskState.SUCCEEDED for s in states):
                return None
            return TaskState.UPSTREAM_FAILED
        if node.trigger_rule == "all_done":
            return None
        if node.trigger_rule == "one_success":
            if any(s == TaskState.SUCCEEDED for s in states):
                return None
            return TaskState.SKIPPED
        return TaskState.SKIPPED

    def run(
        self,
        initial_context: Optional[Dict[str, Any]] = None,
    ) -> DAGRunResult:
        order = self.topological_order()
        run_id = f"dagrun-{uuid.uuid4().hex[:12]}"
        started_at = _utc_now_iso()
        run_start = time.perf_counter()

        context: Dict[str, Any] = dict(initial_context or {})
        executions: Dict[str, TaskExecution] = {}

        for task_id in order:
            node = self._nodes[task_id]
            skip_state = self._should_run(node, executions)
            if skip_state is not None:
                executions[task_id] = TaskExecution(
                    task_id=task_id,
                    state=skip_state,
                    attempts=0,
                    duration_ms=0.0,
                )
                continue

            t_start = time.perf_counter()
            attempts = 0
            last_error: Optional[str] = None
            output: Any = None
            succeeded = False

            while attempts <= node.retries:
                attempts += 1
                try:
                    output = node.fn(context)
                    succeeded = True
                    last_error = None
                    break
                except Exception as exc:
                    last_error = str(exc)

            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            if succeeded:
                context[task_id] = output
                executions[task_id] = TaskExecution(
                    task_id=task_id,
                    state=TaskState.SUCCEEDED,
                    attempts=attempts,
                    duration_ms=elapsed_ms,
                    output=output,
                )
            else:
                executions[task_id] = TaskExecution(
                    task_id=task_id,
                    state=TaskState.FAILED,
                    attempts=attempts,
                    duration_ms=elapsed_ms,
                    error=last_error,
                )

        total_ms = (time.perf_counter() - run_start) * 1000.0
        any_failed = any(
            ex.state in (TaskState.FAILED, TaskState.UPSTREAM_FAILED)
            for ex in executions.values()
        )
        return DAGRunResult(
            run_id=run_id,
            dag_id=self.dag_id,
            status="failed" if any_failed else "succeeded",
            started_at=started_at,
            finished_at=_utc_now_iso(),
            total_duration_ms=total_ms,
            execution_order=order,
            tasks=executions,
        )
