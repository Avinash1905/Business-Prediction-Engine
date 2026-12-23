"""M/M/1, M/M/c (Erlang-C), and Erlang-B queuing capacity planner."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List


@dataclass(frozen=True)
class QueueMetrics:
    """Steady-state performance metrics for an M/M/1 or M/M/c queue."""

    servers: int
    arrival_rate: float
    service_rate: float
    traffic_intensity: float
    utilization: float
    prob_zero: float
    prob_wait: float
    expected_queue_length: float
    expected_system_length: float
    expected_wait_queue: float
    expected_wait_system: float

    def prob_wait_exceeds(self, threshold_time: float) -> float:
        """Compute ``P(W_q > threshold_time)`` under Erlang-C."""
        if threshold_time < 0.0:
            raise ValueError("threshold_time must be non-negative")
        excess_rate = self.servers * self.service_rate - self.arrival_rate
        return self.prob_wait * math.exp(-excess_rate * threshold_time)

    def service_level_within(self, target_time: float) -> float:
        """Return probability that a caller waits at most ``target_time``."""
        return 1.0 - self.prob_wait_exceeds(target_time)


@dataclass(frozen=True)
class StaffingRecommendation:
    """Recommended server count satisfying utilization and SLA wait targets."""

    metrics: QueueMetrics
    target_max_wait: float
    target_service_level: float
    achieved_service_level: float
    idle_server_equiv: float


def mm1_metrics(arrival_rate: float, service_rate: float) -> QueueMetrics:
    """Compute exact steady-state metrics for a single-server M/M/1 queue."""
    if arrival_rate < 0.0 or service_rate <= 0.0:
        raise ValueError("arrival_rate must be >= 0 and service_rate > 0")
    if arrival_rate >= service_rate:
        raise ValueError("unstable queue: arrival_rate must be strictly less than service_rate")

    rho = arrival_rate / service_rate
    p0 = 1.0 - rho
    lq = (rho * rho) / (1.0 - rho)
    l_sys = rho / (1.0 - rho)
    wq = lq / arrival_rate if arrival_rate > 0.0 else 0.0
    w_sys = 1.0 / (service_rate - arrival_rate)

    return QueueMetrics(
        servers=1,
        arrival_rate=arrival_rate,
        service_rate=service_rate,
        traffic_intensity=rho,
        utilization=rho,
        prob_zero=p0,
        prob_wait=rho,
        expected_queue_length=lq,
        expected_system_length=l_sys,
        expected_wait_queue=wq,
        expected_wait_system=w_sys,
    )


def _erlang_terms(a: float, servers: int) -> tuple[float, float]:
    """Return ``(sum_{k=0}^{c-1} a^k / k!, a^c / c!)`` stably without overflow."""
    term = 1.0
    partial_sum = 1.0
    for k in range(1, servers):
        term *= a / k
        partial_sum += term
    last_term = term * (a / servers)
    return partial_sum, last_term


def erlang_c(arrival_rate: float, service_rate: float, servers: int) -> float:
    """Compute Erlang-C probability that an arriving customer must wait."""
    if servers <= 0:
        raise ValueError("servers must be positive")
    if arrival_rate < 0.0 or service_rate <= 0.0:
        raise ValueError("arrival_rate must be >= 0 and service_rate > 0")
    rho = arrival_rate / (servers * service_rate)
    if rho >= 1.0:
        raise ValueError("unstable queue: arrival_rate must be < servers * service_rate")
    if arrival_rate == 0.0:
        return 0.0

    a = arrival_rate / service_rate
    partial_sum, last_term = _erlang_terms(a, servers)
    tail = last_term / (1.0 - rho)
    return tail / (partial_sum + tail)


def erlang_b(traffic_erlangs: float, servers: int) -> float:
    """Compute Erlang-B blocking probability for an M/M/c/c loss system."""
    if traffic_erlangs < 0.0 or servers < 0:
        raise ValueError("traffic_erlangs and servers must be non-negative")
    b = 1.0
    for k in range(1, servers + 1):
        b = (traffic_erlangs * b) / (k + traffic_erlangs * b)
    return b


def mmc_metrics(arrival_rate: float, service_rate: float, servers: int) -> QueueMetrics:
    """Compute exact steady-state metrics for a multi-server M/M/c queue."""
    if servers <= 0:
        raise ValueError("servers must be positive")
    if servers == 1:
        return mm1_metrics(arrival_rate, service_rate)
    if arrival_rate < 0.0 or service_rate <= 0.0:
        raise ValueError("arrival_rate must be >= 0 and service_rate > 0")

    a = arrival_rate / service_rate
    rho = a / servers
    if rho >= 1.0:
        raise ValueError("unstable queue: arrival_rate must be < servers * service_rate")

    partial_sum, last_term = _erlang_terms(a, servers)
    tail = last_term / (1.0 - rho)
    p0 = 1.0 / (partial_sum + tail)
    p_wait = tail * p0

    lq = p_wait * (rho / (1.0 - rho))
    wq = lq / arrival_rate if arrival_rate > 0.0 else 0.0
    w_sys = wq + (1.0 / service_rate)
    l_sys = lq + a

    return QueueMetrics(
        servers=servers,
        arrival_rate=arrival_rate,
        service_rate=service_rate,
        traffic_intensity=a,
        utilization=rho,
        prob_zero=p0,
        prob_wait=p_wait,
        expected_queue_length=lq,
        expected_system_length=l_sys,
        expected_wait_queue=wq,
        expected_wait_system=w_sys,
    )


def plan_staffing_capacity(
    arrival_rate: float,
    service_rate: float,
    target_max_wait: float = 0.0,
    target_service_level: float = 0.80,
    max_utilization: float = 0.90,
    max_servers: int = 500,
) -> StaffingRecommendation:
    """Find the minimum server count meeting both SLA and utilization targets."""
    if not (0.0 < target_service_level < 1.0):
        raise ValueError("target_service_level must lie in (0, 1)")
    if not (0.0 < max_utilization < 1.0):
        raise ValueError("max_utilization must lie in (0, 1)")
    if arrival_rate == 0.0:
        m = mmc_metrics(0.0, service_rate, 1)
        return StaffingRecommendation(
            metrics=m,
            target_max_wait=target_max_wait,
            target_service_level=target_service_level,
            achieved_service_level=1.0,
            idle_server_equiv=1.0,
        )

    min_c = max(1, int(math.floor(arrival_rate / service_rate)) + 1)
    for c in range(min_c, max_servers + 1):
        metrics = mmc_metrics(arrival_rate, service_rate, c)
        if metrics.utilization > max_utilization:
            continue
        sl = metrics.service_level_within(target_max_wait)
        if sl >= target_service_level:
            return StaffingRecommendation(
                metrics=metrics,
                target_max_wait=target_max_wait,
                target_service_level=target_service_level,
                achieved_service_level=sl,
                idle_server_equiv=c - metrics.traffic_intensity,
            )

    raise ValueError(f"no feasible staffing found up to max_servers={max_servers}")


def capacity_curve(
    arrival_rate: float,
    service_rate: float,
    extra_servers: int = 6,
) -> List[QueueMetrics]:
    """Generate M/M/c metrics starting at minimum stable staffing up to ``+extra_servers``."""
    min_c = max(1, int(math.floor(arrival_rate / service_rate)) + 1)
    return [mmc_metrics(arrival_rate, service_rate, c) for c in range(min_c, min_c + extra_servers + 1)]
