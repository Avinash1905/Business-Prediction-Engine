"""Champion/challenger traffic router for shadow mirroring and canary rollouts."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Optional


class RoutingMode(str, Enum):
    CHAMPION_ONLY = "champion_only"
    SHADOW = "shadow"
    CANARY = "canary"
    CHALLENGER_ONLY = "challenger_only"


@dataclass(frozen=True)
class ShadowComparison:
    """Recorded comparison between champion and challenger outputs."""

    request_id: str
    served_by: str
    champion_output: Any
    challenger_output: Any
    champion_latency_ms: float
    challenger_latency_ms: float
    abs_delta: Optional[float] = None
    challenger_error: Optional[str] = None


@dataclass(frozen=True)
class RouteDecision:
    """Result returned by `ShadowRouter.route` for a single prediction request."""

    request_id: str
    served_by: str
    output: Any
    mode: RoutingMode
    latency_ms: float
    shadowed: bool = False
    comparison: Optional[ShadowComparison] = None


PredictOneFn = Callable[[Any], Any]


def _bucket_fraction(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big")
    return value / float(2**64)


def _numeric_abs_delta(a: Any, b: Any) -> Optional[float]:
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        if isinstance(b, (int, float)) and not isinstance(b, bool):
            return abs(float(a) - float(b))
    return None


class ShadowRouter:
    """Routes live inference traffic between champion and challenger models."""

    def __init__(
        self,
        champion_name: str,
        champion_fn: PredictOneFn,
        challenger_name: Optional[str] = None,
        challenger_fn: Optional[PredictOneFn] = None,
        mode: RoutingMode = RoutingMode.CHAMPION_ONLY,
        canary_fraction: float = 0.0,
        max_comparisons: int = 1000,
    ) -> None:
        if not (0.0 <= canary_fraction <= 1.0):
            raise ValueError("canary_fraction must lie in [0.0, 1.0].")
        if mode != RoutingMode.CHAMPION_ONLY and challenger_fn is None:
            raise ValueError(f"Mode {mode.value!r} requires a challenger_fn.")
        self._lock = threading.RLock()
        self.champion_name = champion_name
        self.champion_fn = champion_fn
        self.challenger_name = challenger_name or "challenger"
        self.challenger_fn = challenger_fn
        self.mode = mode
        self.canary_fraction = canary_fraction
        self._comparisons: Deque[ShadowComparison] = deque(maxlen=max_comparisons)
        self._counts: Dict[str, int] = {"champion": 0, "challenger": 0, "challenger_errors": 0}

    def set_canary_fraction(self, fraction: float) -> None:
        if not (0.0 <= fraction <= 1.0):
            raise ValueError("canary_fraction must lie in [0.0, 1.0].")
        with self._lock:
            self.canary_fraction = fraction
            if fraction > 0.0 and self.challenger_fn is not None:
                self.mode = RoutingMode.CANARY

    def promote_challenger(self) -> None:
        """Swap challenger into the champion slot and reset routing to champion-only."""
        with self._lock:
            if self.challenger_fn is None:
                raise RuntimeError("No challenger configured to promote.")
            self.champion_name = self.challenger_name
            self.champion_fn = self.challenger_fn
            self.challenger_fn = None
            self.canary_fraction = 0.0
            self.mode = RoutingMode.CHAMPION_ONLY

    def _invoke(self, fn: PredictOneFn, payload: Any) -> tuple[Any, float]:
        start = time.perf_counter()
        result = fn(payload)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return result, elapsed_ms

    def route(self, request_id: str, payload: Any) -> RouteDecision:
        with self._lock:
            mode = self.mode
            champ_name = self.champion_name
            champ_fn = self.champion_fn
            chall_name = self.challenger_name
            chall_fn = self.challenger_fn
            canary_frac = self.canary_fraction

        if mode == RoutingMode.CHAMPION_ONLY or chall_fn is None:
            out, lat = self._invoke(champ_fn, payload)
            with self._lock:
                self._counts["champion"] += 1
            return RouteDecision(request_id, champ_name, out, mode, lat)

        if mode == RoutingMode.CHALLENGER_ONLY:
            out, lat = self._invoke(chall_fn, payload)
            with self._lock:
                self._counts["challenger"] += 1
            return RouteDecision(request_id, chall_name, out, mode, lat)

        if mode == RoutingMode.CANARY:
            use_challenger = _bucket_fraction(request_id) < canary_frac
            if use_challenger:
                try:
                    out, lat = self._invoke(chall_fn, payload)
                    with self._lock:
                        self._counts["challenger"] += 1
                    return RouteDecision(request_id, chall_name, out, mode, lat)
                except Exception:
                    # Automatic fallback to champion on canary failure.
                    out, lat = self._invoke(champ_fn, payload)
                    with self._lock:
                        self._counts["champion"] += 1
                        self._counts["challenger_errors"] += 1
                    return RouteDecision(request_id, champ_name, out, mode, lat)
            out, lat = self._invoke(champ_fn, payload)
            with self._lock:
                self._counts["champion"] += 1
            return RouteDecision(request_id, champ_name, out, mode, lat)

        # SHADOW mode: always serve champion, mirror request to challenger.
        champ_out, champ_lat = self._invoke(champ_fn, payload)
        chall_out: Any = None
        chall_lat = 0.0
        chall_err: Optional[str] = None
        try:
            chall_out, chall_lat = self._invoke(chall_fn, payload)
        except Exception as exc:
            chall_err = str(exc)

        comp = ShadowComparison(
            request_id=request_id,
            served_by=champ_name,
            champion_output=champ_out,
            challenger_output=chall_out,
            champion_latency_ms=champ_lat,
            challenger_latency_ms=chall_lat,
            abs_delta=None if chall_err else _numeric_abs_delta(champ_out, chall_out),
            challenger_error=chall_err,
        )
        with self._lock:
            self._counts["champion"] += 1
            if chall_err is not None:
                self._counts["challenger_errors"] += 1
            self._comparisons.append(comp)
        return RouteDecision(
            request_id=request_id,
            served_by=champ_name,
            output=champ_out,
            mode=mode,
            latency_ms=champ_lat,
            shadowed=True,
            comparison=comp,
        )

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            comps = list(self._comparisons)
            counts = dict(self._counts)
        deltas = [c.abs_delta for c in comps if c.abs_delta is not None]
        champ_lats = [c.champion_latency_ms for c in comps]
        chall_lats = [c.challenger_latency_ms for c in comps if c.challenger_error is None]
        exact_matches = sum(
            1 for c in comps if c.challenger_error is None and c.champion_output == c.challenger_output
        )
        return {
            "mode": self.mode.value,
            "champion": self.champion_name,
            "challenger": self.challenger_name if self.challenger_fn is not None else None,
            "canary_fraction": self.canary_fraction,
            "counts": counts,
            "n_shadow_comparisons": len(comps),
            "exact_match_rate": (exact_matches / len(comps)) if comps else None,
            "mean_abs_delta": (sum(deltas) / len(deltas)) if deltas else None,
            "max_abs_delta": max(deltas) if deltas else None,
            "mean_champion_latency_ms": (sum(champ_lats) / len(champ_lats)) if champ_lats else None,
            "mean_challenger_latency_ms": (sum(chall_lats) / len(chall_lats)) if chall_lats else None,
        }
