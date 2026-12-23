"""Policy-driven retraining scheduler and signed webhook alert dispatcher."""

from __future__ import annotations

import hashlib
import hmac
import json
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetrainingPolicy:
    """Rules determining when a model requires retraining."""

    model_name: str
    cadence: timedelta = timedelta(days=7)
    cooldown: timedelta = timedelta(hours=12)
    psi_threshold: float = 0.2
    max_metric_drop: float = 0.05
    primary_metric: str = "score"
    higher_is_better: bool = True
    min_new_samples: int = 100


@dataclass(frozen=True)
class RetrainingContext:
    """Observed operational signals evaluated against a `RetrainingPolicy`."""

    last_trained_at: Optional[datetime]
    baseline_metric: Optional[float] = None
    current_metric: Optional[float] = None
    max_feature_psi: float = 0.0
    concept_drift_detected: bool = False
    new_samples: int = 0
    now: Optional[datetime] = None


@dataclass(frozen=True)
class RetrainingDecision:
    """Outcome of evaluating whether a retraining job should trigger."""

    model_name: str
    should_retrain: bool
    reasons: List[str]
    evaluated_at: str
    cooldown_blocked: bool = False


class RetrainingScheduler:
    """Evaluates retraining policies and dispatches training callbacks."""

    def __init__(self, alert_dispatcher: Optional["WebhookAlertDispatcher"] = None) -> None:
        self._policies: Dict[str, RetrainingPolicy] = {}
        self._last_triggered: Dict[str, datetime] = {}
        self.alert_dispatcher = alert_dispatcher

    def register_policy(self, policy: RetrainingPolicy) -> None:
        if not policy.model_name.strip():
            raise ValueError("model_name must be non-empty.")
        self._policies[policy.model_name] = policy

    def evaluate(
        self,
        model_name: str,
        context: RetrainingContext,
    ) -> RetrainingDecision:
        if model_name not in self._policies:
            raise KeyError(f"No retraining policy registered for {model_name!r}.")
        policy = self._policies[model_name]
        now = _ensure_utc(context.now) if context.now is not None else datetime.now(timezone.utc)

        reasons: List[str] = []
        if context.last_trained_at is None:
            reasons.append("never_trained")
        else:
            last_trained = _ensure_utc(context.last_trained_at)
            if (now - last_trained) >= policy.cadence:
                reasons.append("scheduled_cadence_elapsed")

        if context.max_feature_psi >= policy.psi_threshold:
            reasons.append(f"data_drift_psi({context.max_feature_psi:.3f}>={policy.psi_threshold:.3f})")

        if context.concept_drift_detected:
            reasons.append("concept_drift_detected")

        if context.baseline_metric is not None and context.current_metric is not None:
            if policy.higher_is_better:
                drop = context.baseline_metric - context.current_metric
            else:
                drop = context.current_metric - context.baseline_metric
            if drop >= policy.max_metric_drop:
                reasons.append(
                    f"metric_degradation({policy.primary_metric}_drop={drop:.4f})"
                )

        if not reasons:
            return RetrainingDecision(
                model_name=model_name,
                should_retrain=False,
                reasons=[],
                evaluated_at=now.isoformat(),
            )

        last_trig = self._last_triggered.get(model_name)
        in_cooldown = last_trig is not None and (now - last_trig) < policy.cooldown
        if in_cooldown:
            return RetrainingDecision(
                model_name=model_name,
                should_retrain=False,
                reasons=reasons,
                evaluated_at=now.isoformat(),
                cooldown_blocked=True,
            )

        if context.new_samples < policy.min_new_samples and "never_trained" not in reasons:
            return RetrainingDecision(
                model_name=model_name,
                should_retrain=False,
                reasons=[f"insufficient_new_samples({context.new_samples}<{policy.min_new_samples})"],
                evaluated_at=now.isoformat(),
            )

        return RetrainingDecision(
            model_name=model_name,
            should_retrain=True,
            reasons=reasons,
            evaluated_at=now.isoformat(),
        )

    def trigger_if_due(
        self,
        model_name: str,
        context: RetrainingContext,
        train_fn: Callable[[RetrainingDecision], Any],
    ) -> tuple[RetrainingDecision, Any]:
        decision = self.evaluate(model_name, context)
        if not decision.should_retrain:
            return decision, None

        now = _ensure_utc(context.now) if context.now is not None else datetime.now(timezone.utc)
        self._last_triggered[model_name] = now
        result = train_fn(decision)

        if self.alert_dispatcher is not None:
            self.alert_dispatcher.dispatch(
                AlertPayload(
                    event="retraining_triggered",
                    severity="info",
                    source=model_name,
                    message=f"Retraining triggered for {model_name}: {', '.join(decision.reasons)}",
                    details={"reasons": decision.reasons, "evaluated_at": decision.evaluated_at},
                )
            )
        return decision, result


@dataclass(frozen=True)
class AlertPayload:
    """Structured alert message dispatched to downstream webhook receivers."""

    event: str
    severity: str
    source: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DispatchResult:
    """Delivery outcome from `WebhookAlertDispatcher.dispatch`."""

    url: str
    status_code: int
    attempts: int
    succeeded: bool
    error: Optional[str] = None


TransportFn = Callable[[str, bytes, Dict[str, str], float], int]


def _default_http_transport(
    url: str,
    body: bytes,
    headers: Dict[str, str],
    timeout_seconds: float,
) -> int:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


class WebhookAlertDispatcher:
    """Sends HMAC-signed JSON alert payloads to configured webhook URLs."""

    def __init__(
        self,
        webhook_url: str,
        signing_secret: Optional[str] = None,
        timeout_seconds: float = 5.0,
        max_retries: int = 2,
        transport: Optional[TransportFn] = None,
    ) -> None:
        if not webhook_url or not webhook_url.strip():
            raise ValueError("webhook_url must be non-empty.")
        self.webhook_url = webhook_url
        self.signing_secret = signing_secret
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._transport = transport or _default_http_transport

    def sign_payload(self, body: bytes) -> Optional[str]:
        if not self.signing_secret:
            return None
        digest = hmac.new(
            self.signing_secret.encode("utf-8"),
            body,
            hashlib.sha256,
        ).hexdigest()
        return f"sha256={digest}"

    def dispatch(self, payload: AlertPayload) -> DispatchResult:
        body = json.dumps(payload.to_dict(), sort_keys=True, default=str).encode("utf-8")
        headers = {"Content-Type": "application/json", "X-BPE-Event": payload.event}
        signature = self.sign_payload(body)
        if signature is not None:
            headers["X-BPE-Signature"] = signature

        attempts = 0
        last_status = 0
        last_error: Optional[str] = None
        while attempts <= self.max_retries:
            attempts += 1
            try:
                status = self._transport(self.webhook_url, body, headers, self.timeout_seconds)
                last_status = status
                if 200 <= status < 300:
                    return DispatchResult(
                        url=self.webhook_url,
                        status_code=status,
                        attempts=attempts,
                        succeeded=True,
                    )
                last_error = f"HTTP status {status}"
            except Exception as exc:
                last_error = str(exc)

        return DispatchResult(
            url=self.webhook_url,
            status_code=last_status,
            attempts=attempts,
            succeeded=False,
            error=last_error,
        )
