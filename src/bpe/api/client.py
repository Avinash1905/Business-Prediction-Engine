"""Python SDK client for the Business Prediction Engine HTTP API."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    import httpx

    HTTPX_AVAILABLE = True
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]
    HTTPX_AVAILABLE = False


class BPEAPIError(RuntimeError):
    """Raised when the BPE API returns an HTTP error or unreachable response."""

    def __init__(self, message: str, status_code: Optional[int] = None, payload: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload


@dataclass(frozen=True)
class BPEClientConfig:
    """Connection and retry settings for ``BPEClient``."""

    base_url: str = "http://localhost:8000"
    api_prefix: str = "/api/v1"
    timeout_seconds: float = 15.0
    max_retries: int = 2
    api_key: Optional[str] = None
    backoff_seconds: float = 0.25


class BPEClient:
    """HTTP client supporting ``httpx`` when installed and stdlib ``urllib`` fallback."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: Optional[str] = None,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        config: Optional[BPEClientConfig] = None,
    ) -> None:
        self.config = config or BPEClientConfig(
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
        self._base = self.config.base_url.rstrip("/")
        self._prefix = "/" + self.config.api_prefix.strip("/")
        self._session: Any = None
        if HTTPX_AVAILABLE:
            self._session = httpx.Client(
                base_url=self._base,
                timeout=self.config.timeout_seconds,
                headers=self._build_headers(),
            )

    def _build_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.config.api_key:
            headers["X-API-Key"] = self.config.api_key
        return headers

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None

    def __enter__(self) -> "BPEClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def build_url(self, path: str, versioned: bool = True) -> str:
        clean_path = "/" + path.lstrip("/")
        if versioned:
            return f"{self._base}{self._prefix}{clean_path}"
        return f"{self._base}{clean_path}"

    def _request_urllib(
        self,
        method: str,
        url: str,
        body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._build_headers(),
            method=method.upper(),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise BPEAPIError(
                f"HTTP {exc.code} for {method} {url}: {detail}",
                status_code=exc.code,
                payload=detail,
            ) from exc
        except urllib.error.URLError as exc:
            raise BPEAPIError(f"Request failed for {url}: {exc.reason}") from exc

    def request(
        self,
        method: str,
        path: str,
        json_body: Optional[Dict[str, Any]] = None,
        versioned: bool = True,
    ) -> Any:
        url = self.build_url(path, versioned=versioned)
        last_error: Optional[Exception] = None
        attempts = max(1, self.config.max_retries + 1)

        for attempt in range(attempts):
            try:
                if self._session is not None:
                    rel_path = (
                        f"{self._prefix}/" + path.lstrip("/")
                        if versioned
                        else "/" + path.lstrip("/")
                    )
                    resp = self._session.request(method.upper(), rel_path, json=json_body)
                    if resp.status_code >= 400:
                        raise BPEAPIError(
                            f"HTTP {resp.status_code} for {method} {url}",
                            status_code=resp.status_code,
                            payload=resp.text,
                        )
                    return resp.json() if resp.content else {}
                return self._request_urllib(method, url, body=json_body)
            except BPEAPIError as exc:
                if exc.status_code is not None and exc.status_code < 500:
                    raise
                last_error = exc
            if attempt + 1 < attempts:
                time.sleep(self.config.backoff_seconds * (2**attempt))

        assert last_error is not None
        raise last_error

    def health(self) -> Dict[str, Any]:
        return self.request("GET", "/health", versioned=False)

    def profile_dataset(self, rows: List[Dict[str, Any]], dataset_name: str = "dataset") -> Dict[str, Any]:
        return self.request("POST", "/data/profile", {"dataset_name": dataset_name, "rows": rows})

    def forecast(
        self,
        series: List[float],
        horizon: int = 12,
        method: str = "ets",
        confidence_level: float = 0.95,
    ) -> Dict[str, Any]:
        return self.request(
            "POST",
            "/predict/forecast",
            {
                "series": series,
                "horizon": horizon,
                "method": method,
                "confidence_level": confidence_level,
            },
        )

    def simulate_scenario(
        self,
        base_revenue: float,
        growth_mean: float = 0.05,
        growth_std: float = 0.02,
        churn_rate: float = 0.03,
        periods: int = 12,
        simulations: int = 500,
    ) -> Dict[str, Any]:
        return self.request(
            "POST",
            "/predict/scenario",
            {
                "base_revenue": base_revenue,
                "growth_mean": growth_mean,
                "growth_std": growth_std,
                "churn_rate": churn_rate,
                "periods": periods,
                "simulations": simulations,
            },
        )

    def check_drift(
        self,
        feature_name: str,
        reference: List[float],
        current: List[float],
        psi_threshold: float = 0.2,
    ) -> Dict[str, Any]:
        return self.request(
            "POST",
            "/mlops/drift",
            {
                "feature_name": feature_name,
                "reference": reference,
                "current": current,
                "psi_threshold": psi_threshold,
            },
        )

    def list_models(self, name: Optional[str] = None) -> List[Dict[str, Any]]:
        path = f"/mlops/models?name={name}" if name else "/mlops/models"
        return self.request("GET", path)
