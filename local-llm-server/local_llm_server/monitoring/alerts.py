"""Absolute-threshold alerting (the primary alert signal).

A reading is compared with a configured limit. An episode logs one WARNING when
it starts, repeats only every ``repeat_s`` while it persists, and logs one INFO
when the reading has fallen back below ``limit * (1 - hysteresis)``. Statistical
(z-score) anomalies are kept separately as a secondary, informational signal.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

logger = logging.getLogger("telemetry")

#: Used for any limit config.yaml leaves out. 0 disables a check.
DEFAULT_THRESHOLDS: Dict[str, float] = {
    "vram_utilization": 0.98,
    "ram_utilization": 0.95,
    "gpu_temp_c": 85.0,
    "latency_p99_ms": 0.0,
}


def merge_thresholds(configured: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    """Defaults overlaid with the configured values; bad values are reported."""
    merged = dict(DEFAULT_THRESHOLDS)
    for key, raw in (configured or {}).items():
        if raw is None:
            merged[key] = 0.0
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            logger.warning(
                "monitoring.telemetry.thresholds.%s=%r is not a number — "
                "keeping %s", key, raw, merged.get(key, 0.0),
            )
            continue
        merged[key] = max(0.0, value)
    return merged


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (``q`` in 0..100); 0.0 for no data."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return float(ordered[min(rank, len(ordered)) - 1])


class ThresholdAlerter:
    """Episode-based alerting with hysteresis. Not thread-safe by design: it
    is driven from the single telemetry collection task."""

    def __init__(
        self,
        repeat_s: float = 900.0,
        hysteresis: float = 0.03,
        sink: Optional[Callable[[Dict[str, Any]], None]] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.repeat_s = max(0.0, float(repeat_s))
        self.hysteresis = min(0.5, max(0.0, float(hysteresis)))
        self._sink = sink
        self._clock = clock
        self._firing: Dict[str, float] = {}      # key -> last time it logged

    def active(self) -> List[str]:
        return sorted(self._firing)

    def check(
        self,
        key: str,
        value: float,
        limit: float,
        message: str,
        eligible: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Evaluate one reading. ``eligible=False`` (for example a hot but
        idle GPU) never starts an episode and ends a running one. Returns the
        alert when a WARNING was emitted."""
        if limit <= 0:
            self._firing.pop(key, None)
            return None
        now = self._clock()
        last = self._firing.get(key)
        if last is not None:
            if not eligible or value < limit * (1.0 - self.hysteresis):
                del self._firing[key]
                logger.info("Recovered: %s (now %.1f, limit %.1f)", key, value, limit)
                return None
            if value <= limit or not self.repeat_s or now - last < self.repeat_s:
                return None
        elif not eligible or value <= limit:
            return None
        self._firing[key] = now
        alert = {
            "metric": key,
            "value": round(float(value), 3),
            "limit": limit,
            "severity": "warning",
            "kind": "threshold",
            "timestamp": now,
        }
        logger.warning("%s", message)
        if self._sink:
            self._sink(alert)
        return alert
