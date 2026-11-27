"""In-process fake dependencies with switchable failure knobs.

Faults (service/faults.py) work by flipping these knobs. Calls charge *simulated* latency to
the current request instead of sleeping, so the service stays fast and deterministic.
"""

from __future__ import annotations

import random
import sqlite3
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

from service.telemetry import LogStore, MetricStore, add_latency

HealthStatus = Literal["ok", "degraded", "down"]


class DependencyError(Exception):
    """A dependency failed; surfaces to clients as a 503."""

    def __init__(self, component: str, message: str) -> None:
        super().__init__(f"{component}: {message}")
        self.component = component
        self.message = message


@dataclass(frozen=True)
class ComponentHealth:
    status: HealthStatus
    detail: str = ""


LOCK_LOG_AFTER_MS = 1000.0
LOCK_HOLDER_PID = 4121


class Database:
    def __init__(
        self, rng: random.Random, metrics: MetricStore, logs: LogStore, path: str = ":memory:"
    ) -> None:
        self._rng = rng
        self._metrics = metrics
        self._logs = logs
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS orders ("
            " id INTEGER PRIMARY KEY, item TEXT NOT NULL, amount REAL NOT NULL,"
            " status TEXT NOT NULL DEFAULT 'pending')"
        )
        # Fault knobs
        self.down = False
        self.extra_latency_ms = 0.0
        self.base_latency_ms = 4.0
        self.pool_size = 10
        self.lock_wait_ms: tuple[float, float] | None = None  # queries wait on a lock

    def _call(self) -> None:
        if self.down:
            raise DependencyError("db", "connection refused (orders-db:5432)")
        latency = self.base_latency_ms + self.extra_latency_ms + self._rng.uniform(0, 3)
        if self.lock_wait_ms:  # only drawn while the fault is active
            waited = self._rng.uniform(*self.lock_wait_ms)
            latency += waited
            if waited >= LOCK_LOG_AFTER_MS:  # like Postgres log_lock_waits
                self._logs.emit(
                    "WARNING",
                    f"db: query waited {waited:.0f}ms for a lock on relation orders "
                    f"(blocked by pid {LOCK_HOLDER_PID}: idle in transaction)",
                    component="db",
                )
        add_latency(latency)
        self._metrics.observe("db_query_ms", latency)
        self._checkout_connection()

    def _checkout_connection(self) -> None:
        """Simulated pool contention: requests beyond the pool size wait for a connection.

        Concurrent demand is 1-3 connections. With the default pool of 10 nobody waits; with
        a pool of 1 (bad_deploy_config) up to two requests queue, each wait costing about as
        long as the requests ahead of it hold their connection.
        """
        demand = self._rng.randint(1, 3)
        in_use = min(demand, self.pool_size)
        queued = demand - in_use
        wait = queued * self._rng.uniform(900, 1300) if queued else 0.0
        self._metrics.observe("db_pool_in_use", in_use)
        self._metrics.observe("db_pool_wait_ms", wait)
        if queued:
            add_latency(wait)
            self._logs.emit(
                "WARNING",
                f"db: waited {wait:.0f}ms for a pooled connection "
                f"({in_use}/{self.pool_size} in use, {queued} queued)",
                component="db",
            )

    def list_orders(self, limit: int = 20) -> list[dict[str, Any]]:
        self._call()
        rows = self._conn.execute("SELECT * FROM orders ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def get_order(self, order_id: int) -> dict[str, Any] | None:
        self._call()
        row = self._conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        return dict(row) if row else None

    def create_order(self, item: str, amount: float) -> dict[str, Any]:
        self._call()
        cur = self._conn.execute("INSERT INTO orders (item, amount) VALUES (?, ?)", (item, amount))
        self._conn.commit()
        return {"id": cur.lastrowid, "item": item, "amount": amount, "status": "pending"}

    def mark_paid(self, order_id: int) -> None:
        self._call()
        self._conn.execute("UPDATE orders SET status = 'paid' WHERE id = ?", (order_id,))
        self._conn.commit()

    def corrupt_amount(self, order_id: int, raw: str) -> None:
        """Write a malformed amount, as a bad import would (bad_data)."""
        self._conn.execute("UPDATE orders SET amount = ? WHERE id = ?", (raw, order_id))
        self._conn.commit()

    def health(self) -> ComponentHealth:
        """A shallow ping: it doesn't see lock contention (edge case 13)."""
        if self.down:
            return ComponentHealth("down", "connection refused (orders-db:5432)")
        return ComponentHealth("ok", f"pool_size={self.pool_size}")


class Cache:
    def __init__(self, metrics: MetricStore, logs: LogStore) -> None:
        self._metrics = metrics
        self._logs = logs
        self._data: dict[str, Any] = {}
        self._hits = 0
        self._lookups = 0
        self.down = False

    def get(self, key: str) -> Any | None:
        if self.down:  # the client fails open: callers fall back to the DB
            self._logs.emit(
                "WARNING",
                "cache: connection refused (cache:6379), falling back to DB",
                component="cache",
            )
            value = None
        else:
            value = self._data.get(key)
            add_latency(0.5)
        # One sample per lookup, so each bucket's mean is that minute's hit rate.
        self._metrics.observe("cache_hit_rate", 0.0 if value is None else 1.0)
        return value

    def set(self, key: str, value: Any) -> None:
        if not self.down:
            self._data[key] = value

    def invalidate(self, key: str) -> None:
        self._data.pop(key, None)

    def corrupt_amount(self, order_id: int, raw: str) -> None:
        """Write a malformed amount, as a bad import would (bad_data)."""
        self._conn.execute("UPDATE orders SET amount = ? WHERE id = ?", (raw, order_id))
        self._conn.commit()

    def health(self) -> ComponentHealth:
        """A shallow ping: it doesn't see lock contention (edge case 13)."""
        if self.down:
            return ComponentHealth("down", "connection refused (cache:6379)")
        return ComponentHealth("ok")


UPSTREAM_TIMEOUT_MS = 3000.0  # the payments client gives up after this long
SLOW_UPSTREAM_MS = 1000.0  # calls slower than this are logged as slow
UPSTREAM_REASONS = {
    401: "Unauthorized: API key expired",
    429: "Too Many Requests (retry after 30s)",
    503: "Service Unavailable",
}
RECENT_CALLS = 10  # health reports failures among the last N calls


class PaymentUpstream:
    """Third-party payment provider. Fault knobs: extra latency (with client timeouts), a
    forced status for every call, or a share of calls throttled with 429."""

    def __init__(self, rng: random.Random, metrics: MetricStore, logs: LogStore) -> None:
        self._rng = rng
        self._metrics = metrics
        self._logs = logs
        self.base_latency_ms = 80.0
        self._recent: deque[str | None] = deque(maxlen=RECENT_CALLS)  # None = success
        # Fault knobs
        self.slow_ms: tuple[float, float] | None = None  # extra latency range
        self.forced_status: int | None = None  # e.g. 401 for every call
        self.rate_limited_share = 0.0  # share of calls answered with 429

    def charge(self, order_id: int, amount: float) -> str:
        # Randomness beyond the base jitter is drawn only while a fault is active, so other
        # scenarios' telemetry is unchanged.
        latency = self.base_latency_ms + self._rng.uniform(0, 20)
        if self.slow_ms:
            latency += self._rng.uniform(*self.slow_ms)
        if latency > UPSTREAM_TIMEOUT_MS:
            self._finish(UPSTREAM_TIMEOUT_MS, "timeout")
            raise DependencyError(
                "payments", f"upstream timed out after {UPSTREAM_TIMEOUT_MS:.0f}ms"
            )
        status = self.forced_status or 200
        if status == 200 and self.rate_limited_share:
            status = 429 if self._rng.random() < self.rate_limited_share else 200
        self._finish(latency, status)
        if latency > SLOW_UPSTREAM_MS:
            self._logs.emit(
                "WARNING",
                f"payments: slow upstream call: POST /v1/charges took {latency:.0f}ms",
                component="payments",
            )
        if status != 200:
            reason = UPSTREAM_REASONS.get(status, "")
            raise DependencyError("payments", f"upstream returned HTTP {status} {reason}".strip())
        return f"ch_{order_id:06d}"

    def _finish(self, latency: float, status: int | str) -> None:
        add_latency(latency)
        self._metrics.observe("upstream_latency_ms", latency)
        self._metrics.observe_upstream(status)
        self._recent.append(None if status == 200 else str(status))

    def health(self) -> ComponentHealth:
        failures = [f for f in self._recent if f is not None]
        if not failures:
            return ComponentHealth("ok")
        last = self._recent[-1] or failures[-1]
        latest = "timed out" if last == "timeout" else f"HTTP {last}"
        return ComponentHealth(
            "degraded",
            f"{len(failures)} of the last {len(self._recent)} calls failed (latest: {latest})",
        )


GC_PRESSURE = 0.75  # share of the memory limit above which full GCs start (memory_leak)
SIDE_EFFECT_PROBABILITY = 0.3  # chance a request hits a GC pause or a blocked event loop


class Host:
    """The machine the service runs on: memory, CPU, disk."""

    def __init__(self, rng: random.Random, metrics: MetricStore, logs: LogStore) -> None:
        self._rng = rng
        self._metrics = metrics
        self._logs = logs
        self.memory_mb = 310.0
        self.memory_limit_mb = 1024.0
        self.cpu_pct = 18.0
        self.disk_used_pct = 61.0
        # Fault knobs
        self.leak_mb_per_request = 0.0
        self.hot_job: str | None = None  # a runaway background job pinning the CPU
        self.stalled_requests = 0  # the next N requests stall once (a one-off blip)

    def on_request(self) -> None:
        """Per-request effects of host faults. Uses no randomness unless a fault is active,
        so other scenarios' telemetry is unchanged."""
        if self.leak_mb_per_request:
            self.memory_mb += self.leak_mb_per_request
            pressure = self.memory_mb > GC_PRESSURE * self.memory_limit_mb
            if pressure and self._rng.random() < SIDE_EFFECT_PROBABILITY:
                pause = self._rng.uniform(150, 400)
                add_latency(pause)
                self._logs.emit(
                    "WARNING",
                    f"gc: full collection took {pause:.0f}ms, reclaimed "
                    f"{self._rng.uniform(1, 4):.1f}MB; heap {self.memory_mb:.0f}MB "
                    f"of {self.memory_limit_mb:.0f}MB",
                    component="app",
                )
        if self.stalled_requests:
            self.stalled_requests -= 1
            add_latency(self._rng.uniform(1200, 1600))
        if self.hot_job and self._rng.random() < SIDE_EFFECT_PROBABILITY:
            blocked = self._rng.uniform(200, 600)
            add_latency(blocked)
            self._logs.emit(
                "WARNING",
                f"event loop blocked for {blocked:.0f}ms (busy in job {self.hot_job})",
                component="app",
            )

    def sample(self) -> None:
        """Record host gauges; called once per handled request."""
        self._metrics.observe("memory_mb", self.memory_mb + self._rng.uniform(-5, 5))
        cpu = self.cpu_pct + self._rng.uniform(-4, 4)
        self._metrics.observe("cpu_pct", min(100.0, max(0.0, cpu)))

    def write_audit(self, record: dict[str, Any]) -> None:
        if self.disk_used_pct >= 100:
            raise DependencyError("disk", "No space left on device: /var/lib/app/audit.log")
        add_latency(1.0)

    def disk_health(self) -> ComponentHealth:
        if self.disk_used_pct >= 100:
            return ComponentHealth("down", "/var/lib/app 100% used")
        if self.disk_used_pct >= 90:
            return ComponentHealth("degraded", f"/var/lib/app {self.disk_used_pct:.0f}% used")
        return ComponentHealth("ok", f"/var/lib/app {self.disk_used_pct:.0f}% used")
