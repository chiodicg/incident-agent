"""Fault registry: named, switchable failure modes for the service.

A fault only flips knobs on the fake dependencies; the symptoms (errors, latency, health) then
emerge from normal request handling. Clearing faults is done with /admin/reset.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from service.state import ServiceState


@dataclass(frozen=True)
class Fault:
    name: str
    description: str
    apply: Callable[[ServiceState], None]


def _db_down(state: ServiceState) -> None:
    state.db.down = True


def _db_pool_size_1(state: ServiceState) -> None:
    state.db.pool_size = 1


ORDER_LOOKUP_BUG = "order_lookup_keyerror"
LEAK_MB_PER_REQUEST = 2.4  # ~250 requests in the backfill: 310 MB -> ~900 MB of 1024
CACHE_DOWN_DB_EXTRA_MS = 1000.0  # every lookup now hits the DB, which slows under the load
HOT_JOB = "recompute_order_stats"
UPSTREAM_SLOW_MS = (1600.0, 3400.0)  # extra latency; roughly 1 call in 4 exceeds the timeout
RATE_LIMITED_SHARE = 0.5


def _order_lookup_bug(state: ServiceState) -> None:
    state.app_bugs.add(ORDER_LOOKUP_BUG)


def _memory_leak(state: ServiceState) -> None:
    state.host.leak_mb_per_request = LEAK_MB_PER_REQUEST


def _cache_down(state: ServiceState) -> None:
    state.cache.down = True
    state.db.extra_latency_ms = CACHE_DOWN_DB_EXTRA_MS


def _cpu_hot_loop(state: ServiceState) -> None:
    state.host.cpu_pct = 96.0
    state.host.hot_job = HOT_JOB
    state.logs.emit("INFO", f"scheduler: started job {HOT_JOB} (every 1m)", component="app")


def _payments_slow(state: ServiceState) -> None:
    state.payments.slow_ms = UPSTREAM_SLOW_MS


def _payments_key_expired(state: ServiceState) -> None:
    state.payments.forced_status = 401


def _payments_rate_limited(state: ServiceState) -> None:
    state.payments.rate_limited_share = RATE_LIMITED_SHARE


def _disk_full(state: ServiceState) -> None:
    state.host.disk_used_pct = 100.0


def _one_slow_request(state: ServiceState) -> None:
    state.host.stalled_requests = 1


FAULTS: dict[str, Fault] = {
    f.name: f
    for f in [
        Fault("db_down", "Orders database refuses connections.", _db_down),
        Fault(
            "db_pool_size_1",
            "DB connection pool shrunk to 1 (a bad config deploy): requests queue for it.",
            _db_pool_size_1,
        ),
        Fault(
            "order_lookup_bug",
            "Order details code reads a missing 'discount_code' key: GET /orders/{id} 500s.",
            _order_lookup_bug,
        ),
        Fault(
            "memory_leak",
            "Each request leaks ~2.4 MB that GC can't reclaim; GC pauses near the limit.",
            _memory_leak,
        ),
        Fault(
            "cache_down",
            "Cache refuses connections; lookups fall back to the DB, which slows (DB overload).",
            _cache_down,
        ),
        Fault(
            "cpu_hot_loop",
            "A runaway background job pins CPU at ~96% and blocks the event loop; no errors.",
            _cpu_hot_loop,
        ),
        Fault(
            "payments_slow",
            "Payment provider answers in 1.7-3.5 s; calls over 3 s time out (503).",
            _payments_slow,
        ),
        Fault(
            "payments_key_expired",
            "The payment provider API key expired: every charge gets 401 (checkout 503s).",
            _payments_key_expired,
        ),
        Fault(
            "payments_rate_limited",
            "The payment provider throttles about half of our charges with 429.",
            _payments_rate_limited,
        ),
        Fault(
            "disk_full",
            "The app volume is 100% used: audit-log writes fail, so POST routes 503.",
            _disk_full,
        ),
        Fault(
            "one_slow_request",
            "The next request stalls for 1.2-1.6 s once; nothing else is wrong (false alarm).",
            _one_slow_request,
        ),
    ]
}


class UnknownFaultError(KeyError):
    pass


def trigger(state: ServiceState, name: str) -> None:
    try:
        fault = FAULTS[name]
    except KeyError as exc:
        raise UnknownFaultError(name) from exc
    fault.apply(state)
    state.active_faults.add(name)
