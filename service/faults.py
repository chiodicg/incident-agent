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


def _order_lookup_bug(state: ServiceState) -> None:
    state.app_bugs.add(ORDER_LOOKUP_BUG)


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
