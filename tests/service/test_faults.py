"""Fault signature tests: each fault's decisive evidence is visible through the ops endpoints."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from service.main import create_app
from service.state import Settings

ADMIN = {"X-Admin-Token": "t"}


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(Settings(admin_token="t", seed=3))) as c:
        yield c


def traffic(client: TestClient, n: int = 10) -> None:
    client.post("/orders", json={"item": "seed", "amount": 5})
    for i in range(n):
        client.get("/orders")
        client.get(f"/orders/{i % 2 + 1}")


def test_fault_list_and_unknown_fault(client: TestClient) -> None:
    listing = client.get("/admin/faults", headers=ADMIN).json()
    assert "db_down" in listing["available"]
    assert listing["active"] == []
    assert client.post("/admin/faults/nope", headers=ADMIN).status_code == 404


def test_faults_require_admin_token(client: TestClient) -> None:
    assert client.post("/admin/faults/db_down").status_code == 401
    assert client.get("/admin/faults").status_code == 401


def test_reset_clears_faults(client: TestClient) -> None:
    client.post("/admin/faults/db_down", headers=ADMIN)
    client.post("/admin/reset", headers=ADMIN)

    assert client.get("/admin/faults", headers=ADMIN).json()["active"] == []
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/orders").status_code == 200


def test_db_down_signature(client: TestClient) -> None:
    traffic(client, 5)
    client.post("/admin/clock/advance", json={"seconds": 120}, headers=ADMIN)
    assert client.post("/admin/faults/db_down", headers=ADMIN).json()["active"] == ["db_down"]
    traffic(client, 5)

    health = client.get("/health")
    assert health.status_code == 503
    assert health.json()["components"]["db"]["status"] == "down"

    errors = client.get("/ops/logs", params={"level": "ERROR"}).json()["logs"]
    assert errors and all(e["component"] == "db" for e in errors)
    assert "connection refused" in errors[0]["msg"]

    error_rate = client.get("/metrics", params={"names": "error_rate"}).json()["metrics"]
    assert error_rate["error_rate"]["latest"] > 0.4


def metric(client: TestClient, name: str, window: int = 5) -> dict:
    params = {"names": name, "window_minutes": window}
    return client.get("/metrics", params=params).json()["metrics"][name]


def test_deploy_records_changed_config(client: TestClient) -> None:
    deploy = {
        "version": "v1.4.0",
        "ts": "2026-11-02T09:23:00Z",
        "author": "sam",
        "summary": "Move settings",
        "changed_config": {"DB_POOL_SIZE": "10 -> 1"},
    }
    client.post("/admin/deploys", json=deploy, headers=ADMIN)
    latest = client.get("/ops/deploys").json()["deploys"][0]
    assert latest["changed_config"] == {"DB_POOL_SIZE": "10 -> 1"}


def test_bad_deploy_config_pool_signature(client: TestClient) -> None:
    traffic(client, 10)
    assert metric(client, "db_pool_wait_ms")["max"] == 0  # a pool of 10 never queues
    client.post("/admin/clock/advance", json={"seconds": 600}, headers=ADMIN)
    client.post("/admin/faults/db_pool_size_1", headers=ADMIN)
    traffic(client, 10)

    assert metric(client, "db_pool_in_use")["max"] == 1  # pinned at the pool size
    assert metric(client, "db_pool_wait_ms")["max"] > 900
    assert metric(client, "p95_latency_ms")["latest"] > 2000
    assert metric(client, "db_query_ms")["max"] < 10  # the queries themselves are fast
    assert metric(client, "error_rate")["max"] == 0

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["components"]["db"]["detail"] == "pool_size=1"
    warnings = client.get("/ops/logs", params={"level": "WARNING"}).json()["logs"]
    assert warnings and all("for a pooled connection (1/1 in use" in w["msg"] for w in warnings)


def test_bad_deploy_code_fails_one_route_only(client: TestClient) -> None:
    client.post("/orders", json={"item": "a", "amount": 5})
    client.get("/orders/1")  # cached before the bad deploy: the bug still applies
    client.post("/admin/faults/order_lookup_bug", headers=ADMIN)

    assert client.get("/orders/1").status_code == 500
    assert client.get("/orders/9999").status_code == 404  # missing orders still 404
    assert client.get("/orders").status_code == 200
    assert client.post("/orders", json={"item": "b", "amount": 5}).status_code == 201
    assert client.post("/checkout", json={"order_id": 1}).status_code == 200
    assert client.get("/health").json()["status"] == "ok"

    errors = client.get("/ops/logs", params={"level": "ERROR"}).json()["logs"]
    assert {e["route"] for e in errors} == {"/orders/{order_id}"}
    assert "KeyError: 'discount_code'" in errors[0]["msg"]


def test_reset_clears_deploy_faults(client: TestClient) -> None:
    client.post("/admin/faults/db_pool_size_1", headers=ADMIN)
    client.post("/admin/faults/order_lookup_bug", headers=ADMIN)
    client.post("/admin/reset", headers=ADMIN)
    client.post("/orders", json={"item": "a", "amount": 5})
    assert client.get("/orders/1").status_code == 200
    assert client.get("/health").json()["components"]["db"]["detail"] == "pool_size=10"
