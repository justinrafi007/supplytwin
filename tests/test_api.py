import os
import importlib
from fastapi.testclient import TestClient


def test_api(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/api.db")
    monkeypatch.setenv("API_KEY", "test-key")
    import supplytwin.config as cfg
    importlib.reload(cfg)
    import supplytwin.db, supplytwin.engine
    importlib.reload(supplytwin.db); importlib.reload(supplytwin.engine)
    import api.main as main
    importlib.reload(main)
    c = TestClient(main.app)
    assert c.get("/health").status_code == 200
    assert c.get("/products").status_code == 401
    h = {"X-API-Key": "test-key"}
    assert len(c.get("/products", headers=h).json()) == 4
    r = c.post("/simulate", headers=h, json={"sku": "JEANS-001", "overrides": {"extra_delay_days": 15},
                                             "n_simulations": 500})
    assert r.status_code == 200 and "expected_profit" in r.json()["result"]
    assert c.post("/simulate", headers=h, json={"sku": "NOPE"}).status_code == 404
    assert c.post("/simulate", headers=h, json={"sku": "JEANS-001", "overrides": {"bad": 1}}).status_code == 422
    assert c.post("/optimize", headers=h, json={"sku": "JEANS-001"}).status_code == 200
    assert len(c.get("/forecast/JEANS-001?days=30", headers=h).json()["forecast"]) == 30
    rep = c.post("/report", headers=h, json={"sku": "JEANS-001", "n_simulations": 500})
    assert rep.status_code == 200 and rep.content[:2] == b"PK"
    assert len(c.get("/audit", headers=h).json()) >= 3
