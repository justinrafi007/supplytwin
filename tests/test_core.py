"""Automatic tests — চালাও: pytest -q"""
import os
import numpy as np
import pandas as pd
import pytest

from supplytwin.data import make_demo_data, validate_sales, validate_products, DataValidationError
from supplytwin.db import Database
from supplytwin.engine import TwinEngine
from supplytwin.forecast import train_demand_model
from supplytwin.schemas import PlanInput
from supplytwin.simulation import simulate


@pytest.fixture(scope="module")
def demo():
    return make_demo_data(end_date="2026-12-01")


@pytest.fixture(scope="module")
def model(demo):
    return train_demand_model(demo[1], "JEANS-001")


@pytest.fixture()
def engine(tmp_path):
    return TwinEngine(Database(f"sqlite:///{tmp_path}/t.db"))


def test_forecast_beats_naive(model):
    assert min(model.metrics["wape_ml"], model.metrics["wape_glm"]) < model.metrics["wape_naive"]


def test_elasticity_recovered(model):
    assert 1.8 < model.elasticity < 2.6          # synthetic সত্য মান 2.2


def test_higher_price_lowers_demand(model):
    d = pd.date_range("2027-01-01", periods=30)
    assert model.predict(d, 50).sum() < model.predict(d, 40).sum() < model.predict(d, 30).sum()


def test_shipping_delay_hurts(model):
    plan = PlanInput(order_date="2027-01-05")
    base = simulate(model, plan, n=2000)
    late = simulate(model, plan.with_changes(extra_delay_days=30), n=2000)
    assert late.expected_profit < base.expected_profit
    assert late.expected_leftover > base.expected_leftover
    assert late.expected_arrival_day == pytest.approx(base.expected_arrival_day + 30)


def test_profit_accounting_deterministic(model):
    # কোনো randomness নেই আর চাহিদা অনেক বেশি → সব বিক্রি হবে, লাভ হাতে হিসাব করা যায়
    plan = PlanInput(order_date="2027-01-05", quantity=100, purchase_price=20, selling_price=40,
                     freight_per_unit=2, holding_rate_annual=0, lead_time_variability_days=0,
                     demand_uncertainty=1e-6)
    r = simulate(model, plan, n=500)
    assert r.sellout_probability == 1.0
    assert r.expected_profit == pytest.approx(100 * (40 - 22))


def test_supplier_shortfall_pays_only_received(model):
    plan = PlanInput(order_date="2027-01-05", quantity=100, holding_rate_annual=0,
                     lead_time_variability_days=0, demand_uncertainty=1e-6, supplier_fill_rate=0.9)
    r = simulate(model, plan, n=2000)
    assert r.expected_profit == pytest.approx(90 * 18, rel=0.05)


def test_validation_errors():
    with pytest.raises(DataValidationError):
        validate_sales(pd.DataFrame({"date": ["2026-01-01"], "sku": ["A"]}))
    with pytest.raises(DataValidationError):
        validate_products(pd.DataFrame({"sku": ["A", "A"], "name": ["x", "y"], "unit_cost": [1, 1],
                                        "base_price": [2, 2], "lead_time_days": [5, 5]}))


def test_engine_end_to_end(engine):
    plan = engine.default_plan("JEANS-001")
    r = engine.simulate(plan, n=1000)
    assert r.expected_profit > 0
    best, grid = engine.optimize(plan, 0.10)
    assert best is not None and best["loss_risk"] <= 0.10
    assert best["expected_profit"] >= grid[grid.loss_risk <= 0.10]["expected_profit"].max() - 1e-6
    sc = engine.scenarios(plan)
    assert sc.iloc[0]["profit_change_vs_base"] == 0
    assert len(engine.db.load_runs()) == 3


def test_import_real_data(engine, demo):
    products, sales = demo
    p = products.head(1).assign(sku="NEW-1", name="New item")
    s = sales[sales.sku == "JEANS-001"].assign(sku="NEW-1")
    engine.import_data(p, s)
    assert "NEW-1" in engine.products["sku"].tolist()
    assert engine.simulate(engine.default_plan("NEW-1"), n=500).expected_profit > 0
