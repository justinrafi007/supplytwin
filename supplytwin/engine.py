"""
TwinEngine — পুরো system-এর কেন্দ্র। Dashboard, REST API আর AI Assistant সবাই এটাকেই ব্যবহার করে।
ডেটা লোড, AI model train/cache, simulation, optimization, portfolio — সব এক জায়গায়।
"""
from __future__ import annotations
import pandas as pd

from .config import settings
from .data import make_demo_data, validate_products, validate_sales
from .db import Database
from .forecast import train_demand_model, DemandModel
from .schemas import PlanInput, SimResult
from .simulation import simulate
from .optimize import optimize_plan, run_scenarios, sensitivity, replenishment_policy, SCENARIOS


class TwinEngine:
    def __init__(self, db: Database | None = None):
        self.db = db or Database()
        self._models: dict[str, DemandModel] = {}
        self._sales_cache: pd.DataFrame | None = None
        if self.db.is_empty():
            self.load_demo_data()

    # ---------------- data ----------------
    def load_demo_data(self):
        """⚠️ SYNTHETIC ডেটা — আসল ডেটা আপলোড করলে এটা বদলে যাবে।"""
        products, sales = make_demo_data()
        self.import_data(products, sales)

    def import_data(self, products: pd.DataFrame | None = None, sales: pd.DataFrame | None = None):
        if products is not None:
            self.db.save_products(validate_products(products))
        if sales is not None:
            self.db.save_sales(validate_sales(sales))
        self._models.clear()
        self._sales_cache = None

    @property
    def products(self) -> pd.DataFrame:
        return self.db.load_products()

    @property
    def sales(self) -> pd.DataFrame:
        if self._sales_cache is None:
            self._sales_cache = self.db.load_sales()
        return self._sales_cache

    def product(self, sku: str) -> dict:
        p = self.products
        row = p[p["sku"] == sku]
        if row.empty:
            raise KeyError(f"SKU '{sku}' পাওয়া যায়নি। আছে: {p['sku'].tolist()}")
        return row.iloc[0].to_dict()

    # ---------------- AI model ----------------
    def model(self, sku: str) -> DemandModel:
        if sku not in self._models:
            self._models[sku] = train_demand_model(self.sales, sku)
        return self._models[sku]

    def default_plan(self, sku: str, **overrides) -> PlanInput:
        """Product master + AI model থেকে একটা ডিফল্ট প্ল্যান বানায়।"""
        p = self.product(sku)
        m = self.model(sku)
        start = pd.Timestamp.today().normalize()
        daily = m.predict(pd.date_range(start, periods=int(p["selling_window_days"])), p["base_price"]).mean()
        qty = int(round(daily * (p["selling_window_days"] - p["lead_time_days"]) * 0.9 / 100) * 100)
        plan = PlanInput(
            sku=sku, quantity=max(qty, int(p["moq"] or 0), 100), purchase_price=float(p["unit_cost"]),
            selling_price=float(p["base_price"]), lead_time_days=int(p["lead_time_days"]),
            lead_time_variability_days=int(p["lead_time_variability_days"]),
            selling_window_days=int(p["selling_window_days"]), freight_per_unit=float(p["freight_per_unit"]),
            duty_rate=float(p["duty_rate"]), salvage_price=float(p["salvage_price"]),
            demand_uncertainty=round(m.suggested_uncertainty, 3), order_date=str(start.date()))
        return plan.with_changes(**overrides) if overrides else plan

    # ---------------- decisions ----------------
    def simulate(self, plan: PlanInput, n: int | None = None, user: str = "system") -> SimResult:
        r = simulate(self.model(plan.sku), plan, n=n or settings.default_simulations)
        self.db.log_run("simulate", plan.sku, plan.to_dict(), r.summary(), user)
        return r

    def optimize(self, plan: PlanInput, max_loss_risk: float = 0.10, objective: str = "expected_profit",
                 user: str = "system"):
        moq = int(self.product(plan.sku).get("moq") or 0)
        best, grid = optimize_plan(self.model(plan.sku), plan, max_loss_risk, objective, moq=moq)
        self.db.log_run("optimize", plan.sku, {**plan.to_dict(), "max_loss_risk": max_loss_risk,
                                                "objective": objective}, best or {}, user)
        return best, grid

    def scenarios(self, plan: PlanInput, scenarios: dict | None = None, user: str = "system") -> pd.DataFrame:
        df = run_scenarios(self.model(plan.sku), plan, scenarios)
        self.db.log_run("scenarios", plan.sku, plan.to_dict(),
                        df[["scenario", "expected_profit", "loss_risk"]].to_dict("records"), user)
        return df

    def sensitivity(self, plan: PlanInput) -> pd.DataFrame:
        return sensitivity(self.model(plan.sku), plan)

    def replenishment(self, plan: PlanInput, service_level: float = 0.95, order_cost: float = 500.0) -> dict:
        return replenishment_policy(self.model(plan.sku), plan, service_level, order_cost)

    def portfolio(self, max_loss_risk: float = 0.10) -> pd.DataFrame:
        """সব product-এর জন্য বর্তমান প্ল্যান বনাম AI-এর সেরা প্ল্যান — management-এর এক নজরের রিপোর্ট।"""
        rows = []
        for sku in self.products["sku"]:
            plan = self.default_plan(sku)
            cur = simulate(self.model(sku), plan, n=2000, keep_samples=False)
            best, _ = optimize_plan(self.model(sku), plan, max_loss_risk, n=800, price_steps=13, qty_steps=17,
                                    moq=int(self.product(sku).get("moq") or 0))
            rows.append(dict(
                sku=sku, name=self.product(sku)["name"],
                current_qty=plan.quantity, current_price=plan.selling_price,
                current_profit=cur.expected_profit, current_loss_risk=cur.loss_risk,
                ai_qty=best["quantity"] if best else None, ai_price=best["price"] if best else None,
                ai_profit=best["expected_profit"] if best else None,
                ai_loss_risk=best["loss_risk"] if best else None,
                capital_needed=(best["quantity"] if best else plan.quantity) * (plan.purchase_price + plan.freight_per_unit),
            ))
        df = pd.DataFrame(rows)
        df["uplift"] = df["ai_profit"] - df["current_profit"]
        return df


SCENARIO_LIBRARY = SCENARIOS
