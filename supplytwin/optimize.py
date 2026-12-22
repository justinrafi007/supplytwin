"""
Decision Optimization — সেরা কেনার পরিমাণ ও বিক্রির দাম খোঁজা, আর ঝুঁকির বিশ্লেষণ।

  • optimize_plan  : quantity × price grid-এ সব জোড়া simulate করে, ঝুঁকির সীমার মধ্যে সর্বোচ্চ লাভ
  • sensitivity    : কোন input লাভকে সবচেয়ে বেশি প্রভাবিত করে (Tornado chart)
  • SCENARIOS      : তৈরি what-if scenario library
  • replenishment  : সবসময় বিক্রি হয় এমন পণ্যের জন্য Safety Stock, Reorder Point, EOQ
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm

from .schemas import PlanInput
from .simulation import draw_randomness, simulate_many, simulate


def optimize_plan(model, plan: PlanInput, max_loss_risk: float = 0.10, objective: str = "expected_profit",
                  price_range: tuple | None = None, qty_range: tuple | None = None,
                  price_steps: int = 21, qty_steps: int = 31, n: int = 1500, moq: int = 0):
    """
    objective: "expected_profit" (গড় লাভ সর্বোচ্চ) বা "cvar_5" (খারাপ অবস্থাতেও সবচেয়ে ভালো — রক্ষণশীল)
    Returns: (best_row: dict, grid: DataFrame)
    """
    lo_p, hi_p = price_range or (plan.selling_price * 0.75, plan.selling_price * 1.35)
    prices = np.unique(np.round(np.linspace(lo_p, hi_p, price_steps), 2))
    lo_q, hi_q = qty_range or (max(moq, int(plan.quantity * 0.3)), int(plan.quantity * 1.8))
    qtys = np.unique((np.linspace(max(lo_q, moq), hi_q, qty_steps) // 50 * 50).astype(int))
    qtys = qtys[qtys > 0]
    rs = draw_randomness(plan, n)            # সব জোড়ায় একই random → ন্যায্য তুলনা
    rows = []
    for p in prices:
        for q, r in zip(qtys, simulate_many(model, plan, qtys, float(p), rs)):
            rows.append(dict(price=float(p), quantity=int(q), **{k: v for k, v in r.summary().items()}))
    grid = pd.DataFrame(rows)
    ok = grid[grid["loss_risk"] <= max_loss_risk]
    if ok.empty:
        return None, grid
    best = ok.loc[ok[objective].idxmax()].to_dict()
    return best, grid


def sensitivity(model, plan: PlanInput, swing: float = 0.2, n: int = 2000) -> pd.DataFrame:
    """প্রতিটা input ±swing (২০%) বদলালে expected profit কত বদলায় — Tornado analysis।"""
    base = simulate(model, plan, n=n, keep_samples=False).expected_profit
    tests = {
        "চাহিদা (Demand)": lambda f: dict(demand_shock=(1 + plan.demand_shock) * f - 1),
        "বিক্রির দাম (Selling price)": lambda f: dict(selling_price=plan.selling_price * f),
        "কেনার দাম (Purchase cost)": lambda f: dict(cost_shock=(1 + plan.cost_shock) * f - 1),
        "শিপিং সময় (Lead time)": lambda f: dict(lead_time_days=int(round(plan.lead_time_days * f))),
        "Quantity": lambda f: dict(quantity=int(plan.quantity * f)),
        "Clearance দাম (Salvage)": lambda f: dict(salvage_price=plan.salvage_price * f),
        "শিপিং খরচ (Freight)": lambda f: dict(freight_per_unit=plan.freight_per_unit * f),
    }
    rows = []
    for name, change in tests.items():
        low = simulate(model, plan.with_changes(**change(1 - swing)), n=n, keep_samples=False).expected_profit
        high = simulate(model, plan.with_changes(**change(1 + swing)), n=n, keep_samples=False).expected_profit
        rows.append(dict(factor=name, low=low - base, high=high - base, impact=abs(high - low)))
    return pd.DataFrame(rows).sort_values("impact", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------
# What-if scenario library
# ------------------------------------------------------------------
SCENARIOS = {
    "Base (স্বাভাবিক)": {},
    "Shipping ১৫ দিন দেরি": {"extra_delay_days": 15},
    "Shipping ৩০ দিন দেরি (port congestion)": {"extra_delay_days": 30},
    "চাহিদা ২০% কম (মন্দা)": {"demand_shock": -0.20},
    "চাহিদা ২০% বেশি (trend hit)": {"demand_shock": 0.20},
    "কেনার দাম ১০% বেশি": {"cost_shock": 0.10},
    "মুদ্রার দাম অস্থির (FX ±১০%)": {"fx_volatility": 0.10},
    "Supplier মাত্র ৯০% মাল পাঠায়": {"supplier_fill_rate": 0.90},
    "Worst case (দেরি + কম চাহিদা + বেশি খরচ)": {"extra_delay_days": 15, "demand_shock": -0.20, "cost_shock": 0.10},
}


def run_scenarios(model, plan: PlanInput, scenarios: dict | None = None, n: int = 3000) -> pd.DataFrame:
    rows = []
    for name, changes in (scenarios or SCENARIOS).items():
        r = simulate(model, plan.with_changes(**changes), n=n, keep_samples=False)
        rows.append(dict(scenario=name, **r.summary()))
    df = pd.DataFrame(rows)
    df["profit_change_vs_base"] = df["expected_profit"] - df["expected_profit"].iloc[0]
    return df


# ------------------------------------------------------------------
# Continuous replenishment (সবসময় চলা পণ্যের জন্য)
# ------------------------------------------------------------------
def replenishment_policy(model, plan: PlanInput, service_level: float = 0.95,
                         order_cost: float = 500.0, horizon_days: int = 90) -> dict:
    """
    Safety Stock = z × √(L·σd² + d²·σL²)
    Reorder Point = d·L + Safety Stock
    EOQ = √(2·D·S / H)
    """
    start = pd.Timestamp(plan.order_date) if plan.order_date else pd.Timestamp.today().normalize()
    daily = model.predict(pd.date_range(start, periods=horizon_days), plan.selling_price) * (1 + plan.demand_shock)
    d = float(daily.mean())
    sd_d = float(np.sqrt(d + (d * plan.demand_uncertainty) ** 2))     # Poisson noise + বাজার অনিশ্চয়তা
    L = plan.lead_time_days + plan.extra_delay_days + plan.lead_time_variability_days * 0.43
    sd_L = plan.lead_time_variability_days / np.sqrt(18) * 1.2
    z = float(norm.ppf(service_level))
    safety = z * np.sqrt(L * sd_d ** 2 + d ** 2 * sd_L ** 2)
    annual_demand = d * 365
    landed = plan.purchase_price * (1 + plan.duty_rate) + plan.freight_per_unit
    H = landed * plan.holding_rate_annual
    eoq = np.sqrt(2 * annual_demand * order_cost / max(H, 1e-9))
    return {
        "avg_daily_demand": round(d, 1),
        "lead_time_days": round(L, 1),
        "service_level": service_level,
        "safety_stock": int(np.ceil(safety)),
        "reorder_point": int(np.ceil(d * L + safety)),
        "eoq": int(np.ceil(eoq)),
        "orders_per_year": round(float(annual_demand / eoq), 1),
        "annual_holding_cost": round(float((eoq / 2 + safety) * H), 2),
    }
