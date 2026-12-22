"""
Monte Carlo Digital Twin — একটা কেনার সিদ্ধান্তকে হাজারো সম্ভাব্য ভবিষ্যতে চালিয়ে দেখে।

প্রতিটা simulated ভবিষ্যতে random:
  • শিপিং কত দিনে আসবে (lead time + random দেরি + what-if দেরি)
  • supplier পুরো মাল পাঠাবে কিনা (fill rate)
  • বাজার চাহিদা কেমন যাবে (AI forecast × অনিশ্চয়তা)
  • প্রতিদিনের বিক্রি (Poisson)
  • মুদ্রার দাম (FX)
তারপর লাভ, ক্ষতির ঝুঁকি, stockout, বেঁচে যাওয়া মাল — সব হিসাব হয়।

সব হিসাব numpy matrix দিয়ে (rows = simulation, columns = দিন), তাই ৫,০০০ run এক সেকেন্ডেরও কমে হয়।
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

from .schemas import PlanInput, SimResult


@dataclass
class RandomState:
    """একটা প্ল্যানের সব random অংশ। একই RandomState বিভিন্ন দাম/quantity-তে ব্যবহার করলে
    তুলনা ন্যায্য হয় (Common Random Numbers — professional simulation-এর standard কৌশল)।"""
    arrival_day: np.ndarray      # (n,)
    market_factor: np.ndarray    # (n,)
    fx_factor: np.ndarray        # (n,)
    fill_factor: np.ndarray      # (n,)
    uniforms: np.ndarray         # (n, H) — দৈনিক বিক্রির randomness


def demand_curve(model, plan: PlanInput, price: float) -> np.ndarray:
    """অর্ডারের দিন থেকে selling window শেষ পর্যন্ত প্রতিদিনের গড় চাহিদা (AI forecast)।"""
    start = pd.Timestamp(plan.order_date) if plan.order_date else pd.Timestamp.today().normalize()
    dates = pd.date_range(start, periods=plan.selling_window_days, freq="D")
    return model.predict(dates, price) * (1 + plan.demand_shock)


def draw_randomness(plan: PlanInput, n: int, seed: int = 7) -> RandomState:
    rng = np.random.default_rng(seed)
    H = plan.selling_window_days
    var = max(plan.lead_time_variability_days, 0)
    # শিপিং দেরি: triangular — বেশিরভাগ সময় অল্প দেরি, মাঝে মাঝে বেশি
    delay = rng.triangular(0, var * 0.3, var, size=n) if var > 0 else np.zeros(n)
    arrival = np.round(plan.lead_time_days + plan.extra_delay_days + delay).astype(int)
    sigma = plan.demand_uncertainty
    market = rng.lognormal(-0.5 * sigma ** 2, sigma, size=n)          # গড় = ১
    fx = rng.lognormal(-0.5 * plan.fx_volatility ** 2, plan.fx_volatility, size=n) if plan.fx_volatility else np.ones(n)
    if plan.supplier_fill_rate < 1:
        # গড় fill rate ঠিক রেখে beta distribution
        a = 20 * plan.supplier_fill_rate
        fill = rng.beta(a, 20 - a + 1e-9, size=n)
    else:
        fill = np.ones(n)
    return RandomState(arrival, market, fx, fill, rng.random((n, H)))


def _poisson_from_uniform(lam: np.ndarray, u: np.ndarray) -> np.ndarray:
    """একই uniform random থেকে Poisson বিক্রি (normal approximation + ছোট গড়ের জন্য exact)।
    এতে দাম বদলালেও একই 'ভাগ্য' থাকে, তাই দামের তুলনা noise ছাড়া হয়।"""
    from scipy.special import ndtri
    out = np.maximum(np.round(lam + np.sqrt(lam) * ndtri(np.clip(u, 1e-9, 1 - 1e-9))), 0)
    small = lam < 15
    if small.any():
        from scipy.stats import poisson
        out[small] = poisson.ppf(u[small], lam[small])
    return out


def simulate_many(model, plan: PlanInput, quantities, price: float, rs: RandomState | None = None,
                  n: int = 5000, keep_samples: bool = False) -> list[SimResult]:
    """একই দামে অনেকগুলো quantity একসাথে simulate করে (optimization-এর জন্য দ্রুত)।"""
    rs = rs or draw_randomness(plan, n)
    n, H = rs.uniforms.shape
    curve = demand_curve(model, plan, price)                         # (H,)
    lam = curve[None, :] * rs.market_factor[:, None]                 # (n, H)
    days = np.arange(H)
    on_sale = days[None, :] >= rs.arrival_day[:, None]               # মাল পৌঁছানোর পর থেকে বিক্রি
    demand = _poisson_from_uniform(lam, rs.uniforms) * on_sale
    cum_demand = demand.cumsum(axis=1)
    total_demand = cum_demand[:, -1]
    selling_days_avail = np.clip(H - rs.arrival_day, 0, None)

    unit_cost = plan.purchase_price * (1 + plan.cost_shock) * rs.fx_factor   # (n,)
    results = []
    for q in quantities:
        received = np.floor(q * rs.fill_factor)                      # supplier যা পাঠাল
        sold = np.minimum(total_demand, received)
        leftover = received - sold
        lost = total_demand - sold
        sold_out = total_demand >= received
        # কত দিনে শেষ: প্রথম যে দিনে মোট চাহিদা stock ছাড়িয়ে যায়
        idx = (cum_demand < received[:, None]).sum(axis=1)
        sell_days = np.where(sold_out, idx - rs.arrival_day + 1, selling_days_avail)
        # গুদামে থাকা stock × দিন (holding cost হিসাবের জন্য)
        inv = np.clip(received[:, None] - cum_demand, 0, None) * on_sale
        unit_days = inv.sum(axis=1)

        landed = unit_cost * (1 + plan.duty_rate) + plan.freight_per_unit
        # supplier যতটুকু পাঠায় শুধু ততটুকুর দাম দিতে হয়
        purchase_cost = received * (unit_cost * (1 + plan.duty_rate) + plan.freight_per_unit) + plan.fixed_order_cost
        holding = unit_days * landed * plan.holding_rate_annual / 365
        revenue = sold * price + leftover * plan.salvage_price
        cost = purchase_cost + holding
        profit = revenue - cost
        worst = np.sort(profit)[: max(1, int(0.05 * n))]
        results.append(SimResult(
            expected_profit=float(profit.mean()), median_profit=float(np.median(profit)),
            loss_risk=float((profit < 0).mean()), var_5=float(np.percentile(profit, 5)),
            cvar_5=float(worst.mean()), best_5=float(np.percentile(profit, 95)),
            expected_revenue=float(revenue.mean()), expected_cost=float(cost.mean()),
            roi=float(profit.mean() / max(cost.mean(), 1e-9)),
            sellout_probability=float(sold_out.mean()),
            stockout_probability=float((lost > 0).mean()),
            expected_lost_sales=float(lost.mean()),
            fill_rate=float(sold.sum() / max(total_demand.sum(), 1e-9)),
            expected_selling_days=float(sell_days.mean()),
            expected_leftover=float(leftover.mean()),
            expected_arrival_day=float(rs.arrival_day.mean()),
            n_simulations=n,
            profit_samples=profit if keep_samples else None,
        ))
    return results


def simulate(model, plan: PlanInput, n: int = 5000, seed: int = 7, keep_samples: bool = True) -> SimResult:
    """একটা প্ল্যান simulate করে।"""
    rs = draw_randomness(plan, n, seed)
    return simulate_many(model, plan, [plan.quantity], plan.selling_price, rs, keep_samples=keep_samples)[0]
