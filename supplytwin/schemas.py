"""
Data structure গুলো — একটা প্ল্যান (PlanInput) আর তার ফলাফল (SimResult)।
"""
from dataclasses import dataclass, field, asdict, replace
from typing import Optional
import numpy as np


@dataclass
class PlanInput:
    """একটা কেনার সিদ্ধান্ত (purchase decision) — এটাই simulation-এর input।"""
    sku: str = "JEANS-001"
    quantity: int = 10_000
    purchase_price: float = 20.0          # প্রতি pc, supplier-এর মুদ্রায় রূপান্তরের পরে (RM)
    selling_price: float = 40.0
    lead_time_days: int = 30              # স্বাভাবিক শিপিং সময়
    lead_time_variability_days: int = 7   # স্বাভাবিক অবস্থায় সর্বোচ্চ কত দিন দেরি হতে পারে
    extra_delay_days: int = 0             # What-if: বাড়তি দেরি (যেমন ১৫ দিন)
    selling_window_days: int = 150        # অর্ডারের দিন থেকে কতদিন পর্যন্ত পুরো দামে বিক্রি করা যাবে (season/product life)
    freight_per_unit: float = 2.0         # শিপিং খরচ প্রতি pc
    duty_rate: float = 0.0                # Import duty / tax (০.১০ = ১০%)
    fixed_order_cost: float = 0.0         # অর্ডার প্রতি স্থির খরচ (customs, documentation...)
    holding_rate_annual: float = 0.25     # বছরে stock মূল্যের কত % রাখার খরচ (গুদাম + capital + insurance)
    salvage_price: float = 10.0           # season শেষে বেঁচে যাওয়া মাল প্রতি pc কত দামে ছাড়বে
    demand_uncertainty: float = 0.25      # বাজার চাহিদার অনিশ্চয়তা (lognormal sigma)
    demand_shock: float = 0.0             # What-if: চাহিদা পরিবর্তন (-০.২ = ২০% কম)
    fx_volatility: float = 0.0            # মুদ্রার দামের ওঠানামা (০.০৫ = ±৫%)
    cost_shock: float = 0.0               # What-if: কেনার দাম পরিবর্তন (০.১ = ১০% বেশি)
    supplier_fill_rate: float = 1.0       # supplier গড়ে অর্ডারের কত % পাঠায় (০.৯৫ = ৯৫%)
    order_date: Optional[str] = None      # "2026-01-15"; খালি থাকলে আজ

    def with_changes(self, **kw) -> "PlanInput":
        return replace(self, **kw)

    def to_dict(self):
        return asdict(self)


@dataclass
class SimResult:
    expected_profit: float
    median_profit: float
    loss_risk: float              # লাভ < ০ হওয়ার সম্ভাবনা
    var_5: float                  # ৫% খারাপ অবস্থায় লাভ (Value at Risk)
    cvar_5: float                 # সবচেয়ে খারাপ ৫% অবস্থার গড় লাভ
    best_5: float                 # ৯৫ percentile — ভালো অবস্থায় লাভ
    expected_revenue: float
    expected_cost: float
    roi: float                    # expected profit / মোট খরচ
    sellout_probability: float    # season শেষের আগেই সব বিক্রি হওয়ার সম্ভাবনা
    stockout_probability: float   # চাহিদা stock-এর বেশি হওয়ার সম্ভাবনা (বিক্রি হারানো)
    expected_lost_sales: float    # গড়ে কত pcs বিক্রি হারানো গেল
    fill_rate: float              # চাহিদার কত % পূরণ হলো
    expected_selling_days: float  # মাল পৌঁছানোর পর বিক্রি শেষ হতে গড়ে কত দিন
    expected_leftover: float      # season শেষে গড়ে কত pcs বেঁচে যায়
    expected_arrival_day: float
    n_simulations: int
    profit_samples: np.ndarray = field(repr=False, default=None)

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("profit_samples", None)
        return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}
