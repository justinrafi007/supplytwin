"""
ডেটা: (১) demo-র জন্য synthetic ডেটা বানানো, (২) তোমার আসল CSV/Excel পড়া ও যাচাই করা।

আসল ডেটার দরকারি format:
  sales ফাইল   : date, sku, units_sold, price            (promo ঐচ্ছিক: 0/1)
  products ফাইল: sku, name, category, unit_cost, base_price, lead_time_days, ...
"""
from __future__ import annotations
import numpy as np
import pandas as pd

SALES_REQUIRED = ["date", "sku", "units_sold", "price"]
PRODUCT_REQUIRED = ["sku", "name", "unit_cost", "base_price", "lead_time_days"]

PRODUCT_DEFAULTS = {
    "category": "General",
    "lead_time_variability_days": 7,
    "selling_window_days": 150,
    "freight_per_unit": 0.0,
    "duty_rate": 0.0,
    "salvage_price": 0.0,
    "moq": 0,
}


class DataValidationError(ValueError):
    """ডেটায় ভুল থাকলে এই error দেয়, বাংলায় কারণসহ।"""


# ------------------------------------------------------------------
# Synthetic demo data (⚠️ বানানো ডেটা)
# ------------------------------------------------------------------
DEMO_PRODUCTS = [
    # sku, name, category, cost, base_price, base_daily, elasticity, lead, salvage, freight
    ("JEANS-001", "Denim Jeans", "Apparel", 20.0, 40.0, 110, 2.2, 30, 10.0, 2.0),
    ("TSHIRT-001", "Cotton T-Shirt", "Apparel", 8.0, 19.0, 260, 1.8, 25, 4.0, 0.8),
    ("JACKET-001", "Winter Jacket", "Apparel", 55.0, 129.0, 35, 1.6, 45, 30.0, 4.0),
    ("SNEAKER-001", "Running Sneaker", "Footwear", 38.0, 89.0, 60, 2.0, 35, 25.0, 3.0),
]


def make_demo_data(days: int = 730, end_date: str | None = None, seed: int = 42):
    """
    ২ বছরের দৈনিক বিক্রি বানায় — seasonality (মাস, সপ্তাহের দিন), দামের প্রভাব, promo, trend সহ।
    Returns: (products_df, sales_df)
    """
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(end_date) if end_date else pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    dates = pd.date_range(end=end, periods=days, freq="D")
    # মাস অনুযায়ী চাহিদা (Ramadan/Raya, Year-end sale, 11.11 ইত্যাদি অনুমান করে)
    month_effect = {1: 0.9, 2: 0.85, 3: 1.25, 4: 1.15, 5: 0.95, 6: 0.95,
                    7: 0.9, 8: 0.95, 9: 1.0, 10: 1.0, 11: 1.3, 12: 1.4}
    dow_effect = np.array([0.85, 0.85, 0.9, 0.95, 1.1, 1.3, 1.25])   # Mon..Sun

    products, rows = [], []
    for sku, name, cat, cost, base_price, base_daily, elast, lead, salvage, freight in DEMO_PRODUCTS:
        products.append(dict(sku=sku, name=name, category=cat, unit_cost=cost, base_price=base_price,
                             lead_time_days=lead, lead_time_variability_days=7, selling_window_days=150,
                             freight_per_unit=freight, duty_rate=0.0, salvage_price=salvage, moq=500))
        price = base_price * rng.choice([0.85, 0.9, 1.0, 1.0, 1.0, 1.1, 1.2], size=days)
        promo = (rng.random(days) < 0.06).astype(int)
        price = np.where(promo == 1, base_price * 0.8, price).round(2)
        trend = 1 + 0.08 * np.arange(days) / 365          # বছরে ৮% growth
        m = dates.month.map(month_effect).to_numpy()
        w = dow_effect[dates.dayofweek]
        # বাজারের ধীর ওঠানামা (fashion trend, competitor ইত্যাদি) — বাস্তবের মতো noise
        weekly = np.zeros(days // 7 + 1)
        for i in range(1, len(weekly)):                    # AR(1): ওঠানামা করে, আবার গড়ে ফেরে
            weekly[i] = 0.85 * weekly[i - 1] + rng.normal(0, 0.06)
        drift = np.exp(np.repeat(weekly, 7)[:days])
        mean = base_daily * trend * drift * m * w * (price / base_price) ** (-elast) * np.where(promo == 1, 1.3, 1.0)
        units = rng.poisson(mean)
        rows.append(pd.DataFrame({"date": dates, "sku": sku, "units_sold": units, "price": price, "promo": promo}))
    return pd.DataFrame(products), pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------
# Real data loading + validation
# ------------------------------------------------------------------
def read_table(file_or_path, name: str = "") -> pd.DataFrame:
    """CSV বা Excel পড়ে। column নাম ছোট হাতের অক্ষরে ও space ছাড়া করে।"""
    fname = name or str(getattr(file_or_path, "name", file_or_path))
    if fname.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(file_or_path)
    else:
        df = pd.read_csv(file_or_path)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df


def validate_sales(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in SALES_REQUIRED if c not in df.columns]
    if missing:
        raise DataValidationError(f"Sales ডেটায় এই column নেই: {missing}. দরকার: {SALES_REQUIRED}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["sku"] = df["sku"].astype(str).str.strip()
    if "promo" not in df.columns:
        df["promo"] = 0
    df["promo"] = pd.to_numeric(df["promo"], errors="coerce").fillna(0).clip(0, 1).astype(int)
    bad = df[["date", "units_sold", "price"]].isna().any(axis=1)
    if bad.mean() > 0.05:
        raise DataValidationError(f"{bad.sum()} টা row-তে ভুল date/units/price ({bad.mean():.0%}) — ফাইল চেক করো।")
    df = df[~bad]
    if (df["units_sold"] < 0).any() or (df["price"] <= 0).any():
        raise DataValidationError("units_sold ঋণাত্মক বা price ০/ঋণাত্মক — এমন row আছে।")
    # একই দিনে একই SKU একাধিকবার থাকলে যোগ করে এক row (দাম = গড়)
    df = (df.groupby(["sku", "date"], as_index=False)
            .agg(units_sold=("units_sold", "sum"), price=("price", "mean"), promo=("promo", "max")))
    return df.sort_values(["sku", "date"]).reset_index(drop=True)


def validate_products(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in PRODUCT_REQUIRED if c not in df.columns]
    if missing:
        raise DataValidationError(f"Product ডেটায় এই column নেই: {missing}. দরকার: {PRODUCT_REQUIRED}")
    df = df.copy()
    for col, default in PRODUCT_DEFAULTS.items():
        if col not in df.columns:
            df[col] = default
        df[col] = df[col].fillna(default)
    df["sku"] = df["sku"].astype(str).str.strip()
    if df["sku"].duplicated().any():
        raise DataValidationError(f"একই SKU একাধিকবার: {df.loc[df['sku'].duplicated(), 'sku'].tolist()}")
    num_cols = ["unit_cost", "base_price", "lead_time_days"] + [c for c in PRODUCT_DEFAULTS if c != "category"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[num_cols].isna().any().any():
        raise DataValidationError("Product ডেটায় কিছু সংখ্যা ফাঁকা বা ভুল।")
    return df.reset_index(drop=True)
