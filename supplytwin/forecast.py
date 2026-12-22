"""
AI Demand Forecasting — প্রতিটা SKU-র জন্য দাম ও তারিখ অনুযায়ী দৈনিক চাহিদা predict করে।

দুইটা model প্রতিযোগিতা করে (Champion / Challenger):
  1. "ml"  : Gradient Boosting (HistGradientBoostingRegressor, Poisson loss)
             — non-linear pattern শেখে; দাম বাড়লে চাহিদা কখনো বাড়বে না (monotonic constraint)
  2. "glm" : Poisson GLM (log-linear) — সহজ, ব্যাখ্যাযোগ্য; price elasticity সরাসরি দেয়

শেষের ৯০ দিন লুকিয়ে রেখে (backtest) যে model ভালো করে, সেটাই champion (season/trend-এর জন্য)।
দামের প্রভাব (price elasticity) সবসময় GLM থেকে নেওয়া হয় — কারণ সেটা promo-র প্রভাব আলাদা করে
মাপে এবং অতীতে না দেখা দামেও যুক্তিসঙ্গত ফল দেয়।
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor

FEATURES = ["log_price_ratio", "month", "dow", "promo", "t_years", "doy_sin", "doy_cos"]


def _features(dates: pd.DatetimeIndex, price, promo, ref_price: float, t0: pd.Timestamp) -> pd.DataFrame:
    dates = pd.DatetimeIndex(dates)
    doy = dates.dayofyear.to_numpy()
    return pd.DataFrame({
        "log_price_ratio": np.log(np.asarray(price, dtype=float) / ref_price),
        "month": dates.month.to_numpy(),
        "dow": dates.dayofweek.to_numpy(),
        "promo": np.asarray(promo, dtype=float) * np.ones(len(dates)),
        "t_years": (dates - t0).days.to_numpy() / 365.0,
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
    })


def _glm_design(X: pd.DataFrame) -> pd.DataFrame:
    """GLM-এর জন্য মাস ও সপ্তাহের দিনকে one-hot করে।"""
    d = X[["log_price_ratio", "promo", "t_years"]].copy()
    for m in range(2, 13):
        d[f"m{m}"] = (X["month"] == m).astype(float)
    for w in range(1, 7):
        d[f"w{w}"] = (X["dow"] == w).astype(float)
    return d


def wape(actual, pred) -> float:
    """Weighted Absolute % Error — corporate forecasting-এর standard মাপ (কম = ভালো)।"""
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.abs(actual - pred).sum() / max(actual.sum(), 1e-9))


@dataclass
class DemandModel:
    sku: str
    ref_price: float
    t0: pd.Timestamp
    price_min: float
    price_max: float
    elasticity: float
    champion: str
    ml: HistGradientBoostingRegressor
    glm: PoissonRegressor
    metrics: dict = field(default_factory=dict)
    suggested_uncertainty: float = 0.25

    def _raw_predict(self, X: pd.DataFrame, which: str) -> np.ndarray:
        if which == "ml":
            return self.ml.predict(X[FEATURES])
        return self.glm.predict(_glm_design(X))

    def predict(self, dates, price, promo=0, which: str | None = None) -> np.ndarray:
        """
        দেওয়া তারিখগুলোতে, দেওয়া দামে, গড় দৈনিক চাহিদা (pcs)।
        = AI baseline (reference দামে, তারিখ/season/trend অনুযায়ী) × দামের প্রভাব (elasticity)
        দামের প্রভাব আলাদা রাখা হয়েছে কারণ tree-model promo আর দামকে গুলিয়ে ফেলতে পারে —
        তাতে optimizer ভুল করে খুব কম দাম সাজেস্ট করে। এই "baseline × elasticity" পদ্ধতি
        retail pricing-এ standard ও নিরাপদ।
        """
        which = which or self.champion
        dates = pd.DatetimeIndex(dates)
        price = np.broadcast_to(np.asarray(price, float), (len(dates),))
        X = _features(dates, np.full(len(dates), self.ref_price), promo, self.ref_price, self.t0)
        base = self._raw_predict(X, which)
        return np.maximum(base * (price / self.ref_price) ** (-self.elasticity), 0.0)

    def forecast_table(self, start, days: int, price: float) -> pd.DataFrame:
        dates = pd.date_range(start, periods=days, freq="D")
        return pd.DataFrame({"date": dates, "forecast_units": self.predict(dates, price)})


def train_demand_model(sales: pd.DataFrame, sku: str, holdout_days: int = 90, seed: int = 0) -> DemandModel:
    """একটা SKU-র sales history থেকে model train করে ও backtest করে।"""
    df = sales[sales["sku"] == sku].sort_values("date")
    if len(df) < 120:
        raise ValueError(f"{sku}: model train করতে কমপক্ষে ১২০ দিনের ডেটা দরকার (আছে {len(df)})")
    ref_price = float(df["price"].median())
    t0 = df["date"].min()
    X = _features(df["date"], df["price"], df["promo"], ref_price, t0)
    y = df["units_sold"].to_numpy(float)

    def fit(Xa, ya):
        # monotonic_cst: log_price_ratio-এর জন্য -1 মানে দাম বাড়লে prediction কমবে বা সমান থাকবে
        ml = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05,
                                           max_leaf_nodes=15, min_samples_leaf=20,
                                           monotonic_cst=[-1, 0, 0, 0, 0, 0, 0],
                                           categorical_features=[1, 2], random_state=seed)
        ml.fit(Xa[FEATURES], ya)
        glm = PoissonRegressor(alpha=1e-4, max_iter=1000).fit(_glm_design(Xa), ya)
        return ml, glm

    # ---- Backtest: শেষের holdout_days দিন লুকিয়ে রেখে পরীক্ষা ----
    metrics = {}
    if len(df) > holdout_days + 180:
        cut = len(df) - holdout_days
        ml_b, glm_b = fit(X.iloc[:cut], y[:cut])
        Xt, yt = X.iloc[cut:], y[cut:]
        naive = pd.Series(y[:cut]).tail(28).mean() * np.ones(len(yt))   # শেষ ৪ সপ্তাহের গড়
        metrics = {
            "wape_ml": wape(yt, ml_b.predict(Xt[FEATURES])),
            "wape_glm": wape(yt, glm_b.predict(_glm_design(Xt))),
            "wape_naive": wape(yt, naive),
            "holdout_days": holdout_days,
            "holdout_actual_units": float(yt.sum()),
        }
        # ৩০ দিনের মোট বিক্রিতে ভুল কত — এটাকে simulation-এর demand uncertainty হিসেবে ব্যবহার করা যায়
        best_pred = ml_b.predict(Xt[FEATURES]) if metrics["wape_ml"] <= metrics["wape_glm"] else glm_b.predict(_glm_design(Xt))
        blocks = len(yt) // 30
        if blocks:
            a = yt[: blocks * 30].reshape(blocks, 30).sum(1)
            p = best_pred[: blocks * 30].reshape(blocks, 30).sum(1)
            metrics["monthly_error"] = float(np.sqrt(np.mean(np.log(a / p) ** 2)))
        champion = "ml" if metrics["wape_ml"] <= metrics["wape_glm"] else "glm"
    else:
        champion = "ml"

    ml, glm = fit(X, y)       # পুরো ডেটায় final model
    elasticity = float(-glm.coef_[0])
    uncertainty = float(np.clip(metrics.get("monthly_error", 0.25) * 1.5, 0.10, 0.60))
    return DemandModel(sku=sku, ref_price=ref_price, t0=t0, price_min=float(df["price"].min()),
                       price_max=float(df["price"].max()), elasticity=elasticity, champion=champion,
                       ml=ml, glm=glm, metrics=metrics, suggested_uncertainty=uncertainty)
