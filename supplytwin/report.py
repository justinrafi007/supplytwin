"""Excel report — management-এ পাঠানোর জন্য একটা ফাইলে সব ফলাফল।"""
from __future__ import annotations
import io
import pandas as pd

LABELS = {
    "expected_profit": "Expected Profit", "median_profit": "Median Profit", "loss_risk": "Loss Risk",
    "var_5": "Profit at 5% worst case (VaR)", "cvar_5": "Avg of worst 5% (CVaR)", "best_5": "Profit at 95% best case",
    "expected_revenue": "Expected Revenue", "expected_cost": "Expected Cost", "roi": "ROI",
    "sellout_probability": "Sell-out Probability", "stockout_probability": "Stock-out Probability",
    "expected_lost_sales": "Expected Lost Sales (pcs)", "fill_rate": "Demand Fill Rate",
    "expected_selling_days": "Expected Selling Duration (days)", "expected_leftover": "Expected Leftover (pcs)",
    "expected_arrival_day": "Expected Arrival (day)", "n_simulations": "Simulations",
}


def build_excel(plan: dict, result: dict, scenarios: pd.DataFrame | None = None,
                best: dict | None = None, sensitivity: pd.DataFrame | None = None,
                portfolio: pd.DataFrame | None = None, is_demo: bool = False) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        summary = pd.DataFrame([(LABELS.get(k, k), v) for k, v in result.items()], columns=["Metric", "Value"])
        if is_demo:
            summary.loc[len(summary)] = ["NOTE", "Results use SYNTHETIC demo data"]
        summary.to_excel(xw, sheet_name="Summary", index=False)
        pd.DataFrame(list(plan.items()), columns=["Input", "Value"]).to_excel(xw, sheet_name="Inputs", index=False)
        if best:
            pd.DataFrame(list(best.items()), columns=["Metric", "Value"]).to_excel(xw, sheet_name="AI Recommendation", index=False)
        if scenarios is not None:
            scenarios.to_excel(xw, sheet_name="Scenarios", index=False)
        if sensitivity is not None:
            sensitivity.to_excel(xw, sheet_name="Sensitivity", index=False)
        if portfolio is not None:
            portfolio.to_excel(xw, sheet_name="Portfolio", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(45, max(12, max(len(str(c.value or "")) for c in col) + 2))
    return buf.getvalue()
