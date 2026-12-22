"""
SupplyTwin Dashboard — web browser-এ পুরো Digital Twin।
চালাও:  streamlit run app/dashboard.py      তারপর খোলো http://localhost:8501
"""
from __future__ import annotations
import hmac
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from supplytwin.config import settings                      # noqa: E402
from supplytwin.data import DataValidationError, read_table, DEMO_PRODUCTS  # noqa: E402
from supplytwin.engine import TwinEngine                    # noqa: E402
from supplytwin.optimize import SCENARIOS                   # noqa: E402
from supplytwin.report import build_excel                   # noqa: E402

# ---- রং (colorblind-safe validated palette) ----
BLUE, ORANGE, GREY, RED, GREEN = "#257de0", "#f47230", "#666666", "#dc3c3d", "#0aac23"
C = settings.currency
st.set_page_config(page_title="SupplyTwin — AI Supply Chain Digital Twin", page_icon="📦", layout="wide")


def money(x):
    return f"{C}{x:,.0f}"


def style(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="#ffffff",
                      paper_bgcolor="#ffffff", font=dict(color="#191919"), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(gridcolor="#efefef", linecolor="#cccccc")
    fig.update_yaxes(gridcolor="#efefef", linecolor="#cccccc")
    return fig


# ------------------------------------------------------------------
# Login
# ------------------------------------------------------------------
def login() -> str:
    if not settings.app_password:
        return "local-user"
    if st.session_state.get("user"):
        return st.session_state["user"]
    st.title("📦 SupplyTwin")
    with st.form("login"):
        name = st.text_input("নাম")
        pw = st.text_input("Password", type="password")
        if st.form_submit_button("Login"):
            if name and hmac.compare_digest(pw, settings.app_password):
                st.session_state["user"] = name
                st.rerun()
            st.error("নাম বা password ভুল")
    st.stop()


user = login()


@st.cache_resource
def get_engine() -> TwinEngine:
    return TwinEngine()


engine = get_engine()
products = engine.products
is_demo = set(products["sku"]) == {p[0] for p in DEMO_PRODUCTS}

# ------------------------------------------------------------------
# Sidebar — প্ল্যানের input
# ------------------------------------------------------------------
st.sidebar.title("📦 SupplyTwin")
st.sidebar.caption(f"AI Supply Chain Digital Twin · {user}")
if is_demo:
    st.sidebar.warning("⚠️ DEMO ডেটা (synthetic)। আসল ডেটা 'Data' tab-এ আপলোড করো।")
sku = st.sidebar.selectbox("Product", products["sku"],
                           format_func=lambda s: f"{s} — {products.set_index('sku').loc[s, 'name']}")
with st.spinner("AI model train হচ্ছে..."):
    base = engine.default_plan(sku)

sb = st.sidebar
sb.subheader("সিদ্ধান্ত (Decision)")
quantity = sb.number_input("Quantity (pcs)", 1, 10_000_000, base.quantity, step=100)
selling_price = sb.number_input(f"Selling price ({C})", 0.01, 1e6, base.selling_price, step=1.0)
purchase_price = sb.number_input(f"Purchase price ({C})", 0.01, 1e6, base.purchase_price, step=0.5)
lead = sb.number_input("Shipping time (days)", 0, 365, base.lead_time_days)
with sb.expander("খরচ ও ঝুঁকির অনুমান (Assumptions)"):
    lead_var = st.number_input("Random shipping delay, max (days)", 0, 120, base.lead_time_variability_days)
    window = st.number_input("Selling window from order (days)", 30, 730, base.selling_window_days,
                             help="অর্ডারের দিন থেকে কতদিন পর্যন্ত পুরো দামে বিক্রি করা যাবে (season)")
    freight = st.number_input(f"Freight per pc ({C})", 0.0, 1e5, base.freight_per_unit)
    duty = st.number_input("Import duty / tax (%)", 0.0, 300.0, base.duty_rate * 100) / 100
    fixed = st.number_input(f"Fixed order cost ({C})", 0.0, 1e8, base.fixed_order_cost)
    holding = st.number_input("Holding cost (% of value per year)", 0.0, 200.0, base.holding_rate_annual * 100) / 100
    salvage = st.number_input(f"Clearance price for leftovers ({C})", 0.0, 1e6, base.salvage_price)
    unc = st.slider("Demand uncertainty", 0.05, 0.8, float(base.demand_uncertainty), 0.01,
                    help="AI backtest থেকে suggest করা মান দিয়ে শুরু হয়")
    fx = st.slider("Currency (FX) volatility", 0.0, 0.3, 0.0, 0.01)
    fill = st.slider("Supplier fill rate", 0.5, 1.0, 1.0, 0.01)
n_sims = sb.select_slider("Simulations", [1000, 2000, 5000, 10000, 20000], value=settings.default_simulations)

plan = base.with_changes(quantity=int(quantity), selling_price=float(selling_price),
                         purchase_price=float(purchase_price), lead_time_days=int(lead),
                         lead_time_variability_days=int(lead_var), selling_window_days=int(window),
                         freight_per_unit=float(freight), duty_rate=float(duty), fixed_order_cost=float(fixed),
                         holding_rate_annual=float(holding), salvage_price=float(salvage),
                         demand_uncertainty=float(unc), fx_volatility=float(fx), supplier_fill_rate=float(fill))


@st.cache_data(show_spinner="Simulation চলছে...")
def run_sim(plan_dict: dict, n: int, _user: str):
    from supplytwin.schemas import PlanInput
    r = engine.simulate(PlanInput(**plan_dict), n=n, user=_user)
    return r.summary(), r.profit_samples


res, samples = run_sim(plan.to_dict(), n_sims, user)

tabs = st.tabs(["📊 Overview", "🔮 Forecast", "🎯 AI Optimizer", "⚡ What-if", "🌪 Sensitivity",
                "📦 Replenishment", "🗂 Portfolio", "🤖 AI Assistant", "📁 Data", "🧾 Audit log"])

# ------------------------------------------------------------------
# 1. Overview
# ------------------------------------------------------------------
with tabs[0]:
    st.header(f"{sku}: {quantity:,} pcs @ {money(selling_price)}")
    k = st.columns(5)
    k[0].metric("Expected Profit", money(res["expected_profit"]))
    k[1].metric("Loss Risk", f"{res['loss_risk']:.1%}")
    k[2].metric("Worst 5% Profit (VaR)", money(res["var_5"]))
    k[3].metric("Selling Duration", f"{res['expected_selling_days']:.0f} days")
    k[4].metric("ROI", f"{res['roi']:.1%}")
    k = st.columns(5)
    k[0].metric("Sell-out chance", f"{res['sellout_probability']:.1%}")
    k[1].metric("Demand fill rate", f"{res['fill_rate']:.1%}", help="চাহিদার কত % পূরণ করা গেল")
    k[2].metric("Lost sales", f"{res['expected_lost_sales']:,.0f} pcs")
    k[3].metric("Leftover", f"{res['expected_leftover']:,.0f} pcs")
    k[4].metric("Arrival", f"day {res['expected_arrival_day']:.0f}")

    fig = go.Figure()
    bins = np.histogram_bin_edges(samples, 60)
    fig.add_histogram(x=samples[samples >= 0], xbins=dict(start=bins[0], end=bins[-1], size=bins[1] - bins[0]),
                      marker_color=BLUE, name="লাভ (Profit)", marker_line=dict(color="#ffffff", width=1))
    if (samples < 0).any():
        fig.add_histogram(x=samples[samples < 0], xbins=dict(start=bins[0], end=bins[-1], size=bins[1] - bins[0]),
                          marker_color=RED, name="ক্ষতি (Loss)", marker_line=dict(color="#ffffff", width=1))
    fig.add_vline(res["expected_profit"], line_dash="dash", line_color="#191919",
                  annotation_text=f"গড় {money(res['expected_profit'])}")
    fig.update_layout(barmode="overlay", title=f"{n_sims:,}টা সম্ভাব্য ভবিষ্যতে লাভের বণ্টন",
                      xaxis_title=f"Profit ({C})", yaxis_title="Simulations", hovermode="closest")
    st.plotly_chart(style(fig), width="stretch")
    with st.expander("সব সংখ্যা (table)"):
        st.dataframe(pd.DataFrame(res.items(), columns=["metric", "value"]), hide_index=True)

    xlsx = build_excel(plan.to_dict(), res, is_demo=is_demo)
    st.download_button("⬇️ Excel report", xlsx, f"supplytwin_{sku}.xlsx")

# ------------------------------------------------------------------
# 2. Forecast
# ------------------------------------------------------------------
with tabs[1]:
    m = engine.model(sku)
    st.header("AI Demand Forecast")
    c = st.columns(4)
    c[0].metric("Champion model", {"ml": "Gradient Boosting (ML)", "glm": "Poisson GLM"}[m.champion])
    if m.metrics:
        c[1].metric("Forecast error (WAPE)", f"{min(m.metrics['wape_ml'], m.metrics['wape_glm']):.1%}")
        c[2].metric("Naive method error", f"{m.metrics['wape_naive']:.1%}")
    c[3].metric("Price elasticity", f"{m.elasticity:.2f}", help="দাম ১% বাড়লে চাহিদা কত % কমে")
    hist = engine.sales[engine.sales["sku"] == sku].set_index("date")["units_sold"]
    hist_w = hist.resample("W").sum()
    start = pd.Timestamp(plan.order_date)
    fc = m.forecast_table(start, plan.selling_window_days, plan.selling_price).set_index("date")["forecast_units"]
    fc_w = fc.resample("W").sum()
    fig = go.Figure()
    fig.add_scatter(x=hist_w.index, y=hist_w.values, name="আসল বিক্রি (weekly)", line=dict(color=GREY, width=2))
    fig.add_scatter(x=fc_w.index, y=fc_w.values, name=f"AI forecast @ {money(plan.selling_price)}",
                    line=dict(color=BLUE, width=2))
    fig.update_layout(title="সাপ্তাহিক বিক্রি: অতীত ও ভবিষ্যৎ", yaxis_title="pcs / week")
    st.plotly_chart(style(fig, 420), width="stretch")

    prices = np.linspace(plan.selling_price * 0.7, plan.selling_price * 1.4, 30)
    dem = [m.predict(fc.index, p).sum() for p in prices]
    fig = go.Figure(go.Scatter(x=prices, y=dem, line=dict(color=BLUE, width=2), name="চাহিদা"))
    fig.update_layout(title="দাম বনাম season-এ মোট চাহিদা (Demand curve)", xaxis_title=f"Price ({C})",
                      yaxis_title="pcs", hovermode="closest")
    st.plotly_chart(style(fig), width="stretch")

# ------------------------------------------------------------------
# 3. Optimizer
# ------------------------------------------------------------------
with tabs[2]:
    st.header("🎯 AI Optimizer — সেরা Quantity ও দাম")
    c = st.columns(3)
    max_risk = c[0].slider("সর্বোচ্চ গ্রহণযোগ্য Loss Risk", 0.0, 0.5, 0.10, 0.01)
    objective = c[1].radio("লক্ষ্য", ["expected_profit", "cvar_5"],
                           format_func=lambda x: {"expected_profit": "সর্বোচ্চ গড় লাভ",
                                                  "cvar_5": "রক্ষণশীল (খারাপ অবস্থাতেও ভালো)"}[x])
    if c[2].button("Optimize চালাও", type="primary"):
        with st.spinner("হাজারো প্ল্যান পরীক্ষা হচ্ছে..."):
            best, grid = engine.optimize(plan, max_risk, objective, user=user)
        st.session_state["opt"] = (sku, best, grid)
    if st.session_state.get("opt") and st.session_state["opt"][0] == sku:
        _, best, grid = st.session_state["opt"]
        if best is None:
            st.error("এই ঝুঁকির সীমায় কোনো প্ল্যান পাওয়া যায়নি। সীমা বাড়াও।")
        else:
            k = st.columns(5)
            k[0].metric("Recommended Quantity", f"{best['quantity']:,.0f} pcs", f"{best['quantity'] - quantity:+,.0f}")
            k[1].metric("Best Selling Price", f"{C}{best['price']:,.2f}", f"{best['price'] - selling_price:+.2f}")
            k[2].metric("Expected Profit", money(best["expected_profit"]),
                        money(best["expected_profit"] - res["expected_profit"]))
            k[3].metric("Loss Risk", f"{best['loss_risk']:.1%}")
            k[4].metric("Selling Duration", f"{best['expected_selling_days']:.0f} days")
            piv = grid.pivot(index="quantity", columns="price", values=objective)
            fig = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index,
                                       colorscale=[[0, "#cce3fd"], [0.5, "#519ced"], [1, "#0e3d7e"]],
                                       colorbar=dict(title=C), hovertemplate="Price %{x}<br>Qty %{y}<br>%{z:,.0f}<extra></extra>"))
            fig.add_scatter(x=[best["price"]], y=[best["quantity"]], mode="markers", name="AI recommendation",
                            marker=dict(size=14, color=ORANGE, line=dict(color="#ffffff", width=2)))
            fig.update_layout(title="প্রতিটা দাম × quantity-তে লাভ", xaxis_title=f"Price ({C})",
                              yaxis_title="Quantity", hovermode="closest")
            st.plotly_chart(style(fig, 480), width="stretch")

# ------------------------------------------------------------------
# 4. What-if
# ------------------------------------------------------------------
with tabs[3]:
    st.header("⚡ What-if Scenarios")
    with st.expander("➕ নিজের scenario বানাও"):
        cc = st.columns(4)
        d = cc[0].number_input("বাড়তি shipping দেরি (days)", 0, 365, 15)
        ds = cc[1].number_input("চাহিদা পরিবর্তন (%)", -90, 300, 0) / 100
        cs = cc[2].number_input("খরচ পরিবর্তন (%)", -50, 300, 0) / 100
        fr = cc[3].number_input("Supplier fill rate (%)", 10, 100, 100) / 100
    scen = dict(SCENARIOS)
    scen["🧪 আমার scenario"] = {"extra_delay_days": d, "demand_shock": ds, "cost_shock": cs, "supplier_fill_rate": fr}
    if st.button("সব scenario চালাও", type="primary"):
        st.session_state["scen"] = (sku, engine.scenarios(plan, scen, user=user))
    if st.session_state.get("scen") and st.session_state["scen"][0] == sku:
        df = st.session_state["scen"][1]
        fig = go.Figure(go.Bar(y=df["scenario"], x=df["expected_profit"], orientation="h",
                               marker_color=[BLUE if v >= 0 else RED for v in df["profit_change_vs_base"]],
                               text=[money(v) for v in df["profit_change_vs_base"]], textposition="outside",
                               hovertemplate="%{y}<br>Profit %{x:,.0f}<extra></extra>"))
        fig.update_layout(title="প্রতিটা scenario-তে Expected Profit (লেবেল = base থেকে পরিবর্তন)",
                          yaxis=dict(autorange="reversed"), hovermode="closest")
        st.plotly_chart(style(fig, 460), width="stretch")
        show = df[["scenario", "expected_profit", "profit_change_vs_base", "loss_risk", "var_5",
                   "expected_leftover", "expected_lost_sales", "expected_selling_days"]]
        st.dataframe(show.style.format({"expected_profit": "{:,.0f}", "profit_change_vs_base": "{:+,.0f}",
                                        "loss_risk": "{:.1%}", "var_5": "{:,.0f}", "expected_leftover": "{:,.0f}",
                                        "expected_lost_sales": "{:,.0f}", "expected_selling_days": "{:.0f}"}),
                     hide_index=True, width="stretch")

# ------------------------------------------------------------------
# 5. Sensitivity
# ------------------------------------------------------------------
with tabs[4]:
    st.header("🌪 কোন বিষয়টা লাভকে সবচেয়ে বেশি প্রভাবিত করে?")
    if st.button("Sensitivity চালাও (প্রতিটা input ±২০%)", type="primary"):
        st.session_state["sens"] = (sku, engine.sensitivity(plan))
    if st.session_state.get("sens") and st.session_state["sens"][0] == sku:
        df = st.session_state["sens"][1].iloc[::-1]
        fig = go.Figure()
        fig.add_bar(y=df["factor"], x=df["low"], orientation="h", name="Input −20%", marker_color=ORANGE)
        fig.add_bar(y=df["factor"], x=df["high"], orientation="h", name="Input +20%", marker_color=BLUE)
        fig.update_layout(barmode="overlay", title="Expected profit-এ পরিবর্তন", xaxis_title=f"{C}",
                          hovermode="closest")
        st.plotly_chart(style(fig, 420), width="stretch")

# ------------------------------------------------------------------
# 6. Replenishment
# ------------------------------------------------------------------
with tabs[5]:
    st.header("📦 Continuous Replenishment (নিয়মিত চলা পণ্যের জন্য)")
    c = st.columns(2)
    sl = c[0].slider("Service level (stock শেষ না হওয়ার সম্ভাবনা)", 0.80, 0.995, 0.95, 0.005)
    oc = c[1].number_input(f"প্রতি অর্ডারের খরচ ({C})", 0.0, 1e6, 500.0)
    r = engine.replenishment(plan, sl, oc)
    k = st.columns(4)
    k[0].metric("Safety Stock", f"{r['safety_stock']:,} pcs")
    k[1].metric("Reorder Point", f"{r['reorder_point']:,} pcs", help="stock এই সংখ্যায় নামলে নতুন অর্ডার দাও")
    k[2].metric("Order Quantity (EOQ)", f"{r['eoq']:,} pcs")
    k[3].metric("Orders / year", r["orders_per_year"])
    st.caption(f"গড় দৈনিক চাহিদা {r['avg_daily_demand']} pcs · কার্যকর lead time {r['lead_time_days']} দিন · "
               f"বার্ষিক holding খরচ {money(r['annual_holding_cost'])}")

# ------------------------------------------------------------------
# 7. Portfolio
# ------------------------------------------------------------------
with tabs[6]:
    st.header("🗂 Portfolio — সব product এক নজরে")
    pr = st.slider("Loss risk সীমা", 0.0, 0.5, 0.10, 0.01, key="prisk")
    if st.button("সব product optimize করো", type="primary"):
        with st.spinner("সব product-এর জন্য AI প্ল্যান খোঁজা হচ্ছে..."):
            st.session_state["port"] = engine.portfolio(pr)
    if "port" in st.session_state:
        df = st.session_state["port"]
        k = st.columns(3)
        k[0].metric("বর্তমান মোট লাভ", money(df["current_profit"].sum()))
        k[1].metric("AI প্ল্যানে মোট লাভ", money(df["ai_profit"].sum()), money(df["uplift"].sum()))
        k[2].metric("দরকারি মোট capital", money(df["capital_needed"].sum()))
        st.dataframe(df.style.format({c: "{:,.0f}" for c in ["current_profit", "ai_profit", "capital_needed", "uplift",
                                                             "current_qty", "ai_qty"]} |
                                     {"current_loss_risk": "{:.1%}", "ai_loss_risk": "{:.1%}"}),
                     hide_index=True, width="stretch")
        st.download_button("⬇️ Portfolio Excel", build_excel({}, {}, portfolio=df, is_demo=is_demo),
                           "supplytwin_portfolio.xlsx")

# ------------------------------------------------------------------
# 8. AI Assistant
# ------------------------------------------------------------------
with tabs[7]:
    st.header("🤖 AI Assistant")
    st.caption("বাংলা বা English-এ প্রশ্ন করো। যেমন: “Jeans-এর shipping ১৫ দিন দেরি হলে কত ক্ষতি?” · "
               "“Sneaker কত pcs কিনলে ভালো?” · “T-shirt-এর reorder point কত?”")
    from supplytwin.assistant import Assistant
    if "assistant" not in st.session_state:
        st.session_state["assistant"] = Assistant(engine, user=user)
        st.session_state["chat"] = []
    for role, text in st.session_state["chat"]:
        st.chat_message(role).markdown(text)
    q = st.chat_input("প্রশ্ন লেখো...")
    if q:
        st.chat_message("user").markdown(q)
        with st.chat_message("assistant"), st.spinner("AI simulation চালাচ্ছে..."):
            ans = st.session_state["assistant"].ask(q)
            st.markdown(ans)
        st.session_state["chat"] += [("user", q), ("assistant", ans)]

# ------------------------------------------------------------------
# 9. Data
# ------------------------------------------------------------------
with tabs[8]:
    st.header("📁 Data")
    st.markdown("""
**Sales ফাইল** (CSV/Excel): `date, sku, units_sold, price` (+ ঐচ্ছিক `promo` 0/1) — প্রতিদিন প্রতি SKU এক row  
**Products ফাইল**: `sku, name, unit_cost, base_price, lead_time_days` (+ ঐচ্ছিক `category, lead_time_variability_days,
selling_window_days, freight_per_unit, duty_rate, salvage_price, moq`)  
নতুন SKU হলে আগে Products, তারপর Sales আপলোড করো। কমপক্ষে ১২০ দিনের sales দরকার, ১ বছর+ হলে ভালো।
""")
    c = st.columns(2)
    pf = c[0].file_uploader("Products ফাইল", type=["csv", "xlsx", "xls"])
    sf = c[1].file_uploader("Sales ফাইল", type=["csv", "xlsx", "xls"])
    if st.button("Import", type="primary", disabled=not (pf or sf)):
        try:
            engine.import_data(products=read_table(pf, pf.name) if pf else None,
                               sales=read_table(sf, sf.name) if sf else None)
            st.cache_data.clear()
            st.success("ডেটা import হয়েছে। AI model নতুন ডেটায় আবার train হবে।")
            st.rerun()
        except DataValidationError as e:
            st.error(str(e))
    st.subheader("Products")
    st.dataframe(products, hide_index=True, width="stretch")
    s = engine.sales
    st.subheader(f"Sales history — {len(s):,} rows, {s['date'].min().date()} থেকে {s['date'].max().date()}")
    st.download_button("⬇️ Sales template / বর্তমান ডেটা (CSV)", s.to_csv(index=False).encode(), "sales.csv")
    st.download_button("⬇️ Products template (CSV)", products.to_csv(index=False).encode(), "products.csv")

# ------------------------------------------------------------------
# 10. Audit
# ------------------------------------------------------------------
with tabs[9]:
    st.header("🧾 Audit log — কে, কখন, কী simulate করেছে")
    st.dataframe(engine.db.load_runs(300), hide_index=True, width="stretch")
