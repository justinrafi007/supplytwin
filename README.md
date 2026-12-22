# SupplyTwin: AI Supply Chain Digital Twin

A virtual copy of a trading business. Before buying stock, you can estimate profit, loss risk, the order quantity and selling price to choose, and the effect of a shipping delay.

[বাংলা README](README_bn.md)

> The first run loads **synthetic demo data**. Upload your own data before making real decisions.

## Features

- **Demand forecasting**: Gradient Boosting and Poisson GLM per product, selected by a 90-day backtest
- **Monte Carlo simulation**: shipping delay, demand, exchange rate and supplier shortfall
- **Risk metrics**: expected profit, loss probability, VaR, CVaR, ROI, stock-out probability
- **Optimizer**: searches quantity and price pairs within a risk limit
- **What-if and sensitivity analysis**: ready-made and custom scenarios, tornado chart
- **Replenishment**: safety stock, reorder point, EOQ
- **AI assistant**: asks Claude, which runs the simulations to answer (optional API key)
- **Data import and reports**: CSV/Excel upload, Excel export, audit log
- **REST API**: FastAPI, documented at `/docs`

## Tech stack

Python, scikit-learn, NumPy, pandas, SciPy, Streamlit, Plotly, FastAPI, SQLAlchemy, SQLite/PostgreSQL, Docker

## Run locally

Requires Python 3.10+.

```sh
pip install -r requirements.txt
streamlit run app/dashboard.py          # dashboard: http://localhost:8501
uvicorn api.main:app --port 8000        # API: http://localhost:8000/docs
```

With Docker: `cp .env.example .env`, set the passwords, then `docker compose up -d`.

## Tests

```sh
pip install -r requirements-dev.txt
pytest -q
```

## Limitations

- Results depend on the quality of the data and assumptions.
- Products are simulated independently (no cannibalization).
- One order per simulation; dashboard login is a single shared password.
