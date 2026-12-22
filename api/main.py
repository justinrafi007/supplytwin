"""
REST API — অন্য software (ERP, POS, Excel macro, mobile app) এই digital twin ব্যবহার করতে পারবে।
চালাও:  uvicorn api.main:app --port 8000      Docs: http://localhost:8000/docs
নিরাপত্তা: API_KEY env সেট করলে প্রতিটা request-এ header  X-API-Key: <key>  দিতে হবে।
"""
from __future__ import annotations
import hmac
import io
from dataclasses import fields
from typing import Optional

import pandas as pd
from fastapi import FastAPI, Depends, HTTPException, Header, UploadFile, File
from fastapi.responses import Response
from pydantic import BaseModel, Field

from supplytwin import __version__
from supplytwin.config import settings
from supplytwin.data import DataValidationError, read_table
from supplytwin.engine import TwinEngine
from supplytwin.schemas import PlanInput
from supplytwin.optimize import SCENARIOS
from supplytwin.report import build_excel

app = FastAPI(title="SupplyTwin API", version=__version__,
              description="AI Supply Chain Digital Twin — forecast, simulate, optimize.")
_engine: TwinEngine | None = None


def engine() -> TwinEngine:
    global _engine
    if _engine is None:
        _engine = TwinEngine()
    return _engine


def require_key(x_api_key: Optional[str] = Header(default=None)):
    if settings.api_key and not (x_api_key and hmac.compare_digest(x_api_key, settings.api_key)):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


class PlanRequest(BaseModel):
    sku: str
    overrides: dict = Field(default_factory=dict, description="PlanInput-এর যেকোনো field, যেমন {'quantity': 8000}")
    n_simulations: int = Field(default=5000, ge=200, le=50000)


class OptimizeRequest(PlanRequest):
    max_loss_risk: float = Field(default=0.10, ge=0, le=1)
    objective: str = Field(default="expected_profit", pattern="^(expected_profit|cvar_5)$")


class AskRequest(BaseModel):
    question: str


_PLAN_FIELDS = {f.name for f in fields(PlanInput)}


def _plan(req: PlanRequest) -> PlanInput:
    bad = set(req.overrides) - _PLAN_FIELDS
    if bad:
        raise HTTPException(422, f"Unknown plan fields: {sorted(bad)}")
    try:
        return engine().default_plan(req.sku, **req.overrides)
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/products", dependencies=[Depends(require_key)])
def products():
    return engine().products.to_dict("records")


@app.post("/data/upload", dependencies=[Depends(require_key)])
async def upload(kind: str, file: UploadFile = File(...)):
    """kind = 'sales' বা 'products'. CSV বা Excel।"""
    if kind not in ("sales", "products"):
        raise HTTPException(422, "kind must be 'sales' or 'products'")
    try:
        df = read_table(io.BytesIO(await file.read()), file.filename or "")
        engine().import_data(**{kind: df})
    except DataValidationError as e:
        raise HTTPException(422, str(e))
    return {"rows": len(df), "kind": kind}


@app.get("/forecast/{sku}", dependencies=[Depends(require_key)])
def forecast(sku: str, days: int = 90, price: Optional[float] = None):
    try:
        m = engine().model(sku)
        p = price or engine().product(sku)["base_price"]
    except KeyError as e:
        raise HTTPException(404, str(e))
    df = m.forecast_table(pd.Timestamp.today().normalize(), days, p)
    return {"sku": sku, "price": p, "model": m.champion, "elasticity": m.elasticity, "backtest": m.metrics,
            "forecast": [{"date": str(d.date()), "units": round(float(u), 2)} for d, u in zip(df.date, df.forecast_units)]}


@app.post("/simulate", dependencies=[Depends(require_key)])
def simulate(req: PlanRequest):
    plan = _plan(req)
    return {"inputs": plan.to_dict(), "result": engine().simulate(plan, n=req.n_simulations, user="api").summary()}


@app.post("/optimize", dependencies=[Depends(require_key)])
def optimize(req: OptimizeRequest):
    plan = _plan(req)
    best, _ = engine().optimize(plan, req.max_loss_risk, req.objective, user="api")
    if best is None:
        raise HTTPException(404, "No plan meets this risk limit")
    return {"recommended": best}


@app.post("/scenarios", dependencies=[Depends(require_key)])
def scenarios(req: PlanRequest):
    return engine().scenarios(_plan(req), user="api").to_dict("records")


@app.get("/scenarios/library", dependencies=[Depends(require_key)])
def scenario_library():
    return SCENARIOS


@app.post("/replenishment", dependencies=[Depends(require_key)])
def replenishment(req: PlanRequest, service_level: float = 0.95):
    return engine().replenishment(_plan(req), service_level)


@app.get("/portfolio", dependencies=[Depends(require_key)])
def portfolio(max_loss_risk: float = 0.10):
    return engine().portfolio(max_loss_risk).to_dict("records")


@app.post("/report", dependencies=[Depends(require_key)])
def report(req: PlanRequest):
    plan = _plan(req)
    e = engine()
    r = e.simulate(plan, n=req.n_simulations, user="api").summary()
    best, _ = e.optimize(plan, user="api")
    xlsx = build_excel(plan.to_dict(), r, e.scenarios(plan, user="api"), best, e.sensitivity(plan))
    return Response(xlsx, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="supplytwin_{req.sku}.xlsx"'})


@app.post("/assistant", dependencies=[Depends(require_key)])
def assistant(req: AskRequest):
    from supplytwin.assistant import Assistant
    return {"answer": Assistant(engine(), user="api").ask(req.question)}


@app.get("/audit", dependencies=[Depends(require_key)])
def audit(limit: int = 100):
    return engine().db.load_runs(limit).to_dict("records")
