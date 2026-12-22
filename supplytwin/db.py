"""
Database — products, sales history, আর প্রতিটা simulation-এর audit log সংরক্ষণ করে।
ডিফল্ট SQLite; DATABASE_URL দিয়ে PostgreSQL-এ চলে (কোড বদলাতে হয় না)।
"""
from __future__ import annotations
import json
import os
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import (create_engine, MetaData, Table, Column, Integer, String, Float, Date,
                        DateTime, Text, select, delete, insert)

from .config import settings

metadata = MetaData()

products_table = Table(
    "products", metadata,
    Column("sku", String(64), primary_key=True),
    Column("name", String(200)), Column("category", String(100)),
    Column("unit_cost", Float), Column("base_price", Float),
    Column("lead_time_days", Integer), Column("lead_time_variability_days", Integer),
    Column("selling_window_days", Integer), Column("freight_per_unit", Float),
    Column("duty_rate", Float), Column("salvage_price", Float), Column("moq", Integer),
)

sales_table = Table(
    "sales", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("sku", String(64), index=True), Column("date", Date, index=True),
    Column("units_sold", Float), Column("price", Float), Column("promo", Integer),
)

runs_table = Table(
    "scenario_runs", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True)),
    Column("user", String(100)), Column("action", String(50)), Column("sku", String(64)),
    Column("inputs", Text), Column("results", Text),
)


class Database:
    def __init__(self, url: str | None = None):
        url = url or settings.database_url
        if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
            os.makedirs(os.path.dirname(url.replace("sqlite:///", "")) or ".", exist_ok=True)
        self.engine = create_engine(url, future=True)
        metadata.create_all(self.engine)

    # ---- products ----
    def save_products(self, df: pd.DataFrame):
        cols = [c.name for c in products_table.columns]
        with self.engine.begin() as con:
            for rec in df[[c for c in cols if c in df.columns]].to_dict("records"):
                con.execute(delete(products_table).where(products_table.c.sku == rec["sku"]))
                con.execute(insert(products_table).values(**rec))

    def load_products(self) -> pd.DataFrame:
        with self.engine.connect() as con:
            return pd.read_sql(select(products_table), con)

    # ---- sales ----
    def save_sales(self, df: pd.DataFrame, replace_skus: bool = True):
        """একই SKU-র পুরনো ডেটা মুছে নতুনটা রাখে (replace_skus=True)।"""
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        with self.engine.begin() as con:
            if replace_skus:
                con.execute(delete(sales_table).where(sales_table.c.sku.in_(df["sku"].unique().tolist())))
            con.execute(insert(sales_table), df[["sku", "date", "units_sold", "price", "promo"]].to_dict("records"))

    def load_sales(self) -> pd.DataFrame:
        with self.engine.connect() as con:
            df = pd.read_sql(select(sales_table), con)
        df["date"] = pd.to_datetime(df["date"])
        return df.drop(columns=["id"])

    # ---- audit log ----
    def log_run(self, action: str, sku: str, inputs: dict, results: dict, user: str = "system"):
        with self.engine.begin() as con:
            con.execute(insert(runs_table).values(
                created_at=datetime.now(timezone.utc), user=user, action=action, sku=sku,
                inputs=json.dumps(inputs, default=str, ensure_ascii=False),
                results=json.dumps(results, default=str, ensure_ascii=False)))

    def load_runs(self, limit: int = 200) -> pd.DataFrame:
        with self.engine.connect() as con:
            return pd.read_sql(select(runs_table).order_by(runs_table.c.id.desc()).limit(limit), con)

    def is_empty(self) -> bool:
        return self.load_products().empty
