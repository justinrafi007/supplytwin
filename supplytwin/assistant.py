"""
AI Assistant — বাংলা বা English-এ প্রশ্ন করো, AI নিজে simulation চালিয়ে উত্তর দেবে।
যেমন: "Jeans-এর shipping ১৫ দিন দেরি হলে কত ক্ষতি হবে?"

কীভাবে কাজ করে:
  • Claude (Anthropic) model-কে কিছু "tool" দেওয়া হয় (simulate, what-if, optimize ...)।
  • প্রশ্ন বুঝে Claude ঠিক tool ডাকে, আমাদের Digital Twin সেটা চালায়, ফলাফল দেখে Claude উত্তর লেখে।
  • তাই সংখ্যাগুলো AI বানায় না — সব আসে আমাদের simulation থেকে।

Setup: `ant auth login` (বা ANTHROPIC_API_KEY env variable)।
Key না থাকলে একটা সহজ offline মোড চলে (শুধু shipping দেরির প্রশ্ন বোঝে)।
"""
from __future__ import annotations
import json
import re

from .config import settings
from .engine import TwinEngine

SYSTEM_PROMPT = """You are the AI analyst inside "SupplyTwin", a supply chain digital twin used by a retail/trading company.
You answer business questions about purchasing, pricing, inventory and supply risk.

Rules:
- Get every number from the tools. Never invent profits, risks or quantities. If a tool cannot answer, say so.
- Start from get_plan for the product, then change only what the question asks about.
- Reply in the user's language. If they write Bangla or Banglish, reply in Bangla (technical terms may stay in English).
- Lead with the direct answer (the number they asked for), then 2-4 short bullets of why and what to do.
- Currency is {currency}. Round money to whole units and percentages to one decimal.
- Mention once that results depend on the sales data and assumptions loaded in the system.
"""

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def _fmt(r: dict) -> dict:
    keys = ["expected_profit", "loss_risk", "var_5", "cvar_5", "sellout_probability", "stockout_probability",
            "expected_lost_sales", "expected_leftover", "expected_selling_days", "expected_arrival_day", "roi"]
    return {k: round(float(r[k]), 4) for k in keys if k in r}


def build_tools(engine: TwinEngine, user: str = "assistant"):
    """Claude-এর জন্য tool গুলো তৈরি করে (engine-এর সাথে যুক্ত)।"""
    from anthropic import beta_tool

    @beta_tool
    def list_products() -> str:
        """List all products (SKU, name, unit cost, base selling price, lead time) in the digital twin."""
        cols = ["sku", "name", "category", "unit_cost", "base_price", "lead_time_days", "moq"]
        return engine.products[cols].to_json(orient="records")

    @beta_tool
    def get_plan(sku: str) -> str:
        """Get the default purchase plan for a product: quantity, prices, lead time, costs and demand forecast assumptions.

        Args:
            sku: Product SKU, e.g. JEANS-001. Use list_products to find SKUs.
        """
        plan = engine.default_plan(sku)
        m = engine.model(sku)
        return json.dumps({"plan": plan.to_dict(), "price_elasticity": round(m.elasticity, 2),
                           "forecast_model": m.champion, "backtest": m.metrics}, default=str)

    @beta_tool
    def simulate_plan(sku: str, quantity: int = 0, selling_price: float = 0, purchase_price: float = 0,
                      lead_time_days: int = 0, extra_delay_days: int = 0, demand_shock: float = 0,
                      cost_shock: float = 0, supplier_fill_rate: float = 1.0) -> str:
        """Run a Monte Carlo simulation of a purchase plan and compare it with the default (base) plan.
        Leave a number at 0 to keep the default value.

        Args:
            sku: Product SKU.
            quantity: Units to buy (0 = default).
            selling_price: Selling price per unit (0 = default).
            purchase_price: Purchase cost per unit (0 = default).
            lead_time_days: Normal shipping time in days (0 = default).
            extra_delay_days: Additional shipping delay in days for a what-if, e.g. 15.
            demand_shock: Demand change as a fraction, e.g. -0.2 for 20% lower demand.
            cost_shock: Purchase cost change as a fraction, e.g. 0.1 for 10% higher cost.
            supplier_fill_rate: Average share of the order the supplier delivers, e.g. 0.9.
        """
        base = engine.default_plan(sku)
        changes = {k: v for k, v in dict(quantity=quantity, selling_price=selling_price,
                                         purchase_price=purchase_price, lead_time_days=lead_time_days).items() if v}
        base = base.with_changes(**changes)
        plan = base.with_changes(extra_delay_days=extra_delay_days, demand_shock=demand_shock,
                                 cost_shock=cost_shock, supplier_fill_rate=supplier_fill_rate)
        b = engine.simulate(base, n=3000, user=user).summary()
        r = engine.simulate(plan, n=3000, user=user).summary() if plan != base else b
        return json.dumps({"base_plan": _fmt(b), "this_plan": _fmt(r),
                           "profit_change": round(r["expected_profit"] - b["expected_profit"], 2),
                           "inputs": plan.to_dict()}, default=str)

    @beta_tool
    def optimize(sku: str, max_loss_risk: float = 0.10, objective: str = "expected_profit") -> str:
        """Find the best purchase quantity and selling price for a product.

        Args:
            sku: Product SKU.
            max_loss_risk: Highest acceptable probability of making a loss, e.g. 0.1.
            objective: "expected_profit" (highest average profit) or "cvar_5" (best profit in the worst 5% of cases, conservative).
        """
        plan = engine.default_plan(sku)
        best, _ = engine.optimize(plan, max_loss_risk, objective, user=user)
        if best is None:
            return json.dumps({"result": "No plan meets this risk limit."})
        return json.dumps({"recommended_quantity": best["quantity"], "recommended_price": best["price"],
                           **_fmt(best)})

    @beta_tool
    def replenishment(sku: str, service_level: float = 0.95) -> str:
        """Safety stock, reorder point and economic order quantity (EOQ) for continuous replenishment.

        Args:
            sku: Product SKU.
            service_level: Target probability of not running out during lead time, e.g. 0.95.
        """
        return json.dumps(engine.replenishment(engine.default_plan(sku), service_level))

    return [list_products, get_plan, simulate_plan, optimize, replenishment]


class Assistant:
    def __init__(self, engine: TwinEngine, user: str = "assistant"):
        self.engine = engine
        self.user = user
        self.history: list[dict] = []     # শুধু প্রশ্ন আর চূড়ান্ত উত্তর রাখা হয়

    def ask(self, question: str) -> str:
        try:
            import anthropic
            client = anthropic.Anthropic()
        except Exception:
            return self._offline(question)
        try:
            runner = client.beta.messages.tool_runner(
                model=settings.ai_model,
                max_tokens=16000,
                system=SYSTEM_PROMPT.format(currency=settings.currency),
                tools=build_tools(self.engine, self.user),
                messages=self.history + [{"role": "user", "content": question}],
                output_config={"effort": "medium"},
                # Claude কোনো প্রশ্নে refuse করলে নিজে থেকে অন্য model-এ চেষ্টা করে
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                max_iterations=12,
            )
            final = runner.until_done()
        except anthropic.AuthenticationError:
            return self._offline(question, note="(AI key কাজ করছে না — offline মোডে উত্তর)")
        except TypeError as e:
            if "authentication" not in str(e):
                raise
            return self._offline(question, note="(AI key সেট করা নেই — offline মোডে উত্তর)")
        except anthropic.RateLimitError:
            return "AI এখন ব্যস্ত (rate limit)। একটু পরে আবার চেষ্টা করো।"
        except anthropic.APIStatusError as e:
            return f"AI service error ({e.status_code})। পরে আবার চেষ্টা করো।"
        except anthropic.APIConnectionError:
            return self._offline(question, note="(AI server-এ যাওয়া যাচ্ছে না — offline মোডে উত্তর)")
        if final.stop_reason == "refusal":
            return "এই প্রশ্নের উত্তর AI দিতে পারছে না। অন্যভাবে জিজ্ঞেস করে দেখো।"
        text = "\n".join(b.text for b in final.content if b.type == "text").strip()
        self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
        self.history = self.history[-20:]
        return text

    # ------------------------------------------------------------
    # Offline fallback: AI key ছাড়াই সহজ প্রশ্ন বোঝে
    # ------------------------------------------------------------
    def _offline(self, question: str, note: str = "(AI key নেই — offline মোড)") -> str:
        q = question.translate(_BN_DIGITS).lower()
        skus = self.engine.products["sku"].tolist()
        names = dict(zip(self.engine.products["sku"], self.engine.products["name"].str.lower()))
        sku = next((s for s in skus if s.lower() in q or s.split("-")[0].lower() in q
                    or any(w in q for w in names[s].split() if len(w) > 3)), skus[0])
        days = re.search(r"(\d+)\s*(দিন|din|day)", q)
        delay = int(days.group(1)) if days else 15
        plan = self.engine.default_plan(sku)
        base = self.engine.simulate(plan, n=3000, user=self.user)
        late = self.engine.simulate(plan.with_changes(extra_delay_days=delay), n=3000, user=self.user)
        c = settings.currency
        return (f"{note}\n\n**{sku}**: shipping {delay} দিন দেরি হলে গড় লাভ "
                f"{c}{base.expected_profit:,.0f} থেকে {c}{late.expected_profit:,.0f} হবে "
                f"(পরিবর্তন {c}{late.expected_profit - base.expected_profit:,.0f})।\n"
                f"- Loss risk: {base.loss_risk:.1%} → {late.loss_risk:.1%}\n"
                f"- খারাপ ৫% অবস্থায় লাভ: {c}{base.var_5:,.0f} → {c}{late.var_5:,.0f}\n"
                f"- গড়ে বেঁচে যাওয়া মাল: {base.expected_leftover:,.0f} → {late.expected_leftover:,.0f} pcs\n\n"
                f"পূর্ণ AI উত্তরের জন্য `ant auth login` চালাও বা ANTHROPIC_API_KEY সেট করো।")
