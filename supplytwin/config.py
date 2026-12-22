"""
Settings — সব configuration এখানে। Environment variable দিয়ে বদলানো যায় (.env ফাইল দেখো)।
"""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Database: ডিফল্ট SQLite (কিছু install লাগে না)। Production-এ PostgreSQL:
    #   postgresql+psycopg://user:pass@host:5432/supplytwin
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///data/supplytwin.db")
    # Dashboard login password (খালি থাকলে login ছাড়াই খোলে — শুধু নিজের কম্পিউটারে)
    app_password: str = os.getenv("APP_PASSWORD", "")
    # REST API key (খালি থাকলে API key ছাড়াই চলে — শুধু development-এ)
    api_key: str = os.getenv("API_KEY", "")
    # AI Assistant model (Anthropic Claude)
    ai_model: str = os.getenv("AI_MODEL", "claude-opus-5-5")
    currency: str = os.getenv("CURRENCY", "RM")
    default_simulations: int = int(os.getenv("DEFAULT_SIMULATIONS", "5000"))


settings = Settings()
