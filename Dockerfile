FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY supplytwin ./supplytwin
COPY api ./api
COPY app ./app
COPY .streamlit ./.streamlit
RUN useradd -m twin && mkdir -p /app/data && chown -R twin /app
USER twin
EXPOSE 8501 8000
# ডিফল্ট: dashboard। API-র জন্য docker-compose দেখো।
CMD ["streamlit", "run", "app/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]
