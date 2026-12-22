@echo off
REM Windows-এ double-click করে চালাও (প্রথমবার install হতে কয়েক মিনিট লাগবে)
cd /d %~dp0
if not exist .venv (
  python -m venv .venv
  .venv\Scripts\pip install -r requirements.txt
)
.venv\Scripts\streamlit run app\dashboard.py
