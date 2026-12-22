# 📦 SupplyTwin — AI Supply Chain Digital Twin (v1.0)

ব্যবসার একটা **virtual copy**। মাল কেনার আগেই দেখা যায়: কত লাভ হবে, ক্ষতির ঝুঁকি কত, কত pcs কিনলে আর কত দামে বেচলে সবচেয়ে ভালো, আর shipping দেরি হলে কী হবে।

> ⚠️ প্রথমবার চালালে **SYNTHETIC (বানানো) demo ডেটা** লোড হয়। আসল সিদ্ধান্তের আগে Data tab-এ নিজের ডেটা আপলোড করো।

---

## ১. কী কী আছে (Features)

| অংশ | কী করে |
|---|---|
| 🔮 **AI Demand Forecast** | প্রতিটা product-এর জন্য দুইটা AI model (Gradient Boosting ও Poisson GLM) train হয়। শেষ ৯০ দিন লুকিয়ে রেখে পরীক্ষা (backtest) করে যেটা ভালো সেটা বেছে নেয়। Season, সপ্তাহের দিন, promo, trend, আর দামের প্রভাব (price elasticity) শেখে। |
| 🎲 **Monte Carlo Simulation** | ৫,০০০+ সম্ভাব্য ভবিষ্যৎ: শিপিং দেরি, বাজার চাহিদা, দৈনিক বিক্রি, মুদ্রার দাম, supplier কম মাল পাঠানো — সব random। |
| 📊 **Risk মাপ** | Expected profit, Loss risk, VaR (খারাপ ৫%), CVaR, ROI, sell-out ও stock-out সম্ভাবনা, হারানো বিক্রি, বেঁচে যাওয়া মাল, বিক্রি শেষ হতে কত দিন |
| 🎯 **AI Optimizer** | হাজারো (quantity × দাম) জোড়া পরীক্ষা করে ঝুঁকির সীমার মধ্যে সেরা প্ল্যান। "সর্বোচ্চ লাভ" বা "রক্ষণশীল" লক্ষ্য। Heatmap-এ দেখায়। |
| ⚡ **What-if** | তৈরি ৯টা scenario (১৫/৩০ দিন দেরি, চাহিদা ±২০%, খরচ +১০%, FX, supplier সমস্যা, worst case) + নিজের scenario |
| 🌪 **Sensitivity** | কোন বিষয় লাভকে সবচেয়ে বেশি প্রভাবিত করে (Tornado chart) |
| 📦 **Replenishment** | নিয়মিত পণ্যের জন্য Safety stock, Reorder point, EOQ |
| 🗂 **Portfolio** | সব product একসাথে: বর্তমান প্ল্যান বনাম AI প্ল্যান, মোট capital |
| 🤖 **AI Assistant** | বাংলা/English-এ প্রশ্ন। Claude AI নিজে simulation চালিয়ে উত্তর দেয় — সংখ্যা বানায় না। |
| 📁 **Data import** | CSV/Excel আপলোড, ভুল থাকলে বাংলায় কারণ দেখায় |
| 🧾 **Audit log** | কে, কখন, কী simulate করেছে — সব database-এ |
| 📄 **Excel report** | management-এর জন্য এক ক্লিকে |
| 🔌 **REST API** | ERP/POS/অন্য software থেকে ব্যবহার (`/docs` এ সব endpoint) |
| 🔐 **নিরাপত্তা** | Dashboard password, API key, non-root Docker |
| 🗄 **Database** | ডিফল্ট SQLite; production-এ PostgreSQL |

---

## ২. চালানোর নিয়ম

### সবচেয়ে সহজ (নিজের কম্পিউটারে)
Python 3.10+ install থাকতে হবে।
- **Windows**: `start_windows.bat` double-click
- **Mac/Linux**: `./start_mac_linux.sh`

ব্রাউজারে খোলো: http://localhost:8501

### হাতে চালানো
```
pip install -r requirements.txt
streamlit run app/dashboard.py          # Dashboard
uvicorn api.main:app --port 8000        # REST API (ঐচ্ছিক) → http://localhost:8000/docs
```

### Company server-এ (Docker)
```
cp .env.example .env      # তারপর .env-এ password গুলো বদলাও
docker compose up -d
```
এতে PostgreSQL + Dashboard + API তিনটাই চালু হয়। AWS/Azure/যেকোনো Linux server-এ একই কমান্ড।

### AI Assistant চালু করা
Anthropic account থেকে key নিয়ে `.env`-এ `ANTHROPIC_API_KEY=` দাও (বা terminal-এ `ant auth login`)।
Key ছাড়া assistant একটা সহজ offline মোডে চলে (শুধু shipping দেরির প্রশ্ন বোঝে)।
খরচ: প্রতি প্রশ্নে সাধারণত কয়েক সেন্ট (Claude Opus 5.5)।

### Test
```
pip install -r requirements-dev.txt
pytest -q
```

---

## ৩. নিজের ডেটা দেওয়া

**Products ফাইল** (প্রতি product এক row):

| column | মানে | দরকারি? |
|---|---|---|
| sku | product code | ✅ |
| name | নাম | ✅ |
| unit_cost | কেনার দাম / pc | ✅ |
| base_price | স্বাভাবিক বিক্রির দাম | ✅ |
| lead_time_days | শিপিং সময় | ✅ |
| category, lead_time_variability_days, selling_window_days, freight_per_unit, duty_rate (০.১ = ১০%), salvage_price, moq | | ঐচ্ছিক |

**Sales ফাইল** (প্রতিদিন প্রতি SKU এক row): `date, sku, units_sold, price` (+ ঐচ্ছিক `promo` = 0/1)
কমপক্ষে ১২০ দিন, ভালো ফলের জন্য ১–২ বছরের ডেটা দাও। Format দেখতে `data/SAMPLE_*.csv` খোলো।

---

## ৪. ফোল্ডার structure

```
supplytwin/        মূল engine
  data.py          ডেটা পড়া, যাচাই, demo ডেটা
  forecast.py      AI demand forecast
  simulation.py    Monte Carlo
  optimize.py      Optimizer, sensitivity, scenario, replenishment
  engine.py        সব একসাথে জোড়া (dashboard/API/assistant এটাই ব্যবহার করে)
  assistant.py     Claude AI assistant
  db.py            Database
  report.py        Excel report
app/dashboard.py   Web dashboard
api/main.py        REST API
tests/             Automatic tests
```

---

## ৫. সীমাবদ্ধতা (সৎভাবে)

- ফলাফল ডেটা আর assumptions-এর মতোই ভালো। Holding cost, clearance দাম, season-এর দৈর্ঘ্য তোমার আসল সংখ্যা দিয়ে বসাও।
- এখন প্রতিটা product আলাদাভাবে হিসাব হয় — একটা product-এর দাম কমালে অন্যটার বিক্রি কমে (cannibalization), সেটা ধরা হয় না।
- একসাথে একটা অর্ডার (season buy) simulate হয়; একাধিক ধাপে অর্ডার দেওয়া (multi-order) এখনো নেই।
- Login এখন একটা shared password; বড় কোম্পানিতে SSO (Google/Microsoft login) ও role (admin/viewer) যোগ করা উচিত।

## ৬. পরের ধাপ (Roadmap)
1. আসল ডেটা দিয়ে model যাচাই
2. Multi-warehouse ও multi-order simulation (SimPy)
3. SSO login ও role-based access
4. ERP integration (Odoo/SAP/Shopify থেকে স্বয়ংক্রিয় ডেটা)
5. Reinforcement Learning দিয়ে চলমান reorder সিদ্ধান্ত
