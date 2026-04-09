# 🤖 MeleteNova Agent Data Platform

An AI-powered, agent-based ERP data analysis system built by **MeleteNova Solutions Pvt Ltd**.  
Automates data cleaning, KPI analytics, ML forecasting, and dashboard generation — all driven by **Google Gemini AI**.

---

## 🧩 Pipeline Stages

| Stage | Agent | Output |
|-------|-------|--------|
| 1 | Data Preprocessing | `cleaned_sales.csv`, `cleaned_purchase.csv` |
| 2 | Analysis & KPIs | `kpis.json`, `summary.txt` |
| 3 | ML Preprocessing | `ml_ready_*.csv`, `scaler_*.pkl` |
| 4 | ML Model Training | `model_*.pkl`, `model_metrics_*.json` |
| 5 | Revenue Forecasting | `prediction_*.json`, `prediction_*.csv` |
| 6 | Dashboard & Visuals | `dashboard.html` |

---

## ⚙️ Setup

**1. Clone & install**
```bash
git clone https://github.com/MeleteNova/Data_Analysis_Agent.git
cd Data_Analysis_Agent
pip install -r requirements.txt
```

**2. Configure API key**
```bash
cp .env.example .env
# Open .env and add your Gemini API key
# Get one free at https://aistudio.google.com/app/apikey
```

**3. Add your data**  
Place your raw CSV file(s) in the `data/` folder. The pipeline auto-detects column roles — no hardcoded names required.

---

## ▶️ Running the Pipeline

```bash
# Full run (default)
python Agents/orchestrator_agent.py

# Common options
python Agents/orchestrator_agent.py --force              # re-run all stages
python Agents/orchestrator_agent.py --from 4             # start from Stage 4
python Agents/orchestrator_agent.py --dataset sales      # sales only
python Agents/orchestrator_agent.py --days 14            # 14-day forecast
python Agents/orchestrator_agent.py --group "HYDERABAD"  # one office only
```

---

## 📁 Project Structure

```
project-root/
├── Agents/               # All agent modules
├── data/                 # Put your raw CSV files here
├── output/               # Auto-created — all pipeline outputs
├── logs/                 # Auto-created — run logs
├── .env                  # Your API key (never commit)
└── requirements.txt
```

---

## 🔑 Requirements

- Python 3.10+
- Gemini API key (free tier works)
- Dependencies: `pip install -r requirements.txt`

---

## 📄 License

Proprietary — MeleteNova Solutions Pvt Ltd. All rights reserved.
