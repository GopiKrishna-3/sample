"""
app.py — FastAPI Orchestrator
==============================
Single entry point for the entire ML pipeline.

Flow:
  1. User uploads a CSV file via POST /upload
  2. Orchestrator saves it to data/ folder
  3. Runs all agents in sequence with live progress via GET /status
  4. Results (dashboard link, KPIs, forecast, summary) returned via GET /results

Run:
  pip install fastapi uvicorn python-multipart
  uvicorn app:app --reload --port 8000

Then open:
  http://localhost:8000          ← Upload UI
  http://localhost:8000/docs     ← API docs
"""

import os
import sys
import json
import shutil
import traceback
import threading
from pathlib   import Path
from datetime  import datetime
from fastapi   import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from typing import List
from fastapi import UploadFile, File

# ─────────────────────────────────────────────────────────────
#  PROJECT PATHS
# ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR     = PROJECT_ROOT / "data"
OUTPUT_DIR   = PROJECT_ROOT / "output"
AGENTS_DIR   = PROJECT_ROOT / "Agents"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Add project root + Agents folder to path
for p in [str(PROJECT_ROOT), str(AGENTS_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ─────────────────────────────────────────────────────────────
#  PIPELINE STATE  (in-memory, per-server-run)
# ─────────────────────────────────────────────────────────────
pipeline_state = {
    "status":     "idle",   # idle | running | done | error
    "progress":   0,        # 0-100
    "steps":      [],       # list of {name, status, message, time}
    "error":      None,
    "filename":   None,
    "started_at":  None,
    "finished_at": None,
}

PIPELINE_STEPS = [
    "Data Preprocessing",
    "Analysis & KPI Computation",
    "ML Preprocessing",
    "ML Model Training",
    "Sales Forecasting",
    "Dashboard & Visualizations",
]


def reset_state(filename: str):
    pipeline_state.update({
        "status":     "running",
        "progress":   0,
        "steps":      [],
        "error":      None,
        "filename":   filename,
        "started_at": datetime.now().isoformat(),
        "finished_at": None,
    })


def log_step(name: str, status: str, message: str = ""):
    """status: running | done | error"""
    for step in pipeline_state["steps"]:
        if step["name"] == name:
            step["status"]  = status
            step["message"] = message
            step["time"]    = datetime.now().strftime("%H:%M:%S")
            return
    pipeline_state["steps"].append({
        "name":    name,
        "status":  status,
        "message": message,
        "time":    datetime.now().strftime("%H:%M:%S"),
    })


def update_progress(pct: int):
    pipeline_state["progress"] = pct


# ─────────────────────────────────────────────────────────────
#  ORCHESTRATOR — runs all agents in sequence
# ─────────────────────────────────────────────────────────────
def run_pipeline():
    """
    Runs all 6 stages in sequence using the updated agent APIs.
    """
    try:

        # ── STAGE 1: Data Preprocessing ─────────────────
        log_step("Data Preprocessing", "running")
        update_progress(5)
        try:
            from Agents.data_preprocessing_agent import (
                load_data, preprocess, save_cleaned_data
            )
            sales_df, purchase_df = load_data()

            if sales_df is not None:
                cleaned_sales = preprocess(sales_df, dataset_name="sales")
                save_cleaned_data(cleaned_sales, "cleaned_sales.csv")

            if purchase_df is not None:
                cleaned_purchase = preprocess(purchase_df, dataset_name="purchase")
                save_cleaned_data(cleaned_purchase, "cleaned_purchase.csv")

            if sales_df is None and purchase_df is None:
                raise RuntimeError("No CSV files found in data/ — nothing to preprocess.")

            row_count = (len(sales_df) if sales_df is not None else 0) + \
                        (len(purchase_df) if purchase_df is not None else 0)
            log_step("Data Preprocessing", "done", f"{row_count:,} rows cleaned & saved")
            update_progress(20)
        except Exception as e:
            log_step("Data Preprocessing", "error", str(e))
            raise

        # ── STAGE 2: Analysis & KPI Computation ─────────
        log_step("Analysis & KPI Computation", "running")
        update_progress(22)
        try:
            from Agents.analysis_summary_agent import main as analysis_main
            analysis_main()

            kpi_path  = OUTPUT_DIR / "kpis.json"
            kpi_count = 0
            if kpi_path.exists():
                kpis = json.loads(kpi_path.read_text(encoding="utf-8"))
                kpi_count = sum(
                    len(v) if isinstance(v, dict) else 1
                    for v in kpis.values()
                )
            log_step("Analysis & KPI Computation", "done",
                     f"{kpi_count} KPIs computed — kpis.json & summary.txt saved")
            update_progress(38)
        except Exception as e:
            log_step("Analysis & KPI Computation", "error", str(e))
            raise

        # ── STAGE 3: ML Preprocessing ───────────────────
        log_step("ML Preprocessing", "running")
        update_progress(25)
        try:
            from Agents.ml_preprocessing_agent import run_pipeline as mlprep_run
            mlprep_run(dataset="sales", mode="train")
            if (OUTPUT_DIR / "cleaned_purchase.csv").exists():
                mlprep_run(dataset="purchase", mode="train")
            log_step("ML Preprocessing", "done", "Features engineered & scaled")
            update_progress(42)
        except Exception as e:
            log_step("ML Preprocessing", "error", str(e))
            raise

        # ── STAGE 4: ML Model Training ──────────────────
        log_step("ML Model Training", "running")
        update_progress(45)
        try:
            from Agents.ml_training_agent import run_pipeline as train_run
            results = train_run(dataset="sales")
            if (OUTPUT_DIR / "cleaned_purchase.csv").exists():
                train_run(dataset="purchase")
            r2   = results.get("metrics", {}).get("test_r2", 0) if results else 0
            mape = results.get("metrics", {}).get("mape", 0)    if results else 0
            log_step("ML Model Training", "done",
                     f"R²={r2:.3f}  MAPE={mape:.1f}%" if r2 else "Model trained & saved")
            update_progress(65)
        except Exception as e:
            log_step("ML Model Training", "error", str(e))
            raise

        # ── STAGE 5: Sales Forecasting ──────────────────
        log_step("Sales Forecasting", "running")
        update_progress(70)
        try:
            from Agents.ml_prediction_agent import run_pipeline as pred_run
            pred_run(dataset="sales", n_days=90)
            if (OUTPUT_DIR / "model_purchase.pkl").exists():
                pred_run(dataset="purchase", n_days=90)
            log_step("Sales Forecasting", "done", "3-month forecast generated")
            update_progress(85)
        except Exception as e:
            log_step("Sales Forecasting", "error", str(e))
            raise

        # ── STAGE 6: Dashboard & Visualizations ─────────
        log_step("Dashboard & Visualizations", "running")
        update_progress(88)
        try:
            from Agents.visualization_agent import (
                load_all_data, detect_features, make_sections,
                smart_chart_selection, build_html, apply_theme,
                llm_decide_chart_types
            )
            apply_theme()
            data           = load_all_data()
            features       = detect_features(data)
            chart_type_map = llm_decide_chart_types(data, features)
            sections       = make_sections(data, features, chart_type_map)
            sections       = smart_chart_selection(data, features, sections)

            for s in sections:
                if s["id"] == "kpi-summary":
                    s["b64_img"] = ""
                    continue
                try:
                    s["b64_img"] = s["fn"](data) or ""
                except Exception as render_err:
                    s["b64_img"] = ""
                    print(f"  ✗  Chart render failed [{s['id']}]: {render_err}")

            html = build_html(sections, data)
            (OUTPUT_DIR / "dashboard.html").write_text(html, encoding="utf-8")
            log_step("Dashboard & Visualizations", "done", "dashboard.html ready")
            update_progress(100)
        except Exception as e:
            log_step("Dashboard & Visualizations", "error", str(e))
            raise

        # ── ALL DONE ─────────────────────────────────────
        pipeline_state["status"]      = "done"
        pipeline_state["progress"]    = 100
        pipeline_state["finished_at"] = datetime.now().isoformat()

    except Exception as e:
        pipeline_state["status"]      = "error"
        pipeline_state["progress"]    = 100
        pipeline_state["error"]       = f"{type(e).__name__}: {str(e)}\n\n{traceback.format_exc()}"
        pipeline_state["finished_at"] = datetime.now().isoformat()


# ─────────────────────────────────────────────────────────────
#  FASTAPI APP
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Sales Pipeline API",
    description="Upload a CSV → runs all ML agents → returns dashboard + KPIs",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve output folder as static files (for dashboard.html)
if OUTPUT_DIR.exists():
    app.mount("/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output")


# ─────────────────────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def home():
    """Upload UI — open this in your browser."""
    return HTMLResponse(content=UPLOAD_UI_HTML)


@app.post("/upload")
async def upload_csv(files: List[UploadFile] = File(...)):
    if len(files) != 2:
        raise HTTPException(status_code=400, detail="Please upload exactly 2 files.")

    for file in files:
        if not file.filename.endswith(".csv") and not file.filename.endswith(".xlsx"):
            raise HTTPException(
                status_code=400,
                detail=f"'{file.filename}' is not supported. Only .csv and .xlsx files are accepted."
            )

    if pipeline_state["status"] == "running":
        raise HTTPException(status_code=409, detail="Pipeline is already running. Wait for it to finish.")

    # Clear old data safely (Windows-safe)
    if DATA_DIR.exists():
        for f in DATA_DIR.iterdir():
            try:
                if f.is_file():
                    f.unlink()
                elif f.is_dir():
                    shutil.rmtree(f)
            except PermissionError:
                pass
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for file in files:
        dest = DATA_DIR / file.filename
        content = await file.read()
        dest.write_bytes(content)

    reset_state([files[0].filename, files[1].filename])
    thread = threading.Thread(target=run_pipeline, daemon=True)
    thread.start()

    return JSONResponse({
        "message": "✅ Files uploaded. Pipeline started.",
        "file1": files[0].filename,
        "file2": files[1].filename,
        "status_url": "/status",
        "results_url": "/results"
    })


@app.get("/status")
def get_status():
    """Poll this endpoint to track pipeline progress."""
    return JSONResponse({
        "status":      pipeline_state["status"],
        "progress":    pipeline_state["progress"],
        "steps":       pipeline_state["steps"],
        "filename":    pipeline_state["filename"],
        "started_at":  pipeline_state["started_at"],
        "finished_at": pipeline_state["finished_at"],
        "error":       pipeline_state["error"],
    })


@app.get("/results")
def get_results():
    """
    Returns final results after pipeline completes:
    - KPI summary
    - Forecast summary
    - AI written summary
    - Dashboard URL
    """
    if pipeline_state["status"] == "running":
        raise HTTPException(status_code=202,
                            detail="Pipeline still running. Check /status.")
    if pipeline_state["status"] == "error":
        raise HTTPException(status_code=500, detail=pipeline_state["error"])
    if pipeline_state["status"] == "idle":
        raise HTTPException(status_code=400,
                            detail="No pipeline has been run yet. Upload a CSV first.")

    results = {}

    # KPIs
    kpi_path = OUTPUT_DIR / "kpis.json"
    if kpi_path.exists():
        kpis   = json.loads(kpi_path.read_text())
        s_kpis = kpis.get("sales",    {})
        p_kpis = kpis.get("purchase", {})
        c_kpis = kpis.get("combined", {})
        results["kpis"] = {
            "total_sales":             s_kpis.get("total_revenue"),
            "transactions":            s_kpis.get("total_transactions"),
            "average_ticket":          s_kpis.get("avg_transaction_value"),
            "top_office":              s_kpis.get("top_office"),
            "top_model":               s_kpis.get("top_model"),
            "total_purchase_spend":    p_kpis.get("total_revenue"),
            "total_vendors":           p_kpis.get("total_vendors"),
            "avg_po_value":            p_kpis.get("avg_transaction_value"),
            "gross_margin_pct":        c_kpis.get("gross_margin_pct"),
            "purchase_to_sales_ratio": c_kpis.get("purchase_to_sales_ratio"),
        }

    # Sales Forecast
    pred_path = OUTPUT_DIR / "prediction_sales.json"
    if pred_path.exists():
        pred    = json.loads(pred_path.read_text())
        summary = pred.get("summary", {})
        results["forecast_sales"] = {
            "period":           f"{pred.get('forecast_from')} → {pred.get('forecast_to')}",
            "days":             pred.get("forecast_days"),
            "overall_total":    pred.get("overall_total"),
            "avg_daily":        summary.get("avg_daily_revenue"),
            "best_day":         summary.get("best_day"),
            "best_day_revenue": summary.get("best_day_revenue"),
            "top_group":        summary.get("top_group"),
            "daily_total":      pred.get("daily_total"),
            "group_total":      pred.get("group_total"),
        }

    # Purchase Forecast
    pred_path = OUTPUT_DIR / "prediction_purchase.json"
    if pred_path.exists():
        pred    = json.loads(pred_path.read_text())
        summary = pred.get("summary", {})
        results["forecast_purchase"] = {
            "period":        f"{pred.get('forecast_from')} → {pred.get('forecast_to')}",
            "days":          pred.get("forecast_days"),
            "overall_total": pred.get("overall_total"),
            "avg_daily":     summary.get("avg_daily_revenue"),
            "best_day":      summary.get("best_day"),
            "top_group":     summary.get("top_group"),
            "daily_total":   pred.get("daily_total"),
            "group_total":   pred.get("group_total"),
        }

    # AI Summary
    summary_path = OUTPUT_DIR / "summary.txt"
    if summary_path.exists():
        results["ai_summary"] = summary_path.read_text(encoding="utf-8").strip()

    # Dashboard URL
    if (OUTPUT_DIR / "dashboard.html").exists():
        results["dashboard_url"] = "/output/dashboard.html"

    results["pipeline"] = {
        "filename":    pipeline_state["filename"],
        "started_at":  pipeline_state["started_at"],
        "finished_at": pipeline_state["finished_at"],
        "steps":       pipeline_state["steps"],
    }

    return JSONResponse(results)


@app.get("/dashboard", response_class=HTMLResponse)
def view_dashboard():
    """Redirect shortcut to the generated dashboard."""
    dashboard_path = OUTPUT_DIR / "dashboard.html"
    if not dashboard_path.exists():
        raise HTTPException(status_code=404,
                            detail="Dashboard not generated yet. Run the pipeline first.")
    return FileResponse(str(dashboard_path))


@app.post("/chat")
async def chat(request: Request):
    """
    Natural language Q&A over pipeline outputs using local LLM.
    Body: { "message": "Which office has the highest revenue?" }
    """
    body = await request.json()
    user_message = body.get("message", "").strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="message field is required.")

    if pipeline_state["status"] == "idle":
        raise HTTPException(status_code=400,
                            detail="No pipeline has been run yet. Upload a CSV first.")

    try:
        from Agents.query_handler_agent import (
            load_pipeline_outputs, build_context, ask_llm
        )
        data    = load_pipeline_outputs()
        context = build_context(data)
        answer  = ask_llm(context, user_message)
        return JSONResponse({"answer": answer})
    except Exception as e:
        print("🔥 CHAT ERROR:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/reset")
def reset_pipeline():
    """Clears all data and resets the pipeline to idle state."""
    if pipeline_state["status"] == "running":
        raise HTTPException(status_code=409,
                            detail="Cannot reset while pipeline is running.")
    if DATA_DIR.exists():   shutil.rmtree(DATA_DIR)
    if OUTPUT_DIR.exists(): shutil.rmtree(OUTPUT_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pipeline_state.update({
        "status": "idle", "progress": 0, "steps": [],
        "error": None, "filename": None,
        "started_at": None, "finished_at": None,
    })
    return {"message": "Pipeline reset. Ready for new upload."}


# ─────────────────────────────────────────────────────────────
#  UPLOAD UI  (served at GET /)
# ─────────────────────────────────────────────────────────────
UPLOAD_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sales Pipeline</title>
<style>
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: "Segoe UI", Arial, sans-serif;
  background: #0b1520; color: #e0eaf8;
  min-height: 100vh; display: flex;
  align-items: center; justify-content: center;
}
.card {
  background: #162230; border-radius: 16px;
  padding: 48px 52px; width: 100%; max-width: 580px;
  box-shadow: 0 8px 40px rgba(0,0,0,0.5);
  border: 1px solid #1e3040;
}
h1 { font-size: 1.6rem; font-weight: 800; color: #fff; margin-bottom: 6px; }
.sub { color: #607d8b; font-size: 0.88rem; margin-bottom: 32px; }

/* ── Two file drop zones side by side ── */
.upload-grid {
  display: grid; grid-template-columns: 1fr 1fr; gap: 14px;
  margin-bottom: 20px;
}
.drop-zone {
  border: 2px dashed #1e3040; border-radius: 12px;
  padding: 24px 16px; text-align: center;
  cursor: pointer; transition: border-color .2s, background .2s;
}
.drop-zone:hover, .drop-zone.drag-over {
  border-color: #00bfa6; background: #0f2030;
}
.drop-zone.ready { border-color: #00bfa6; }
.drop-zone .icon  { font-size: 2rem; margin-bottom: 8px; }
.drop-zone .label { color: #90a4ae; font-size: 0.82rem; line-height: 1.4; }
.drop-zone .label span { color: #00bfa6; font-weight: 700; }
.drop-zone .file-name {
  color: #00bfa6; font-size: 0.78rem; margin-top: 6px;
  word-break: break-all; min-height: 16px;
}
.drop-zone .tag {
  display: inline-block; margin-bottom: 6px;
  background: #0f3040; color: #00bfa6;
  font-size: 0.72rem; font-weight: 700;
  padding: 2px 8px; border-radius: 20px;
  border: 1px solid #00bfa633;
}
input[type=file] { display: none; }

.btn {
  width: 100%; padding: 14px; border: none;
  background: #00bfa6; color: #0b1520;
  font-size: 1rem; font-weight: 700;
  border-radius: 10px; cursor: pointer;
  transition: background .2s;
}
.btn:hover   { background: #00a896; }
.btn:disabled { background: #1e3040; color: #607d8b; cursor: not-allowed; }

/* Progress */
#progressSection { display: none; margin-top: 28px; }
.progress-bar-bg {
  background: #1e3040; border-radius: 8px;
  height: 10px; overflow: hidden; margin-bottom: 20px;
}
.progress-bar-fill {
  height: 100%; background: #00bfa6;
  border-radius: 8px; width: 0%;
  transition: width .4s ease;
}
.steps { display: flex; flex-direction: column; gap: 8px; }
.step  {
  display: flex; align-items: center; gap: 12px;
  padding: 10px 14px; border-radius: 8px;
  background: #0f1e2e; font-size: 0.86rem;
}
.step .dot {
  width: 10px; height: 10px; border-radius: 50%;
  background: #1e3040; flex-shrink: 0;
}
.step.running .dot { background: #ffb300; animation: pulse 1s infinite; }
.step.done    .dot { background: #00bfa6; }
.step.error   .dot { background: #ef5350; }
.step .step-name  { color: #e8f0fe; font-weight: 600; flex: 1; }
.step .step-msg   { color: #607d8b; font-size: 0.78rem; }
.step .step-time  { color: #37474f; font-size: 0.75rem; }
@keyframes pulse { 0%,100%{opacity:1;}50%{opacity:.3;} }

/* Results */
#resultsSection {
  display: none; margin-top: 28px;
  background: #0f2030; border-radius: 12px;
  padding: 20px 22px; border: 1px solid #1e3040;
}
#resultsSection h3 { color: #00bfa6; margin-bottom: 14px; font-size: 1rem; }
.kpi-row { display: flex; justify-content: space-between;
           padding: 6px 0; border-bottom: 1px solid #1e3040; font-size: 0.86rem; }
.kpi-row:last-child { border: none; }
.kpi-row .k { color: #607d8b; }
.kpi-row .v { color: #e8f0fe; font-weight: 700; }

.dashboard-btn {
  display: block; margin-top: 16px; padding: 12px;
  background: #0f3040; border: 1px solid #00bfa6;
  color: #00bfa6; text-decoration: none;
  border-radius: 10px; text-align: center;
  font-weight: 700; font-size: 0.92rem; transition: background .2s;
}
.dashboard-btn:hover { background: #162e40; }

.error-box {
  display: none; margin-top: 18px; padding: 14px 16px;
  background: #2a1010; border: 1px solid #ef5350;
  border-radius: 10px; color: #ef5350;
  font-size: 0.82rem; white-space: pre-wrap;
}
</style>
</head>
<body>
<div class="card">
  <h1>📊 Sales Pipeline</h1>
  <p class="sub">Upload your Sales &amp; Purchase files → AI processes them → Get your dashboard</p>

  <!-- Two upload zones -->
  <div class="upload-grid">

    <!-- Sales file -->
    <div class="drop-zone" id="dropZone1"
         onclick="document.getElementById('fileInput1').click()"
         ondragover="ev(event,'1')" ondragleave="el('1')" ondrop="ed(event,'1')">
      <div class="tag">SALES</div>
      <div class="icon">📈</div>
      <div class="label">Drop or <span>browse</span></div>
      <div class="file-name" id="fileName1">No file selected</div>
    </div>
    <input type="file" id="fileInput1" accept=".csv,.xlsx"
           onchange="setFile(this.files[0],'1')">

    <!-- Purchase file -->
    <div class="drop-zone" id="dropZone2"
         onclick="document.getElementById('fileInput2').click()"
         ondragover="ev(event,'2')" ondragleave="el('2')" ondrop="ed(event,'2')">
      <div class="tag">PURCHASE</div>
      <div class="icon">🛒</div>
      <div class="label">Drop or <span>browse</span></div>
      <div class="file-name" id="fileName2">No file selected</div>
    </div>
    <input type="file" id="fileInput2" accept=".csv,.xlsx"
           onchange="setFile(this.files[0],'2')">

  </div>

  <button class="btn" id="uploadBtn" disabled onclick="uploadFile()">
    🚀 Run Pipeline
  </button>

  <!-- Progress -->
  <div id="progressSection">
    <div class="progress-bar-bg">
      <div class="progress-bar-fill" id="progressFill"></div>
    </div>
    <div class="steps" id="stepsContainer"></div>
  </div>

  <!-- Chat -->
  <div id="chatSection" style="display:none; margin-top:28px;">
    <div style="background:#0f2030; border-radius:12px; padding:20px 22px; border:1px solid #1e3040;">
      <h3 style="color:#00bfa6; margin-bottom:14px; font-size:1rem;">💬 Ask About Your Data</h3>
      <div id="chatMessages" style="max-height:260px; overflow-y:auto; margin-bottom:12px;
           display:flex; flex-direction:column; gap:10px;"></div>
      <div style="display:flex; gap:8px;">
        <input id="chatInput" type="text"
          placeholder="e.g. Which office has highest revenue?"
          style="flex:1; padding:10px 14px; background:#0b1520; border:1px solid #1e3040;
                 border-radius:8px; color:#e0eaf8; font-size:0.85rem; outline:none;"
          onkeydown="if(event.key==='Enter') sendChat()" />
        <button onclick="sendChat()"
          style="padding:10px 18px; background:#00bfa6; color:#0b1520;
                 border:none; border-radius:8px; font-weight:700; cursor:pointer;">
          Ask
        </button>
      </div>
    </div>
  </div>

  <!-- Error -->
  <div class="error-box" id="errorBox"></div>

  <!-- Results -->
  <div id="resultsSection">
    <h3>✅ Pipeline Complete</h3>
    <div id="kpiRows"></div>
    <a href="/output/dashboard.html" target="_blank" class="dashboard-btn">
      🚀 Open Full Dashboard →
    </a>
  </div>
</div>

<script>
let selectedFiles = { '1': null, '2': null };
let pollInterval  = null;

/* ── Drag helpers ── */
function ev(e, id) { e.preventDefault(); document.getElementById('dropZone'+id).classList.add('drag-over'); }
function el(id)    { document.getElementById('dropZone'+id).classList.remove('drag-over'); }
function ed(e, id) { e.preventDefault(); el(id); setFile(e.dataTransfer.files[0], id); }

function setFile(f, id) {
  const nameEl = document.getElementById('fileName' + id);
  const zoneEl = document.getElementById('dropZone' + id);
  if (!f || (!f.name.endsWith('.csv') && !f.name.endsWith('.xlsx'))) {
    nameEl.textContent = '⚠ CSV or XLSX only';
    nameEl.style.color = '#ef5350';
    selectedFiles[id] = null;
  } else {
    selectedFiles[id] = f;
    nameEl.textContent = '✓ ' + f.name;
    nameEl.style.color = '#00bfa6';
    zoneEl.classList.add('ready');
  }
  document.getElementById('uploadBtn').disabled =
    !(selectedFiles['1'] && selectedFiles['2']);
}

async function uploadFile() {
  if (!selectedFiles['1'] || !selectedFiles['2']) return;
  document.getElementById('uploadBtn').disabled = true;
  document.getElementById('progressSection').style.display = 'block';
  document.getElementById('resultsSection').style.display  = 'none';
  document.getElementById('errorBox').style.display        = 'none';
  document.getElementById('stepsContainer').innerHTML      = '';
  document.getElementById('progressFill').style.width      = '0%';

  const form = new FormData();
  form.append('files', selectedFiles['1']);
  form.append('files', selectedFiles['2']);

  try {
    const res  = await fetch('/upload', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok) { showError(data.detail); return; }
    startPolling();
  } catch(e) {
    showError('Upload failed: ' + e.message);
  }
}

function startPolling() {
  if (pollInterval) clearInterval(pollInterval);
  pollInterval = setInterval(pollStatus, 1500);
}

async function pollStatus() {
  try {
    const res  = await fetch('/status');
    const data = await res.json();
    document.getElementById('progressFill').style.width = data.progress + '%';
    const container = document.getElementById('stepsContainer');
    container.innerHTML = '';
    (data.steps || []).forEach(step => {
      const div = document.createElement('div');
      div.className = 'step ' + step.status;
      div.innerHTML = `
        <div class="dot"></div>
        <div class="step-name">${step.name}</div>
        <div class="step-msg">${step.message || ''}</div>
        <div class="step-time">${step.time || ''}</div>`;
      container.appendChild(div);
    });
    if (data.status === 'done')  { clearInterval(pollInterval); loadResults(); }
    else if (data.status === 'error') {
      clearInterval(pollInterval);
      showError(data.error || 'An unknown error occurred.');
    }
  } catch(e) { console.error('Polling error:', e); }
}

async function loadResults() {
  try {
    const res  = await fetch('/results');
    const data = await res.json();
    const kpis = data.kpis || {};
    const fmt  = v => v == null ? '—' : (
      typeof v === 'number'
        ? (v >= 1000 ? '₹' + (v/1000).toFixed(1) + 'K' : '₹' + v.toFixed(2))
        : v
    );
    const fc = data.forecast_sales    || {};
    const fp = data.forecast_purchase || {};
    const rows = [
      ['Total Sales Revenue',  fmt(kpis.total_sales)],
      ['Sales Transactions',   kpis.transactions ? kpis.transactions.toLocaleString() : '—'],
      ['Avg Sale Value',       fmt(kpis.average_ticket)],
      ['Top Office',           kpis.top_office || '—'],
      ['Top Model',            kpis.top_model  || '—'],
      ['Total Purchase Spend', fmt(kpis.total_purchase_spend)],
      ['Avg PO Value',         fmt(kpis.avg_po_value)],
      ['Gross Margin %',       kpis.gross_margin_pct != null ? kpis.gross_margin_pct.toFixed(1)+'%' : '—'],
      ['Sales 7-Day Forecast', fmt(fc.overall_total)],
      ['Sales Avg Daily',      fmt(fc.avg_daily)],
      ['Sales Best Day',       fc.best_day || '—'],
      ['Purchase 7-Day Fcst',  fmt(fp.overall_total)],
      ['Purchase Top Vendor',  fp.top_group || '—'],
    ];
    document.getElementById('kpiRows').innerHTML = rows
      .map(([k,v]) => `<div class="kpi-row"><span class="k">${k}</span><span class="v">${v}</span></div>`)
      .join('');
    document.getElementById('resultsSection').style.display = 'block';
    document.getElementById('chatSection').style.display    = 'block';
  } catch(e) { showError('Could not load results: ' + e.message); }
}

async function sendChat() {
  const input = document.getElementById('chatInput');
  const msgs  = document.getElementById('chatMessages');
  const text  = input.value.trim();
  if (!text) return;
  msgs.innerHTML += `<div style="align-self:flex-end; background:#00bfa6; color:#0b1520;
    padding:8px 14px; border-radius:12px 12px 2px 12px; font-size:0.84rem;
    max-width:80%;">${text}</div>`;
  input.value = '';
  msgs.scrollTop = msgs.scrollHeight;
  const thinkId = 'think_' + Date.now();
  msgs.innerHTML += `<div id="${thinkId}" style="align-self:flex-start; background:#162230;
    color:#607d8b; padding:8px 14px; border-radius:12px 12px 12px 2px;
    font-size:0.84rem;">Thinking...</div>`;
  msgs.scrollTop = msgs.scrollHeight;
  try {
    const res  = await fetch('/chat', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ message: text })
    });
    const data   = await res.json();
    const answer = res.ok ? data.answer : (data.detail || 'Error');
    document.getElementById(thinkId).outerHTML =
      `<div style="align-self:flex-start; background:#162230; color:#e0eaf8;
        padding:8px 14px; border-radius:12px 12px 12px 2px; font-size:0.84rem;
        max-width:90%; white-space:pre-wrap; line-height:1.5;">${answer}</div>`;
  } catch(e) {
    document.getElementById(thinkId).outerHTML =
      `<div style="align-self:flex-start; background:#2a1010; color:#ef5350;
        padding:8px 14px; border-radius:12px; font-size:0.84rem;">Error: ${e.message}</div>`;
  }
  msgs.scrollTop = msgs.scrollHeight;
}

function showError(msg) {
  const box = document.getElementById('errorBox');
  box.style.display = 'block';
  box.textContent   = '❌ Error:\\n\\n' + msg;
  document.getElementById('uploadBtn').disabled = false;
}
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)