# Phase 2 defect risk score (Case Study 5)

A sample machine-learning model, a Flask backend and a browser frontend for the Phase 2 idea in the case study.

**Important:** the case gave only summary tables, so the model is trained on SIMULATED unit-level data that matches those tables.
It shows how the pipeline works. It is not a finding about the real factory. Say this when you present it.

## Folder layout
| Folder | File | What it does |
|---|---|---|
| ml/ | phase2_defect_risk_model.py | Full pipeline: simulated data, logistic regression and gradient boosting, time-based test, PR-AUC, cost-based threshold, leakage demo, sensitivity, chart |
| ml/ | train_demo_model.py | Trains the small logistic model used by the demo and writes backend/model.json and the embedded copy in the frontend |
| ml/ | results.json, test_metrics.csv, model_evaluation.png | Output of the last run of the full pipeline |
| backend/ | app.py | Flask API: GET /api/health, GET /api/model, POST /api/predict. Also serves the frontend |
| backend/ | model.json | Trained coefficients (read by app.py) |
| frontend/ | index.html | The demo page. Uses the backend API when served by Flask, and works offline on its own when opened as a file |

## Setup (once)
    pip install -r requirements.txt

## Run the demo
    cd backend
    python app.py
Open http://127.0.0.1:5000 . The page shows "Scoring on the backend API" when it is talking to Flask.
You can also just double-click frontend/index.html: it then scores in the browser (offline mode).

## Run the full ML pipeline
    cd ml
    python phase2_defect_risk_model.py          # simulated data
    python phase2_defect_risk_model.py --data units.csv   # real data

## Use real data later
Give a CSV with columns: timestamp, line, machine, product, supplier, shift, temperature, pressure, vibration, defect (0/1).
Then run `python train_demo_model.py --data units.csv` in ml/ to refresh the demo model.

## API example
    curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" \
      -d '{"product":"Complex","line":"2","supplier":"B","shift":"Night","temperature":84,"vibration":5.2,"pressure":5.0}'
Returns {"p": 0.121, "cs": [[factor, effect], ...]} where p is the chance of failing inspection.

## Assumptions inside the simulation
80% of Complex units on Line 2; line and product defect rates and temperature/vibration means from the case tables;
a pre-check costs INR 100 and prevents 40% of the defects it catches (in the full pipeline's value estimate only).
