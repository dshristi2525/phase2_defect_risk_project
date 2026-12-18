"""
Flask backend for the defect-risk demo.

  python app.py          ->  http://127.0.0.1:5000   (serves the frontend and the API)

Endpoints
  GET  /api/health    -> {"status": "ok"}
  GET  /api/model     -> levels, input ranges, test metrics, base rate
  POST /api/predict   -> body: {product, line, supplier, shift, temperature, vibration, pressure}
                         returns {p: risk 0-1, cs: [[factor, effect_on_log_odds], ...]}
The model is the logistic regression saved in model.json by ml/train_demo_model.py.
"""
import json, math, os
from flask import Flask, jsonify, request, send_from_directory

HERE = os.path.dirname(os.path.abspath(__file__))
FRONT = os.path.join(HERE, "..", "frontend")
M = json.load(open(os.path.join(HERE, "model.json")))
CATS = ["product", "line", "supplier", "shift"]
NUMS = ["temperature", "vibration", "pressure"]
LAB = dict(product="Product", line="Line", supplier="Supplier", shift="Shift",
           temperature="Temperature", vibration="Vibration", pressure="Pressure")
app = Flask(__name__)

def score(o):
    z = M["intercept"]; cs = []
    for c in CATS:
        z += M["coef"][c][o[c]]
        cs.append([f"{LAB[c]} = " + (f"Line {o[c]}" if c == "line" else o[c]), M["coef"][c][o[c]] - M["cmean"][c]])
    for n in NUMS:
        v = M["coef"][n] * (o[n] - M["mu"][n]) / M["sd"][n]; z += v
        cs.append([f"{LAB[n]} = {o[n]:.{1 if n == 'temperature' else 2}f}", v])
    return {"p": 1 / (1 + math.exp(-z)), "cs": cs}

def clean(body):
    o = {}
    for c in CATS:
        v = str(body.get(c, ""))
        if v not in M["levels"][c]:
            raise ValueError(f"{c} must be one of {M['levels'][c]}")
        o[c] = v
    for n in NUMS:
        try: o[n] = float(body[n])
        except (KeyError, TypeError, ValueError): raise ValueError(f"{n} must be a number")
    return o

@app.get("/")
def index(): return send_from_directory(FRONT, "index.html")

@app.get("/api/health")
def health(): return jsonify(status="ok")

@app.get("/api/model")
def info():
    return jsonify({k: M[k] for k in ("levels", "ranges", "perf", "base_rate", "defaults")})

@app.post("/api/predict")
def predict():
    try: o = clean(request.get_json(force=True, silent=True) or {})
    except ValueError as e: return jsonify(error=str(e)), 400
    return jsonify(score(o))

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
