"""
Train the small logistic-regression model used by the demo (backend + frontend).

  python train_demo_model.py                 # simulated data (default)
  python train_demo_model.py --data units.csv  # your real unit-level data

Writes:  ../backend/model.json            (used by the Flask API)
         ../frontend/index.html           (embedded copy so the page also works offline)
Columns for real data: timestamp, line, machine, product, supplier, shift,
                       temperature, pressure, vibration, defect (0/1)
"""
import argparse, importlib.util, json, os, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("pipe", os.path.join(HERE, "phase2_defect_risk_model.py"))
pipe = importlib.util.module_from_spec(spec); spec.loader.exec_module(pipe)

CATS = ["product", "line", "supplier", "shift"]
NUMS = ["temperature", "vibration", "pressure"]

def main(path):
    df = pipe.prep(pd.read_csv(path) if path else pipe.make_synthetic())
    df = df.sort_values("timestamp").reset_index(drop=True)
    cut = df.timestamp.quantile(.8)                      # time split: last 20% is the test period
    tr, te = df[df.timestamp < cut], df[df.timestamp >= cut]
    levels = {c: sorted(df[c].unique()) for c in CATS}
    mu = {n: float(tr[n].mean()) for n in NUMS}; sd = {n: float(tr[n].std()) for n in NUMS}

    def X(d):
        cols = [(d[c] == l).astype(float).values for c in CATS for l in levels[c]]
        cols += [(d[n].values - mu[n]) / sd[n] for n in NUMS]
        return np.column_stack(cols)

    clf = LogisticRegression(C=1.0, max_iter=2000).fit(X(tr), tr.defect)
    p = clf.predict_proba(X(te))[:, 1]; y = te.defect.values
    top = np.argsort(-p)[: int(len(y) * .10)]
    coef, i = {}, 0
    for c in CATS:
        coef[c] = {l: float(clf.coef_[0][i + j]) for j, l in enumerate(levels[c])}; i += len(levels[c])
    for n in NUMS:
        coef[n] = float(clf.coef_[0][i]); i += 1
    cmean = {c: float(sum(coef[c][l] * (tr[c] == l).mean() for l in levels[c])) for c in CATS}
    model = dict(
        intercept=float(clf.intercept_[0]), coef=coef, cmean=cmean, mu=mu, sd=sd, levels=levels,
        base_rate=float(tr.defect.mean()),
        perf=dict(roc=round(roc_auc_score(y, p), 3), pr=round(average_precision_score(y, p), 3),
                  cap10=round(float(y[top].sum() / y.sum()), 3), lift=round(float(y[top].sum() / y.sum() / .1), 2),
                  n_train=len(tr), n_test=len(te), test_rate=round(float(y.mean()), 4)),
        ranges={n: [round(float(df[n].quantile(.01)), 1), round(float(df[n].quantile(.99)), 1)] for n in NUMS},
        defaults={"product": "Complex", "line": "2", "supplier": "B", "shift": "Day",
                  "temperature": 81.0, "vibration": 4.8, "pressure": 5.0})
    out = os.path.join(HERE, "..", "backend", "model.json")
    json.dump(model, open(out, "w"), indent=1)
    fe = os.path.join(HERE, "..", "frontend", "index.html")
    html = open(fe).read()
    html = re.sub(r"/\*MODEL_START\*/.*?/\*MODEL_END\*/",
                  lambda m: "/*MODEL_START*/const M=" + json.dumps(model) + ";/*MODEL_END*/", html, flags=re.S)
    open(fe, "w").write(html)
    print("saved", os.path.abspath(out), "and updated the embedded copy in frontend/index.html")
    print("test metrics:", model["perf"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); main(ap.parse_args().data)
