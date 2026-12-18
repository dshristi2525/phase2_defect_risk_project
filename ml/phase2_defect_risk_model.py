"""
Phase 2 predictive risk score - factory defect case (Case Study 5)

WHAT THIS IS
  A reference pipeline for the Phase 2 model proposed in the deck. The case gave
  only summary tables, so by default this script generates SYNTHETIC unit-level
  data that matches those tables (line volumes, line defect rates, product mix and
  rates, temperature, vibration). Results on synthetic data only show that the
  pipeline works. They are NOT findings about the real factory.

USE WITH REAL DATA
  python phase2_defect_risk_model.py --data units.csv
  Required columns: timestamp, line, machine, product, supplier, shift,
                    temperature, pressure, vibration, defect (0/1)
  Optional: defect_type (used ONLY for the leakage demo, never as a feature).

DESIGN CHOICES (each is a likely panel question)
  - Label: final inspection fail (1) / pass (0).
  - Features: only what is known BEFORE final inspection.
  - Split by time (train earlier months, test the latest month), not at random.
  - Baseline: logistic regression. Challenger: gradient boosting.
  - Also compared with the simple Phase 1 rule. Keep ML only if it clearly beats it.
  - Metrics for rare events: PR-AUC, recall at a fixed review budget, calibration.
    Accuracy is not used (always-pass is 95.5% accurate and finds nothing).
  - Threshold chosen from cost: value of a prevented failure vs cost of a check.
"""
import argparse, json, warnings
import numpy as np, pandas as pd
from scipy.optimize import brentq
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
warnings.filterwarnings("ignore")
rng = np.random.default_rng(42)

# ---- numbers from the case ---------------------------------------------------
LINES = {1: dict(units=26000, rate=.030, temp=72, vib=3.1, sup="A"),
         2: dict(units=24000, rate=.072, temp=81, vib=4.8, sup="B"),
         3: dict(units=28000, rate=.041, temp=75, vib=3.6, sup="A"),
         4: dict(units=22000, rate=.038, temp=74, vib=3.4, sup="C")}
# product split per line (units). Complex 80% on Line 2 is an ASSUMPTION (as in the deck)
MIX = {1: dict(Standard=24000, Premium=2000, Complex=0),
       2: dict(Standard=4000, Premium=4000, Complex=16000),
       3: dict(Standard=14000, Premium=12000, Complex=2000),
       4: dict(Standard=13000, Premium=7000, Complex=2000)}
PRODUCT_EFFECT = dict(Standard=0.0, Premium=0.55, Complex=1.2)   # log-odds, hidden truth
MACHINES_PER_LINE = 3
INSPECTION_COST_INR = 2000      # cost of one failed unit (case)
CHECK_COST_INR = 100            # ASSUMED cost of one pre-check
PREVENT_RATE = 0.40             # ASSUMED share of flagged defects that a pre-check prevents

PRODUCT_TARGET = dict(Standard=.028, Premium=.046, Complex=.085)    # from the case table

def make_synthetic(months=3):
    # persistent machine quirks: the same machine behaves the same way every month
    mach_eff = {(ln, k): rng.normal(0, 0.25) for ln in LINES for k in range(1, MACHINES_PER_LINE + 1)}
    frames = []
    for m in range(months):
        for ln, c in LINES.items():
            prods = np.concatenate([[p] * n for p, n in MIX[ln].items()])
            rng.shuffle(prods)
            n = len(prods)
            ts = pd.Timestamp("2026-01-01") + pd.to_timedelta(
                m * 30 * 24 * 60 + rng.integers(0, 30 * 24 * 60, n), unit="m")
            machine = rng.integers(1, MACHINES_PER_LINE + 1, n)
            mach_off = np.array([mach_eff[(ln, k)] for k in machine])
            hour = ts.hour
            shift = np.where(hour < 8, "Night", np.where(hour < 16, "Day", "Evening"))
            temp = rng.normal(c["temp"], 2.5, n) + np.where(prods == "Complex", 1.0, 0)
            vib = np.abs(rng.normal(c["vib"], 0.6, n)) + 0.2 * (prods == "Complex")
            press = rng.normal(5.0, 0.4, n)
            sup = np.where(rng.random(n) < 0.85, c["sup"], rng.choice(list("ABC"), n))
            z0 = (0.10 * (temp - 72) + 0.45 * (vib - 3.1) + 0.30 * (sup == "B")
                  + 0.15 * (shift == "Night") + 0.5 * (press - 5.0) ** 2 + mach_off)
            frames.append(pd.DataFrame(dict(timestamp=ts, line=ln, machine=machine,
                          product=prods, supplier=sup, shift=shift, temperature=temp,
                          pressure=press, vibration=vib, _z0=z0)))
    df = pd.concat(frames, ignore_index=True)
    sig = lambda x: 1 / (1 + np.exp(-x))
    eff = dict(PRODUCT_EFFECT)
    def line_calibrate():
        a = {}
        for ln, c in LINES.items():
            idx = (df.line == ln).values
            z = df._z0.values[idx] + np.array([eff[p] for p in df["product"].values[idx]])
            a[ln] = brentq(lambda a_: sig(z + a_).mean() - c["rate"], -15, 5)
        return a
    for _ in range(12):      # make BOTH line rates and product rates match the case tables
        a = line_calibrate()
        zfull = df._z0.values + df.line.map(a).values + df["product"].map(eff).values
        pr = sig(zfull)
        for p, tgt in PRODUCT_TARGET.items():
            act = pr[(df["product"] == p).values].mean()
            eff[p] += 0.8 * (np.log(tgt / (1 - tgt)) - np.log(act / (1 - act)))
    a = line_calibrate()
    p = sig(df._z0.values + df.line.map(a).values + df["product"].map(eff).values)
    df["defect"] = (rng.random(len(df)) < p).astype(int)
    types = np.array(["solder", "component", "assembly", "test"])   # exists only AFTER inspection
    df["defect_type"] = np.where(df.defect == 1, rng.choice(types, len(df)), "none")
    return df.drop(columns="_z0").sort_values("timestamp").reset_index(drop=True)

CAT = ["line", "machine", "product", "supplier", "shift"]
NUM = ["temperature", "pressure", "vibration"]

def prep(df):
    d = df.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    d[CAT] = d[CAT].astype(str)
    return d

def make_model(kind):
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT),
                             ("n", StandardScaler(), NUM)])
    clf = (LogisticRegression(max_iter=1000, class_weight=None) if kind == "logistic"
           else HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06,
                                               max_iter=250, l2_regularization=1.0,
                                               random_state=0))
    return Pipeline([("pre", pre), ("clf", clf)])

def capture_at_budget(y, score, budget=0.10):
    k = int(len(y) * budget)
    top = np.argsort(-score)[:k]
    return y[top].sum() / y.sum(), y[top].mean()

def net_value(y, score, thr):
    flag = score >= thr
    tp = (y[flag] == 1).sum()
    return tp * PREVENT_RATE * INSPECTION_COST_INR - flag.sum() * CHECK_COST_INR, tp, flag.sum()

def main(path=None, out="."):
    df = prep(pd.read_csv(path) if path else make_synthetic())
    df = df.sort_values("timestamp").reset_index(drop=True)
    cut1, cut2 = df.timestamp.quantile([0.6, 0.8])
    tr, va, te = df[df.timestamp < cut1], df[(df.timestamp >= cut1) & (df.timestamp < cut2)], df[df.timestamp >= cut2]
    ytr, yva, yte = tr.defect.values, va.defect.values, te.defect.values
    res = {"rows": len(df), "defect_rate": float(df.defect.mean()),
           "train/val/test": [len(tr), len(va), len(te)], "test_base_rate": float(yte.mean())}

    # data sanity: product & line rates vs the case tables (synthetic only)
    res["rate_by_line_%"] = (df.groupby("line").defect.mean() * 100).round(2).to_dict()
    res["rate_by_product_%"] = (df.groupby("product").defect.mean() * 100).round(2).to_dict()

    models = {k: make_model(k).fit(tr[CAT + NUM], ytr) for k in ["logistic", "gboost"]}
    scores = {k: m.predict_proba(te[CAT + NUM])[:, 1] for k, m in models.items()}
    # Phase 1 rule as a competitor: Complex and (temp>75 or vib>3.6)
    rule = ((te["product"] == "Complex") & ((te.temperature > 75) | (te.vibration > 3.6))).astype(float).values
    scores["phase1_rule"] = rule

    table = []
    for k, s in scores.items():
        cap, prec = capture_at_budget(yte, s + 1e-9 * rng.random(len(s)))
        table.append(dict(model=k, PR_AUC=round(average_precision_score(yte, s), 3),
                          ROC_AUC=round(roc_auc_score(yte, s), 3),
                          Brier=round(brier_score_loss(yte, np.clip(s, 0, 1)), 4) if k != "phase1_rule" else None,
                          recall_top10pct=round(cap, 3), precision_top10pct=round(prec, 3)))
    res["test_metrics"] = table
    res["lift_vs_random_top10pct"] = {r["model"]: round(r["recall_top10pct"] / 0.10, 2) for r in table}
    res["always_pass_accuracy"] = round(1 - yte.mean(), 4)

    # cost-based threshold picked on VALIDATION, applied to TEST
    best = "gboost"
    sva = models[best].predict_proba(va[CAT + NUM])[:, 1]
    grid = np.quantile(sva, np.linspace(0.5, 0.995, 60))
    thr = max(grid, key=lambda t: net_value(yva, sva, t)[0])
    nv, tp, nflag = net_value(yte, scores[best], thr)
    months_in_test = max((te.timestamp.max() - te.timestamp.min()).days / 30, 0.1)
    scale = 100000 / (len(te) / months_in_test)
    res["threshold"] = {"score_cutoff": round(float(thr), 4), "flagged_share_%": round(100 * nflag / len(te), 2),
        "defects_caught_in_flagged": int(tp), "precision_%": round(100 * tp / max(nflag, 1), 1),
        "net_value_INR_per_month_at_100k": round(nv * scale),
        "defects_prevented_per_month_at_100k": round(tp * PREVENT_RATE * scale),
        "ASSUMPTIONS": f"check cost INR {CHECK_COST_INR}, {int(PREVENT_RATE*100)}% of flagged defects prevented"}

    # sensitivity: value depends on two ASSUMPTIONS (prevention rate, cost of a pre-check)
    sens = []
    for pr in (0.2, 0.4, 0.6):
        for cc in (50, 100, 200):
            nvf = lambda y, sc, t: (y[sc >= t].sum() * pr * INSPECTION_COST_INR - (sc >= t).sum() * cc)
            t_ = max(grid, key=lambda t: nvf(yva, sva, t))
            flag = scores[best] >= t_
            sens.append(dict(prevent_rate=pr, check_cost_INR=cc, flagged_share_pct=round(100 * flag.mean(), 1),
                             defects_prevented_per_month=round(yte[flag].sum() * pr * scale),
                             net_value_INR_per_month=round(nvf(yte, scores[best], t_) * scale)))
    res["sensitivity"] = sens

    # calibration (predicted vs observed by decile)
    d = pd.DataFrame(dict(s=scores[best], y=yte))
    d["bin"] = pd.qcut(d.s, 10, duplicates="drop")
    cal = d.groupby("bin", observed=True).agg(pred=("s", "mean"), obs=("y", "mean")).round(4)
    res["calibration_deciles"] = cal.reset_index(drop=True).to_dict("list")

    # permutation importance (on test)
    pi = permutation_importance(models[best], te[CAT + NUM], yte, scoring="average_precision",
                                n_repeats=5, random_state=0)
    res["importance"] = dict(sorted(zip(CAT + NUM, pi.importances_mean.round(4)), key=lambda x: -x[1]))

    # leakage demo: adding post-inspection defect_type would 'solve' the problem
    if "defect_type" in df.columns:
        X = pd.concat([tr, te])
        lk = Pipeline([("pre", ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT + ["defect_type"]), ("n", StandardScaler(), NUM)])),
                       ("clf", LogisticRegression(max_iter=500))]).fit(tr[CAT + NUM + ["defect_type"]], ytr)
        res["LEAKAGE_DEMO_ROC_AUC_with_defect_type"] = round(roc_auc_score(yte, lk.predict_proba(te[CAT + NUM + ["defect_type"]])[:, 1]), 3)

    json.dump(res, open(f"{out}/results.json", "w"), indent=2, default=str)
    pd.DataFrame(table).to_csv(f"{out}/test_metrics.csv", index=False)
    plot(te, yte, scores, cal, res, out)
    print(json.dumps(res, indent=2, default=str))

def plot(te, yte, scores, cal, res, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    col = dict(logistic="#2563eb", gboost="#c2410c", phase1_rule="#6b7280")
    for k, s in scores.items():
        if k == "phase1_rule":      # a yes/no rule is ONE point on the curve, not a curve
            f = s > 0; ax[0].scatter(yte[f].sum() / yte.sum(), yte[f].mean(), s=70, color=col[k], zorder=5, label=k)
            continue
        p, r, _ = precision_recall_curve(yte, s)
        ax[0].plot(r, p, label=k, color=col[k], lw=2)
    ax[0].axhline(yte.mean(), ls="--", color="k", lw=1, label="random")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test month)"); ax[0].legend(); ax[0].grid(alpha=.3)
    for k in ["logistic", "gboost"]:
        o = np.argsort(-scores[k]); c = np.cumsum(yte[o]) / yte.sum()
        ax[1].plot(np.arange(1, len(o) + 1) / len(o) * 100, c * 100, label=k, color=col[k], lw=2)
    ax[1].plot([0, 100], [0, 100], "--k", lw=1)
    ax[1].set(xlabel="% of units reviewed (highest risk first)", ylabel="% of defects caught", title="Cumulative capture"); ax[1].legend(); ax[1].grid(alpha=.3)
    ax[2].plot(cal.pred * 100, cal.obs * 100, "o-", color=col["gboost"]); m = max(cal.pred.max(), cal.obs.max()) * 100
    ax[2].plot([0, m], [0, m], "--k", lw=1); ax[2].set(xlabel="Predicted risk %", ylabel="Observed defect %", title="Calibration by decile"); ax[2].grid(alpha=.3)
    fig.suptitle("Phase 2 risk score on SYNTHETIC data - demonstrates the pipeline, not real results", fontsize=10, color="#b91c1c")
    fig.tight_layout(); fig.savefig(f"{out}/model_evaluation.png", dpi=150)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out", default=".")
    a = ap.parse_args(); main(a.data, a.out)
