"""Forecast inverter AC power under three validation schemes of increasing honesty."""
import json
import numpy as np, pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from prep import load_plant, daylight, FEATURES

SEED = 42

def sc(y, p) -> dict[str, float]:
    """Mean absolute error, root mean squared error and R2 for one set of predictions."""
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}

def models() -> dict:
    """The models compared, from a mean baseline up to tree ensembles."""
    return {
        "Mean baseline":      DummyRegressor(strategy="mean"),
        "Irradiation only":   make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge (all)":        make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3,3,13))),
        "Random forest":      RandomForestRegressor(300, min_samples_leaf=3, n_jobs=2, random_state=SEED),
        "Gradient boosting":  HistGradientBoostingRegressor(max_iter=400, random_state=SEED),
    }

def fit_eval(mdl, Xtr, ytr, Xte, yte) -> dict[str, float]:
    """Fit on one split and score on another."""
    mdl.fit(Xtr, ytr)
    return sc(yte, mdl.predict(Xte))

def main() -> None:
    """Score every model under all three validation schemes."""
    p1, p2 = daylight(load_plant(1)), daylight(load_plant(2))
    res = {}

    # ---- 1. random split: adjacent 15-minute rows are near-duplicates, so this leaks
    X, y = p1[FEATURES].values, p1["AC_POWER"].values
    res["random (Plant 1)"] = {}
    for name, m in models().items():
        f = ["IRRADIATION"] if name == "Irradiation only" else FEATURES
        Xi = p1[f].values
        pred = cross_val_predict(m, Xi, y, cv=KFold(5, shuffle=True, random_state=SEED))
        res["random (Plant 1)"][name] = sc(y, pred)

    # ---- 2. forward in time: train on the first 24 days, predict the last 10
    cut = p1["DAY_INDEX"].max() - 9
    tr, te = p1[p1.DAY_INDEX < cut], p1[p1.DAY_INDEX >= cut]
    res["forward in time (Plant 1)"] = {}
    for name, m in models().items():
        f = ["IRRADIATION"] if name == "Irradiation only" else FEATURES
        res["forward in time (Plant 1)"][name] = fit_eval(
            m, tr[f].values, tr.AC_POWER.values, te[f].values, te.AC_POWER.values)

    # ---- 3. a plant the model has never seen
    res["Plant 1 -> Plant 2"] = {}
    for name, m in models().items():
        f = ["IRRADIATION"] if name == "Irradiation only" else FEATURES
        res["Plant 1 -> Plant 2"][name] = fit_eval(
            m, p1[f].values, p1.AC_POWER.values, p2[f].values, p2.AC_POWER.values)

    json.dump(res, open("data/results.json", "w"), indent=2)
    for split in res:
        print(f"\n--- {split} ---")
        for name, r in res[split].items():
            print(f"  {name:20s} MAE {r['MAE']:7.1f} kW   RMSE {r['RMSE']:7.1f}   R2 {r['R2']:6.3f}")
    print(f"\ntrain days < {cut}, test days >= {cut}; test rows {len(te)}")

if __name__ == "__main__":
    main()
