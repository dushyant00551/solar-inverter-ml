import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from prep import load_plant, daylight, FEATURES

C = {"p1": "#4C72B0", "p2": "#DD8452", "bad": "#C44E52", "ref": "#555555"}
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})

def main() -> None:
    """Write the four figures."""
    p1, p2 = daylight(load_plant(1)), daylight(load_plant(2))
    res = json.load(open("data/results.json"))
    r2tab = pd.read_csv("data/underperformance_plant2.csv", index_col=0)

    # 1. the two plants respond differently to the same sunlight
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for d, k, lab in [(p1, "p1", "Plant 1"), (p2, "p2", "Plant 2")]:
        s = d.sample(6000, random_state=0)
        ax.scatter(s.IRRADIATION, s.AC_POWER, s=2, alpha=0.18, color=C[k], label=lab)
        a, b = np.polyfit(d.IRRADIATION, d.AC_POWER, 1)
        xs = np.linspace(0, d.IRRADIATION.max(), 50)
        ax.plot(xs, a * xs + b, color=C[k], lw=2)
    ax.set_xlabel("irradiation"); ax.set_ylabel("AC power (kW)")
    ax.set_title("Same weather, different output")
    ax.legend(frameon=False, markerscale=6)
    fig.tight_layout(); fig.savefig("figures/01_plants_differ.png"); plt.close(fig)

    # 2. how the score falls as the test gets honest
    splits = list(res); models_ = ["Irradiation only", "Ridge (all)", "Random forest", "Gradient boosting"]
    x = np.arange(len(splits)); w = 0.2
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    for i, m in enumerate(models_):
        ax.bar(x + (i - 1.5) * w, [res[s][m]["R2"] for s in splits], w, label=m)
    ax.set_xticks(x); ax.set_xticklabels([s.replace(" (", "\n(") for s in splits], fontsize=8)
    ax.set_ylabel("R$^2$ on held-out data"); ax.axhline(0, color=C["ref"], lw=0.8)
    ax.set_title("The harder the test, the smaller the score")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig("figures/02_validation.png"); plt.close(fig)

    # 3. inverter ranking at Plant 2
    t = r2tab.sort_values("shortfall_pct")
    cols = [C["bad"] if v > 5 else C["p1"] for v in t.shortfall_pct]
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    ax.barh(range(len(t)), t.shortfall_pct, color=cols)
    ax.set_yticks(range(len(t))); ax.set_yticklabels(t.index, fontsize=6)
    ax.axvline(5, color=C["ref"], ls="--", lw=1)
    ax.set_xlabel("shortfall vs fleet expectation (%)")
    ax.set_title("Plant 2: 6 of 22 inverters underperform\n(red = flagged, dashed = 5% threshold)")
    fig.tight_layout(); fig.savefig("figures/03_inverter_ranking.png"); plt.close(fig)

    # 4. one bad day for the worst inverter
    worst = r2tab.index[0]
    m = HistGradientBoostingRegressor(max_iter=400, random_state=42).fit(
        p2[FEATURES].values, p2.AC_POWER.values)
    d = p2[p2.SOURCE_KEY == worst].copy()
    d["EXPECTED"] = m.predict(d[FEATURES].values)
    day = d[d.DATE == sorted(d.DATE)[12]]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.plot(day.DATE_TIME, day.EXPECTED, color=C["ref"], lw=1.6, ls="--", label="expected from weather")
    ax.plot(day.DATE_TIME, day.AC_POWER, color=C["bad"], lw=1.8, label="actual")
    ax.set_ylabel("AC power (kW)"); ax.set_title(f"Inverter {worst}, {sorted(d.DATE)[12]}")
    ax.legend(frameon=False, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout(); fig.savefig("figures/04_fault_day.png"); plt.close(fig)
    print("figures written; worst inverter:", worst)

if __name__ == "__main__":
    main()
