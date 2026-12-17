"""Rank inverters by how far they fall below what the weather says they should produce."""
import json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from prep import load_plant, daylight, FEATURES

SEED = 42

def fleet_model(df: pd.DataFrame) -> HistGradientBoostingRegressor:
    """A 'healthy fleet' expectation: what an average inverter makes in this weather."""
    m = HistGradientBoostingRegressor(max_iter=400, random_state=SEED)
    m.fit(df[FEATURES].values, df["AC_POWER"].values)
    return m

def rank(df: pd.DataFrame, model, label: str) -> pd.DataFrame:
    """Shortfall of each inverter against what the weather says it should produce."""
    df = df.copy()
    df["EXPECTED"] = model.predict(df[FEATURES].values)
    df["RESIDUAL"] = df["AC_POWER"] - df["EXPECTED"]
    g = df.groupby("SOURCE_KEY")
    out = pd.DataFrame({
        "mean_actual_kW":   g["AC_POWER"].mean(),
        "mean_expected_kW": g["EXPECTED"].mean(),
        "mean_shortfall_kW": -g["RESIDUAL"].mean(),
        "dead_share":       g["AC_POWER"].apply(lambda s: (s == 0).mean()),
    })
    out["shortfall_pct"] = 100 * out["mean_shortfall_kW"] / out["mean_expected_kW"]
    out = out.sort_values("shortfall_pct", ascending=False).round(3)
    out.index.name = f"inverter ({label})"
    return out

def main() -> None:
    """Rank the inverters at both plants and flag those below the threshold."""
    p1, p2 = daylight(load_plant(1)), daylight(load_plant(2))

    # Within-plant: each inverter against its own fleet
    r1 = rank(p1, fleet_model(p1), "Plant 1")
    r2 = rank(p2, fleet_model(p2), "Plant 2")
    r1.to_csv("data/underperformance_plant1.csv")
    r2.to_csv("data/underperformance_plant2.csv")

    print("=== Plant 1: worst 3 of 22 (against its own fleet) ===")
    print(r1.head(3)[["mean_actual_kW", "mean_expected_kW", "shortfall_pct", "dead_share"]].to_string())
    print("\n=== Plant 2: worst 4 of 22 (against its own fleet) ===")
    print(r2.head(4)[["mean_actual_kW", "mean_expected_kW", "shortfall_pct", "dead_share"]].to_string())

    flagged = {"plant1": r1[r1.shortfall_pct > 5].index.tolist(),
               "plant2": r2[r2.shortfall_pct > 5].index.tolist()}
    print(f"\nflagged >5% shortfall: Plant 1 {len(flagged['plant1'])}/22, "
          f"Plant 2 {len(flagged['plant2'])}/22")
    json.dump(flagged, open("data/flagged.json", "w"), indent=2)

if __name__ == "__main__":
    main()
