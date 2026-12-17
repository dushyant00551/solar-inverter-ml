"""Load, clean and merge inverter generation with plant weather sensors."""
import numpy as np, pandas as pd

FEATURES = ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE",
            "TEMP_RISE", "TOD_SIN", "TOD_COS", "DAY_INDEX"]

def _dt(s: pd.Series) -> pd.Series:
    """The two plants use different date formats, so try both."""
    out = pd.to_datetime(s, format="%d-%m-%Y %H:%M", errors="coerce")
    bad = out.isna()
    if bad.any():
        out[bad] = pd.to_datetime(s[bad], errors="coerce")
    return out

def load_plant(n: int, root: str = "data") -> pd.DataFrame:
    """Merge one plant's inverter readings with its weather sensors and add features."""
    gen = pd.read_csv(f"{root}/Plant_{n}_Generation_Data.csv")
    wth = pd.read_csv(f"{root}/Plant_{n}_Weather_Sensor_Data.csv")
    gen["DATE_TIME"] = _dt(gen["DATE_TIME"])
    wth["DATE_TIME"] = _dt(wth["DATE_TIME"])

    # DAILY_YIELD and TOTAL_YIELD are cumulative counters: they encode the answer, so drop them.
    gen = gen[["DATE_TIME", "SOURCE_KEY", "AC_POWER"]]
    wth = wth[["DATE_TIME", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]]

    df = gen.merge(wth, on="DATE_TIME", how="inner")
    df["PLANT"] = n
    df["TEMP_RISE"] = df["MODULE_TEMPERATURE"] - df["AMBIENT_TEMPERATURE"]
    tod = df["DATE_TIME"].dt.hour * 60 + df["DATE_TIME"].dt.minute
    df["TOD_SIN"] = np.sin(2 * np.pi * tod / 1440)
    df["TOD_COS"] = np.cos(2 * np.pi * tod / 1440)
    df["DAY_INDEX"] = (df["DATE_TIME"] - df["DATE_TIME"].min()).dt.days
    df["DATE"] = df["DATE_TIME"].dt.date
    return df.dropna(subset=FEATURES + ["AC_POWER"]).reset_index(drop=True)

def daylight(df: pd.DataFrame, thresh: float = 0.02) -> pd.DataFrame:
    """Night rows are trivially zero and would inflate every score."""
    return df[df["IRRADIATION"] > thresh].reset_index(drop=True)

if __name__ == "__main__":
    for n in (1, 2):
        d = load_plant(n)
        dl = daylight(d)
        print(f"Plant {n}: {len(d)} rows merged, {len(dl)} daylight, "
              f"{d.SOURCE_KEY.nunique()} inverters, "
              f"{d.DATE_TIME.min().date()} to {d.DATE_TIME.max().date()}, "
              f"AC mean {dl.AC_POWER.mean():.0f} kW")
