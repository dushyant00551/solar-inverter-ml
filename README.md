# Solar inverter forecasting and underperformance detection

Two solar plants in India, 34 days, 22 inverters each, readings every 15 minutes.
Two questions: **how much power should an inverter be making right now**, and
**which inverters are not making it?**

> **Result at a glance** — AC power is predicted to **R² 0.96** within a plant, but transfer
> to a second plant collapses to **R² 0.10**. That collapse is the measurement: it traces to
> a different irradiation–power response, and ranking inverters against a fleet model flags
> **6 of 22** at the weaker plant, one of them dead for 17.5% of daylight.

## Data

| | |
|---|---|
| Source | Kaggle, "Solar Power Generation Data" (Ani Kannal) |
| Period | 15 May – 17 June 2020 |
| Plant 1 | 68,774 rows merged, 35,428 in daylight, 22 inverters |
| Plant 2 | 67,698 rows merged, 33,678 in daylight, 22 inverters |
| Weather | ambient temperature, module temperature, irradiation, at plant level |
| Target | `AC_POWER` per inverter |

**Three things had to be fixed before modelling.**

1. `DAILY_YIELD` and `TOTAL_YIELD` are cumulative counters. They encode the answer and
   were dropped — keeping them gives a near-perfect score that means nothing.
2. The two plants store dates in different formats (`15-05-2020 00:00` against
   `2020-05-15 00:00:00`), so parsing tries both.
3. `DC_POWER` is on a roughly tenfold different scale between the plants
   (AC/DC ratio 0.10 at Plant 1 against 0.98 at Plant 2), so only AC power is comparable.

Night rows were removed (irradiation ≤ 0.02). They are trivially zero and would inflate
every score.

## Part 1 — Forecasting

Three validation schemes, each harder than the last.

| Model | Random split | Forward in time | Plant 1 → Plant 2 |
|---|---|---|---|
| Mean baseline | 0.00 | −0.01 | −0.09 |
| Irradiation only (linear) | 0.952 | 0.953 | 0.069 |
| Ridge, all features | 0.956 | **0.958** | 0.071 |
| Random forest | **0.967** | 0.944 | 0.100 |
| Gradient boosting | 0.966 | 0.947 | 0.096 |

*(R² on held-out data. Best model's MAE: 31.8 kW random, 38.2 kW forward, 164 kW across plants.)*

![Validation comparison](figures/02_validation.png)

*The harder the test, the smaller the score.*

### What the three columns show

**Random split flatters the models.** Readings 15 minutes apart are nearly identical, so a
random split puts near-copies of the test rows into training. The random forest looks best
here precisely because it is the model most able to memorise them.

**Forward in time reverses the ranking.** Train on the first 24 days, test on the last 10,
and ridge regression (0.958) overtakes the random forest (0.944). The tree had been
exploiting temporal near-duplicates; once that is removed, the simpler model generalises
better. **A tree beating a linear model on a random split is not evidence that the problem
is non-linear.**

**A new plant breaks everything.** R² falls from 0.97 to 0.10 and the error multiplies by
five. Every model fails equally, which says the problem is the data, not the algorithm.

### Why the transfer fails

![Plants respond differently](figures/01_plants_differ.png)

*The same irradiation produces substantially less power at Plant 2.*


Fitting AC power against irradiation separately for each plant:

- Plant 1: `AC = 1251 × irradiation + 34`
- Plant 2: `AC = 744 × irradiation + 142`

Plant 2 converts the same sunlight into substantially less power. Its inverter-to-inverter
spread is also far wider (1.66× between best and worst, against 1.15× at Plant 1), and some
of its inverters sit at zero output during daylight up to 19.6% of the time.

So the model did not fail at Plant 2. **Plant 2 is underperforming**, and the model's
failure to transfer is the measurement of that.

## Part 2 — Finding the bad inverters

Train a "healthy fleet" model on all inverters at a plant, then ask each inverter how far
it falls below what the weather says it should produce.

![Inverter ranking](figures/03_inverter_ranking.png)

*Six of 22 inverters at Plant 2 fall more than 5% below the fleet expectation.*

**Plant 2, worst four of 22:**

| Inverter | Actual (kW) | Expected (kW) | Shortfall | Zero output in daylight |
|---|---|---|---|---|
| Quc1TzYxW2pYoWX | 340 | 489 | **30.5%** | 17.5% |
| Et9kgGMDl729KT4 | 369 | 489 | 24.5% | 19.2% |
| LYwnQax7tkwH5Cb | 385 | 488 | 21.2% | 19.6% |
| rrq4fwE8jgrTyWY | 410 | 488 | 16.0% | 16.6% |

**Plant 1, worst two of 22:** bvBOhCH3iADSZry at 9.2% and 1BY6WEcLGh8j5v7 at 7.8%, with
almost no zero-output time (1.2–1.4%).

At a 5% threshold: **6 of 22 flagged at Plant 2, 2 of 22 at Plant 1.**

The two plants fail in different ways. Plant 2's inverters cut out completely for hours at
a time — `figures/04_fault_day.png` shows one dropping from 730 kW to exactly zero for
three and a half hours while the weather says it should be making 800. Plant 1's two are
never offline; they simply run a little below their neighbours, which looks more like
soiling or mild degradation than a fault.

![One fault day](figures/04_fault_day.png)

*The worst inverter drops to exactly zero for three and a half hours while the weather says it should be making 800 kW.*

## Limits

- Weather is measured once per plant, not per inverter, so local shading or soiling cannot
  be separated from inverter faults.
- 34 days is too short to separate seasonal effects from degradation.
- "Expected" is defined by the fleet's own median behaviour. If every inverter at a plant
  were equally degraded, this method would see nothing.
- No fault labels exist, so flagged inverters are candidates for inspection, not confirmed
  failures.

## Walkthrough

`notebooks/solar_inverter_walkthrough.ipynb` steps through the merge, all three validation schemes, why the cross-plant transfer
fails and how that failure becomes the underperformance detector, with the output of each step visible.

## Reproducing

```bash
pip install scikit-learn pandas matplotlib
# place the four Kaggle CSVs in data/
python src/prep.py
python src/model.py             # ~3 min
python src/underperformance.py
python src/figures.py
```

## Files

```
notebooks/         a step-by-step walkthrough of the analysis
src/prep.py               merge generation with weather, build features
src/model.py              three validation schemes
src/underperformance.py   per-inverter shortfall ranking
src/figures.py            four figures
data/results.json         every metric above
data/underperformance_plant*.csv   full 22-inverter rankings
```
