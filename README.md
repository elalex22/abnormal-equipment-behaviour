# Detecting abnormal equipment behaviour – prototype

Data provided for a take-home exercise.

```bash
pip install -r requirements.txt   # Python 3.13, pinned versions
python anomaly_detection.py        # prints all numbers, writes figures/ and alerts_explained.csv (seed = 42)
```
The script has `# %%` cells, so it also opens as a notebook in VS Code or Jupyter. `run_output.txt` is the output of my last run.

One rule I kept throughout: `is_anomaly` is only used for evaluation. Every model, scaling statistic and threshold is learned on the first 60 % of the data (rows 0–1199). The last 40 % (rows 1200–1999) is the test set, with no shuffling.

## 1. What I noticed in the data
* 30 missing values, all isolated. I forward-filled them and marked which rows were filled.
* The machine runs in three load regimes (about 0.3, 0.65 and 0.9), and both sensors follow the load closely (correlation 0.93 for temperature, 0.97 for vibration on train).
* Vibration reacts to load straight away, but temperature lags behind, like an oven that takes time to heat up and cool down. Using a smoothed load (EWMA, span 12 ≈ 2 h) for temperature reduced the error on train from 1.59 °C to 1.38 °C.
* Looking at the labels afterwards, the anomalies come in three shapes:
  1. **Short spikes**: about 30 min of high vibration, at any load.
  2. **Slow degradation** (rows 1420–1559): both sensors creep up over hours at high load.
  3. **Wrong level for the load** (rows 1750–1799): vibration around 3.2 mm/s at load 0.35. That value is normal at high load, so a fixed limit on the raw value would never catch it.

## 2. What I compared
* **A. Rolling robust z-score** (simple baseline): how far is each reading from the median of the previous 6 hours?
* **B. Load residual** (my main approach): a robust linear regression (Huber) predicts each sensor from the load. The question becomes "is this reading normal *for this load*?"
* **C. Isolation Forest** (an off-the-shelf ML reference) on load, temperature, vibration and smoothed load.

All three use the same rule: the threshold is the 99th percentile of the train score, and an alert needs 2 of the last 3 readings above it. Alerts less than 1 h apart count as one event.

## 3. Results on the test set (4 labelled events)
| Method | Events caught | Delay (rows of 10 min) | False alerts / 1,000 rows | Point precision | Point recall |
|---|---|---|---|---|---|
| A. Rolling z-score | 1/4 | 1 | 1.25 | 0.40 | 0.01 |
| **B. Load residual** | **4/4** | 1, 37, 1, 0 | **0** | **0.97** | **0.77** |
| C. Isolation Forest | 0/4 | – | 0 | – | 0.00 |

To check this was not luck with one threshold, I also tried other percentiles (I did not use this to choose):

| Train percentile | A (events · FA per 1k) | B | C |
|---|---|---|---|
| 95 | 3/4 · 1.2 | 4/4 · 1.2 | 4/4 · 1.2 |
| 98 | 2/4 · 1.2 | 4/4 · 0.0 | 1/4 · 1.2 |
| **99 (used)** | 1/4 · 1.2 | 4/4 · 0.0 | 0/4 · 0.0 |
| 99.5 | 1/4 · 0.0 | 4/4 · 0.0 | 0/4 · 0.0 |
| 99.9 | 0/4 · 0.0 | 2/4 · 0.0 | 0/4 · 0.0 |

B is never behind A or C. With only 4 events these numbers are indicative, not statistically solid.

**Why A and C struggle:** normal load changes look "abnormal" to them. Of their 12 highest train scores, 10 (A) and 8 (C) are within an hour of a load step. Their thresholds end up set by those load changes, which puts them above the real anomalies. B has none of its top scores near a load step. Plots: `figures/02_test_scores_alerts.png` and `figures/03_sensor_vs_load.png`.

## 4. Looking at the errors
* **False positive (A, rows 1562–1563).** This is right after the degradation ends. The machine is back to normal, but A's 6-hour window still remembers the bad values, so the *return to normal* looks strange. A rolling baseline slowly "learns" a degradation: it misses it on the way up and alarms on the way down.
* **False negative (B, start of the degradation, rows 1420–1456).** B alerts 37 rows (about 6 h) late. In the first ~10 rows the signals show nothing yet. After that, only 4 separate rows cross the threshold, never 2 of 3 in a row. This is what motivated the CUSUM in section 5.
* **False positive at a looser threshold (B, rows 1636–1638, 95th percentile only).** Vibration slightly *below* expected. I kept the score two-sided on purpose, because a reading that is too low can mean a sensor fault.
* **A surprise in preprocessing (train, row 1050).** One reading looks like a sensor glitch (80.3 °C with very low vibration). The next value was missing, so forward fill copied the glitch and the 2-of-3 rule turned it into an alert. Lesson: filled-in values should not count towards persistence.

## 5. Improvement 1: CUSUM for slow drifts (method D)
The point detector waits for one big deviation, but a slow degradation gives many small ones. CUSUM adds them up: each row adds its residual minus an allowance k, the sum never goes below 0, and it alarms when it passes h. The final alert is B's alert OR the CUSUM alarm.

Textbook settings gave 21 alarms on train, because the residuals are autocorrelated (0.62 and 0.52). So I chose k and h on train, without labels: no more train alarms than B already gives (3), and the shortest expected delay. Result: k = 1, h = 6.

| Test set | B | **D (B + CUSUM)** |
|---|---|---|
| Events caught | 4/4 | 4/4 |
| Delay on slow degradation | 37 rows (6 h 10 min) | **19 rows (3 h 10 min)** |
| False alerts / 1,000 rows | 0 | 0 |
| Point precision / recall | 0.97 / 0.77 | 0.88 / 0.89 |

The costs: alerts last a bit longer after each event (lower precision), and there is one new alarm on train after a big load drop, where the machine cools more slowly than my temperature model expects. CUSUM amplifies any small, steady error in the model. See `figures/04_cusum_before_after.png`.

## 6. Improvement 2: explained alerts
Each alert becomes one line an operator can read (`alerts_explained.csv`), for example:

```
13 Jan 03:40 -> 13 Jan 13:50 (620 min) | sustained deviation, first raised by point detector |
vibration: 3.7 mm/s vs 2.0 expected at load 0.40 (low regime) = +11.1 sigma at 13 Jan 06:00 |
temperature: max 2.1 sigma | note: some readings imputed
```
It tells the operator which sensor, how far from expected for the current load, and whether some readings were filled in. It costs almost nothing, because B already computes the expected value.

## 7. Limitations and next steps
* One train/test split and 4 test events: I would move to walk-forward evaluation with periodic refits.
* The train data contains unlabelled anomalies. I used robust methods (Huber, median/MAD) instead of removing them with labels.
* Next, in order: a better thermal model (separate heating and cooling), not counting filled-in values towards persistence, monitoring residual drift to know when to refit, and setting the alert budget with operations based on the cost of an inspection versus a missed event, using operator feedback on each alert as future labels.
