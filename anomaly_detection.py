# Detecting abnormal equipment behaviour - exploratory prototype
#
# Run: python anomaly_detection.py
# The "# %%" markers let you run it cell by cell in VS Code / Jupyter.
#
# Rule I followed: is_anomaly is only used in the evaluation part.
# Everything else (models, thresholds, parameters) is learned from the train window.

# %%
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import HuberRegressor

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

SEED = 42
np.random.seed(SEED)
BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)

SENSORS = ["temperature", "vibration"]
TRAIN_FRAC = 0.6        # first 60% to fit, last 40% to test
ROLL_WINDOW = 36        # 36 rows x 10 min = 6 h
THRESH_QUANTILE = 0.99  # alert if score is above the 99th percentile of train
PERSIST_K = 2           # need 2 of the last 3 rows above threshold
PERSIST_M = 3
MERGE_GAP = 6           # alerts less than 1 h apart count as one


# %% 1. Load data and explore
df = pd.read_csv(BASE / "data" / "equipment_sensor_data.csv", parse_dates=["timestamp"])
print(df.shape)
print("missing values:")
print(df.isna().sum())

# remember which rows had gaps, then fill them with the last known value
# (forward fill only uses the past, like a live system would)
signal_cols = ["load", "temperature", "vibration"]
df["imputed"] = df[signal_cols].isna().any(axis=1)
df[signal_cols] = df[signal_cols].ffill()

# time split, no shuffling
split = int(len(df) * TRAIN_FRAC)
train = df.iloc[:split].copy()
test = df.iloc[split:].copy()
print(f"train: rows 0-{split - 1}, {train.timestamp.min()} -> {train.timestamp.max()}")
print(f"test:  rows {split}-{len(df) - 1}, {test.timestamp.min()} -> {test.timestamp.max()}")

# the machine runs in three load regimes (~0.3, ~0.65, ~0.9)
df["regime"] = pd.cut(df.load, [0, 0.45, 0.75, 1.01], labels=["low", "mid", "high"])
print(df.regime.value_counts())
print("correlation with load (train):")
print(train[["load", "temperature", "vibration"]].corr()["load"].round(3))

# %%
fig, ax = plt.subplots(3, 1, figsize=(14, 7), sharex=True)
for i, col in enumerate(signal_cols):
    ax[i].plot(df.index, df[col], lw=0.7, color="#444")
    ax[i].set_ylabel(col)
    # labels drawn only to look at the data, not used anywhere
    ax[i].fill_between(df.index, df[col].min(), df[col].max(), where=df.is_anomaly == 1,
                       color="tab:red", alpha=0.2, label="is_anomaly")
    ax[i].axvline(split, color="tab:blue", ls="--")
ax[0].legend(loc="upper left")
ax[0].set_title("Raw signals (dashed line = train/test split)")
ax[2].set_xlabel("row (10 min steps)")
plt.tight_layout()
plt.savefig(FIG / "01_signals.png", dpi=120)
plt.close()


# %% 2. Method A: rolling robust z-score (compare with the last 6 h)
def robust_rolling_z(series, window):
    # shift(1) so the current row is not part of its own baseline
    past = series.shift(1)
    median = past.rolling(window, min_periods=window // 2).median()
    # note: approximate rolling MAD (each value vs the median at its own time)
    mad = (past - median).abs().rolling(window, min_periods=window // 2).median()
    return (series - median) / (1.4826 * mad + 1e-9)


z_temp = robust_rolling_z(df["temperature"], ROLL_WINDOW).abs()
z_vib = robust_rolling_z(df["vibration"], ROLL_WINDOW).abs()
df["score_zscore"] = np.maximum(z_temp, z_vib)  # worst of the two sensors


# %% 3. Method B: residual vs load (is the reading normal for this load?)
def mad(values):
    median = np.median(values)
    return 1.4826 * np.median(np.abs(values - median))


# temperature lags load, so it gets a smoothed load too (EWMA, only uses the past).
# pick the smoothing span that predicts temperature best on train (no labels needed)
span_errors = {}
for span in [1, 3, 6, 12, 24, 36]:
    X = pd.DataFrame({"load": df.load, "load_ewm": df.load.ewm(span=span, adjust=False).mean()})
    model = HuberRegressor().fit(X.iloc[:split], train.temperature)
    residual = train.temperature - model.predict(X.iloc[:split])
    span_errors[span] = mad(residual.values)
best_span = min(span_errors, key=span_errors.get)
print("temperature error by span:", {s: round(float(e), 3) for s, e in span_errors.items()})
print("chosen span:", best_span)

df["load_ewm"] = df.load.ewm(span=best_span, adjust=False).mean()
inputs = {"temperature": ["load", "load_ewm"], "vibration": ["load"]}

# Huber = linear regression that is not pulled by outliers (train has unlabeled anomalies)
models = {}
for sensor in SENSORS:
    model = HuberRegressor().fit(df[inputs[sensor]].iloc[:split], train[sensor])
    models[sensor] = model

    df[f"expected_{sensor}"] = model.predict(df[inputs[sensor]])
    residual = df[sensor] - df[f"expected_{sensor}"]

    # express the residual in "sigmas" using train statistics only
    train_residual = residual.iloc[:split].values
    df[f"residual_z_{sensor}"] = (residual - np.median(train_residual)) / mad(train_residual)
    print(f"{sensor}: coef={np.round(model.coef_, 3)}, intercept={model.intercept_:.2f}, "
          f"train MAD={mad(train_residual):.3f}")

# two-sided on purpose: a reading that is too LOW can be a sensor fault
df["score_residual"] = np.maximum(df.residual_z_temperature.abs(), df.residual_z_vibration.abs())


# %% 4. Method C: Isolation Forest (ML reference)
if_inputs = ["load", "temperature", "vibration", "load_ewm"]
iso = IsolationForest(n_estimators=300, contamination="auto", random_state=SEED)
iso.fit(df[if_inputs].iloc[:split])
df["score_iforest"] = -iso.score_samples(df[if_inputs])  # sklearn gives lower = more anomalous, so flip it


# %% 5. From scores to alerts
METHODS = {
    "A_rolling_robust_z": "score_zscore",
    "B_load_residual": "score_residual",
    "C_isolation_forest": "score_iforest",
}


def to_events(flags, merge_gap=0):
    """Turn a 0/1 array into (start, end) blocks. Blocks with <= merge_gap zeros between them are merged."""
    rows = np.flatnonzero(flags)
    if len(rows) == 0:
        return []
    events = []
    start = rows[0]
    previous = rows[0]
    for row in rows[1:]:
        gap = row - previous - 1
        if gap > merge_gap:
            events.append((start, previous))
            start = row
        previous = row
    events.append((start, previous))
    return events


def alerts_from_score(score, threshold):
    above = (score > threshold).astype(int)
    # alert only if at least 2 of the last 3 rows are above the threshold
    count_last_rows = above.rolling(PERSIST_M, min_periods=1).sum()
    return (count_last_rows >= PERSIST_K).astype(int).values


# threshold = 99th percentile of the train score, same alarm budget for every method
thresholds = {}
for name, score_col in METHODS.items():
    thresholds[name] = float(np.nanquantile(df[score_col].iloc[:split], THRESH_QUANTILE))
    df[f"alert_{name}"] = alerts_from_score(df[score_col], thresholds[name])
print("thresholds:", {name: round(t, 3) for name, t in thresholds.items()})


# %% 5b. CUSUM on the residual, to catch slow drifts earlier
# A slow drift gives many small deviations that never cross the threshold on their own.
# CUSUM adds them up: S = max(0, S + z - k), alarm when S > h.
# Each row adds at most 4 sigma (spikes are caught by method B anyway) and S is capped at 2h
# so it empties quickly after the event.
Z_CLIP = 4.0
DELTA = 1.5  # size of the drift (in sigma) used to compare delays


def cusum_upper(z_values, k, h):
    total = 0.0
    out = np.zeros(len(z_values))
    for i, z in enumerate(np.nan_to_num(z_values)):
        total = total + min(z, Z_CLIP) - k
        total = max(0.0, total)
        total = min(total, 2 * h)
        out[i] = total
    return out


def cusum_both_sensors(data, k, h):
    s_temp = cusum_upper(data.residual_z_temperature.values, k, h)
    s_vib = cusum_upper(data.residual_z_vibration.values, k, h)
    return np.maximum(s_temp, s_vib)


# residuals are autocorrelated, so textbook k/h give too many alarms. I pick k and h on train:
# no more train alarms than method B already gives, and the shortest expected delay h / (DELTA - k)
print("autocorrelation of train residuals:",
      round(df.residual_z_temperature.iloc[:split].autocorr(), 2),
      round(df.residual_z_vibration.iloc[:split].autocorr(), 2))
budget = len(to_events(df.alert_B_load_residual.values[:split], MERGE_GAP))

options = []
for k in [0.5, 1.0]:
    for h in [4, 5, 6, 8, 10, 12]:
        s = cusum_both_sensors(df, k, h)
        train_alarms = len(to_events((s[:split] > h).astype(int), MERGE_GAP))
        options.append({"k": k, "h": h, "train_alarms": train_alarms, "approx_delay": h / (DELTA - k)})
options = pd.DataFrame(options)
print(f"CUSUM options on train (budget = {budget} alarms):")
print(options)

allowed = options[options.train_alarms <= budget]
best = allowed.sort_values(["approx_delay", "h"]).iloc[0]
CUSUM_K = float(best.k)
CUSUM_H = float(best.h)
print(f"chosen: k = {CUSUM_K}, h = {CUSUM_H}")

df["score_cusum"] = cusum_both_sensors(df, CUSUM_K, CUSUM_H)
df["alert_cusum"] = (df.score_cusum > CUSUM_H).astype(int)
# method D = method B or CUSUM
df["alert_D_residual_plus_cusum"] = (df.alert_B_load_residual | df.alert_cusum).astype(int)


# %% 6. Evaluation on test (first time is_anomaly is used)
def evaluate(data, alert_col):
    truth = data.is_anomaly.values
    alerts = data[alert_col].values
    offset = data.index[0]

    true_positives = int(((truth == 1) & (alerts == 1)).sum())
    false_positives = int(((truth == 0) & (alerts == 1)).sum())
    false_negatives = int(((truth == 1) & (alerts == 0)).sum())

    # event level: was each real event caught, and how late?
    real_events = to_events(truth)
    detected = 0
    delays = []
    for start, end in real_events:
        alert_rows = np.flatnonzero(alerts[start:end + 1])
        if len(alert_rows) > 0:
            detected += 1
            delays.append(int(alert_rows[0]))

    # a false alert = an alert event with no anomaly inside
    false_alerts = []
    for start, end in to_events(alerts, MERGE_GAP):
        if truth[start:end + 1].sum() == 0:
            false_alerts.append((int(start + offset), int(end + offset)))

    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else np.nan
    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else np.nan
    return {
        "point_precision": precision,
        "point_recall": recall,
        "events_detected": f"{detected}/{len(real_events)}",
        "delay_rows_per_detected_event": delays,  # rows of 10 min
        "alert_events": len(to_events(alerts, MERGE_GAP)),
        "false_alert_events": len(false_alerts),
        "false_alerts_per_1000_rows": 1000 * len(false_alerts) / len(data),
        "false_alert_list": false_alerts,
    }


test_data = df.iloc[split:]
results = {}
for name in METHODS:
    results[name] = evaluate(test_data, f"alert_{name}")
results["D_residual_plus_cusum"] = evaluate(test_data, "alert_D_residual_plus_cusum")

summary = pd.DataFrame(results).T.drop(columns="false_alert_list")
print(f"\nTEST results (rows {split}-{len(df) - 1}):")
print(summary.round(2))

test_events = [(int(s + split), int(e + split)) for s, e in to_events(test_data.is_anomaly.values)]
print("real anomaly events in test:", test_events)
for name in METHODS:
    print(name, "false alerts:", results[name]["false_alert_list"])

# %% threshold sensitivity (just to report, the threshold above was not chosen from this)
rows = []
for q in [0.95, 0.98, 0.99, 0.995, 0.999]:
    for name, score_col in METHODS.items():
        threshold = float(np.nanquantile(df[score_col].iloc[:split], q))
        tmp = test_data.copy()
        tmp["alert"] = alerts_from_score(tmp[score_col], threshold)
        r = evaluate(tmp, "alert")
        rows.append({"quantile": q, "method": name, "events": r["events_detected"],
                     "false_alerts_per_1000": round(r["false_alerts_per_1000_rows"], 1)})
print(pd.DataFrame(rows))


# %% 7. Plots
t = test_data
fig, ax = plt.subplots(4, 1, figsize=(14, 9), sharex=True)
ax[0].plot(t.index, t.load, color="#444", lw=0.7)
ax[0].set_ylabel("load")
ax[0].fill_between(t.index, 0, 1, where=t.is_anomaly == 1, color="tab:red", alpha=0.2, label="true anomaly")
ax[0].legend(loc="upper left")
for i, (name, score_col) in enumerate(METHODS.items(), start=1):
    alert_rows = t.index[t[f"alert_{name}"] == 1]
    ax[i].plot(t.index, t[score_col], lw=0.7, color="#444")
    ax[i].axhline(thresholds[name], color="tab:orange", ls="--", lw=1)
    ax[i].fill_between(t.index, 0, t[score_col].max(), where=t.is_anomaly == 1, color="tab:red", alpha=0.15)
    ax[i].scatter(alert_rows, [thresholds[name]] * len(alert_rows), marker="|", color="tab:blue", s=80, label="alert")
    ax[i].set_ylabel(name, fontsize=8)
    ax[i].legend(loc="upper left", fontsize=8)
ax[1].set_title("Test window: score, threshold (orange), alerts (blue), true anomalies (red)")
ax[3].set_xlabel("row")
plt.tight_layout()
plt.savefig(FIG / "02_test_scores_alerts.png", dpi=120)
plt.close()

# CUSUM before/after on the slow drift
w = df.loc[1380:1600]
fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
ax[0].plot(w.index, np.maximum(w.residual_z_temperature, w.residual_z_vibration), color="#444", lw=0.8,
           label="max residual z")
ax[0].axhline(thresholds["B_load_residual"], color="tab:orange", ls="--", lw=1, label="point threshold")
ax[1].plot(w.index, w.score_cusum, color="#444", lw=0.8, label="CUSUM S")
ax[1].axhline(CUSUM_H, color="tab:orange", ls="--", lw=1, label="h")
for a in ax:
    a.fill_between(w.index, *a.get_ylim(), where=w.is_anomaly == 1, color="tab:red", alpha=0.12, label="true anomaly")
first_b = w.index[w.alert_B_load_residual == 1][0]
first_d = w.index[w.alert_D_residual_plus_cusum == 1][0]
ax[0].axvline(first_b, color="tab:blue", lw=1.5, label=f"first B alert: row {first_b}")
ax[1].axvline(first_d, color="tab:blue", lw=1.5, label=f"first D alert: row {first_d}")
ax[0].legend(loc="upper left", fontsize=8)
ax[1].legend(loc="upper left", fontsize=8)
ax[0].set_title("Slow drift: point detector vs CUSUM")
ax[1].set_xlabel("row")
plt.tight_layout()
plt.savefig(FIG / "04_cusum_before_after.png", dpi=120)
plt.close()

# sensors vs load
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
colors = np.where(df.is_anomaly == 1, "tab:red", "#999")
for i, sensor in enumerate(SENSORS):
    ax[i].scatter(df.load, df[sensor], s=4, c=colors)
    ax[i].set_xlabel("load")
    ax[i].set_ylabel(sensor)
ax[0].set_title("Sensors vs load (red = labelled anomaly)")
plt.tight_layout()
plt.savefig(FIG / "03_sensor_vs_load.png", dpi=120)
plt.close()


# %% 8. Look at the errors (explained in README)
cols_to_show = ["load", "temperature", "vibration", "is_anomaly", "score_zscore", "score_residual",
                "residual_z_temperature", "residual_z_vibration"]

for name in METHODS:
    if results[name]["false_alert_list"]:
        start, end = results[name]["false_alert_list"][0]
        print(f"\n{name}: false alert at rows {start}-{end}")
        print(df.loc[max(split, start - 3):end + 3, cols_to_show].round(2))

drift_start = test_events[1][0]
print("\nstart of the slow drift (late detection):")
print(df.loc[drift_start - 2:drift_start + 12, cols_to_show].round(2))


# %% 9. Explained alerts: one readable line per alert for the operator
UNITS = {"temperature": "°C", "vibration": "mm/s"}


def explain(start, end):
    rows = df.loc[start:end]

    # which sensor moved the most, and where was the peak
    biggest = {sensor: rows[f"residual_z_{sensor}"].abs().max() for sensor in SENSORS}
    main_sensor = "temperature" if biggest["temperature"] >= biggest["vibration"] else "vibration"
    other_sensor = "vibration" if main_sensor == "temperature" else "temperature"
    peak = rows[f"residual_z_{main_sensor}"].abs().idxmax()

    # who fired first: the point detector or CUSUM
    point_rows = rows.index[rows.alert_B_load_residual == 1]
    cusum_rows = rows.index[rows.alert_cusum == 1]
    if len(point_rows) > 0 and (len(cusum_rows) == 0 or point_rows[0] <= cusum_rows[0]):
        trigger = "point detector"
    else:
        trigger = "CUSUM"

    n_point_rows = int(rows.alert_B_load_residual.sum())
    shape = "short spike" if 0 < n_point_rows <= 6 else "sustained deviation"

    observed = df.at[peak, main_sensor]
    expected = df.at[peak, f"expected_{main_sensor}"]
    sigma = df.at[peak, f"residual_z_{main_sensor}"]
    load = df.at[peak, "load"]
    regime = df.at[peak, "regime"]
    minutes = (end - start + 1) * 10

    when = f"{rows.timestamp.iloc[0]:%d %b %H:%M} -> {rows.timestamp.iloc[-1]:%d %b %H:%M} ({minutes} min)"
    what = f"{shape}, first raised by {trigger}"
    detail = (f"{main_sensor}: {observed:.1f} {UNITS[main_sensor]} vs {expected:.1f} expected at load {load:.2f} "
              f"({regime} regime) = {sigma:+.1f} sigma at {df.at[peak, 'timestamp']:%d %b %H:%M}")
    other = f"{other_sensor}: max {biggest[other_sensor]:.1f} sigma"
    message = " | ".join([when, what, detail, other])
    if rows.imputed.any():
        message += " | note: some readings imputed"

    return {
        "start": rows.timestamp.iloc[0], "end": rows.timestamp.iloc[-1], "rows": f"{start}-{end}",
        "shape": shape, "first_trigger": trigger, "main_sensor": main_sensor,
        "observed_at_peak": round(float(observed), 2), "expected_at_peak": round(float(expected), 2),
        "load_at_peak": round(float(load), 2), "regime": regime, "peak_sigma": round(float(sigma), 1),
        "other_sensor_max_sigma": round(float(biggest[other_sensor]), 1),
        "imputed_readings": bool(rows.imputed.any()),
        "label_overlap": bool(rows.is_anomaly.any()),  # only for evaluation
        "message": message,
    }


alert_log = []
for start, end in to_events(df.alert_D_residual_plus_cusum.values, MERGE_GAP):
    alert_log.append(explain(start, end))
alert_log = pd.DataFrame(alert_log)
alert_log.to_csv(BASE / "alerts_explained.csv", index=False)

print("\nExplained alerts (method D):")
for _, alert in alert_log.iterrows():
    first_row = int(alert.rows.split("-")[0])
    part = "TRAIN" if first_row < split else "TEST"
    print(f"[{part}] {alert.message}")
