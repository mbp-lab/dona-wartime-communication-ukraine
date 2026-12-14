"""Turn activity into weekly series, fit ITS models, and save results."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


def standardize_data(time_series, event_date, window):
    """Log-transform values and compare each person with their pre-event baseline."""
    # Use midnight so dates are compared with the same boundary.
    event_date = pd.Timestamp(event_date).normalize()
    # Only the preceding window supplies the baseline mean and standard deviation.
    start = event_date - pd.Timedelta(days=window)
    is_panel = isinstance(time_series, pd.DataFrame) # Multiple donor columns, rather than one series.
    y = time_series.copy() if is_panel else pd.Series(time_series, dtype=float).copy()
    # log(1 + value) compresses large values and keeps zero defined: log(1) = 0.
    # It applies to all features here, including shares; it does not guarantee normality.
    y_log = np.log1p(y.astype(float))
    # Select the preceding window of logged values to calculate the baseline mean/SD.
    # Include its start, exclude the event; weekly rows are selected by their bin start.
    ref = y_log.loc[(y_log.index >= start) & (y_log.index < event_date)]

    # For a table, pandas computes and aligns one baseline per donor column.
    if is_panel:
        # Average the observed logged pre-event values; missing weeks are skipped.
        mu = ref.mean(axis=0)
        # Divide by N, not N-1. A constant baseline is centered without rescaling.
        sd = ref.std(axis=0, ddof=0).replace(0, 1.0)
        # Apply each donor's baseline to BOTH pre-event and post-event weeks.
        return (y_log - mu) / sd

    # A single Series follows the same calculation without donor columns.
    mu = float(ref.mean())
    sd = float(ref.std(ddof=0))
    if sd == 0:
        sd = 1.0
    return (y_log - mu) / sd


def psydo_events(start_day, end_day, freq="W-MON"):
    """Return weekly alternative dates after the event through the chosen end date."""
    start_day = pd.Timestamp(start_day).normalize()
    end_day = pd.Timestamp(end_day).normalize()
    # W-MON generates dates on Mondays; the ITS notebook passes W-THU for Thursdays.
    days = pd.date_range(start_day, end_day, freq=freq)
    return days[days > start_day]


def qualify_and_sample_data(feature_data, bin_index, eligible_ids,
    time_unit="W", value_col=None, value_agg="sum"):
    """Return weekly values with weeks as rows and eligible donors as columns."""
    # Eligibility was decided by the caller; do not filter participants again here.
    ids = pd.Index(eligible_ids).drop_duplicates()
    # Retain only records belonging to the requested participants.
    kept = feature_data.loc[feature_data["donation_id"].isin(ids)]
    # W-WED means Thursday through Wednesday; other pandas frequencies also work.
    binned = kept.assign(bin=kept["datetime"].dt.to_period(time_unit))
    # Make one group for each week/person pair.
    grouped = binned.groupby(["bin", "donation_id"])

    # Count records, sum a numeric value, or average it within each donor-week.
    values = grouped[value_col].agg(value_agg) if value_col else grouped.size()
    # Add every requested week and donor, even if no records exist for that pair.
    sampled = values.unstack("donation_id").reindex(index=bin_index, columns=ids)
    # No activity means zero counts/totals; an average without observations is missing.
    if not value_col or value_agg != "mean":
        sampled = sampled.fillna(0)
    # Label each week with its starting date for plotting and window selection.
    sampled.index = sampled.index.to_timestamp()
    return sampled.astype(float).sort_index()


def its_design(index, event_date):
    """Build the intercept, time, post-event flag, and post-event time columns."""
    # Use midnight so dates are compared with the same boundary.
    event_date = pd.Timestamp(event_date).normalize()
    # Week positions, not Unix dates: the slope is a change per observed weekly bin.
    time = np.arange(len(index), dtype=float)
    # The bin starting on or just before the event is the first post-event bin.
    event_bin = index[index <= event_date].max()
    # Zero before the event and one afterward; its coefficient is the level jump.
    post = (index >= event_bin).astype(float)
    first_post = time[post == 1][0] if np.any(post == 1) else 0.0
    # Restart time at zero at the event; its coefficient is the change in slope.
    time_after = np.where(post == 1, time - first_post, 0.0)
    # Columns correspond to beta0, beta1, beta2, beta3. Post slope = beta1 + beta3.
    return sm.add_constant(np.column_stack([time, post, time_after]))


def hac_maxlags(n):
    """Choose the HAC lag from the number of observed weeks."""
    n = int(n)
    # No lagged pairs exist when there are fewer than two observations.
    if n < 2:
        return 0
    # floor(N**0.25), capped at N-1; the tiny offset avoids rounding at exact roots.
    return min(int(np.floor(float(n) ** 0.25 + 1e-12)), n - 1)


def apply_ITS(time_series, event_date):
    """Fit ITS with HAC uncertainty; a table runs a separate fit for each person."""
    # Use midnight so dates are compared with the same boundary.
    event_date = pd.Timestamp(event_date).normalize()
    # A DataFrame contains one column per person, so recurse once per column.
    if isinstance(time_series, pd.DataFrame):
        rows = []
        for donation_id, col in time_series.items():
            # Each participant uses exactly the same model as the aggregate series.
            fit = apply_ITS(col, event_date)
            # Flatten the four coefficient rows into one participant-result row.
            rows.append({
                "donation_id": donation_id,
                **{f"{b}_p_value": fit.loc[b, "p_value"] for b in ["beta0", "beta1", "beta2", "beta3"]},
                "beta0": fit.loc["beta0", "coef"],
                "beta1": fit.loc["beta1", "coef"],
                "beta2": fit.loc["beta2", "coef"],
                "beta2_ci_low": fit.loc["beta2", "ci_low"],
                "beta2_ci_high": fit.loc["beta2", "ci_high"],
                "beta3": fit.loc["beta3", "coef"],
                "beta3_ci_low": fit.loc["beta3", "ci_low"],
                "beta3_ci_high": fit.loc["beta3", "ci_high"],
                "n_obs": int(fit.attrs["n_obs"]),
                "hac_maxlags": int(fit.attrs["hac_maxlags"]),})
        return pd.DataFrame(rows).set_index("donation_id")

    # OLS expects numeric observations in time order. Missing inputs are not imputed here.
    y = pd.Series(time_series, dtype=float).sort_index()
    n_obs = int(len(y))
    maxlags = hac_maxlags(n_obs)
    # Build the four predictors for a straight trend before/after the event.
    X = its_design(y.index, event_date)
    # HAC adjusts standard errors for unequal residual variance and serial correlation.
    model = sm.OLS(y.to_numpy(dtype=float), X).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags})
    # These are pointwise 95% intervals; multiple-testing correction is separate.
    ci = model.conf_int(alpha=0.05)
    out = pd.DataFrame({
        "coef": model.params,
        "p_value": model.pvalues,
        "std_error": model.bse,
        "ci_low": ci[:, 0],
        "ci_high": ci[:, 1]}, index=["beta0", "beta1", "beta2", "beta3"])
    # Attach the observation count and lag so notebooks can report how the fit was made.
    out.attrs["n_obs"] = n_obs
    out.attrs["hac_maxlags"] = maxlags
    return out


def save_its_cache(out_dir, its_results, person_its_results, event_windows,
                   meta):
    """Save the main analysis as a Python cache, CSV tables, and settings."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Keep nested DataFrames/Series in pickle; CSVs below make results easy to inspect.
    payload = {
        "its_results": its_results,
        "person_its_results": person_its_results,
        "event_windows": event_windows,
        "meta": dict(meta),}
    with (out_dir / "its_analysis.pkl").open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Collect result rows before writing one table per result type.
    median_rows, person_rows, series_rows = [], [], []
    for sample, feats in its_results.items():
        for feature, df in feats.items():
            # Add identifiers so rows remain identifiable after concatenation.
            median_rows.append(df.assign(sample=sample, feature=feature))
            # Save the aggregate event-window series for later plotting without refitting data.
            for ts, y in event_windows[sample][feature].items():
                series_rows.append({
                    "sample": sample, "feature": feature,
                    "date": pd.Timestamp(ts), "z": float(y),})
            person_rows.append(
                person_its_results[sample][feature].assign(sample=sample, feature=feature))
    pd.concat(median_rows, ignore_index=True).to_csv(out_dir / "median_its.csv", index=False)
    pd.concat(person_rows, ignore_index=True).to_csv(out_dir / "person_its.csv", index=False)
    pd.DataFrame(series_rows).to_csv(out_dir / "event_windows.csv", index=False)
    # Copy settings before turning dates into JSON-friendly strings.
    meta_out = dict(meta)
    meta_out["event_date"] = str(pd.Timestamp(meta_out["event_date"]).date())
    if "dates" in meta_out:
        meta_out["dates"] = [str(pd.Timestamp(d).date()) for d in meta_out["dates"]]
    (out_dir / "meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    return out_dir


def load_its_cache(cache_dir):
    """Read the saved main-analysis cache."""
    cache_dir = Path(cache_dir)
    # Only load local analysis caches; pickle is not a format for untrusted downloads.
    pkl = cache_dir / "its_analysis.pkl"
    if not pkl.exists():
        raise FileNotFoundError(f"Missing cache file: {pkl}")
    with pkl.open("rb") as f:
        return pickle.load(f)


def save_window_its_cache(out_dir, window_its, meta):
    """Save aggregate window-sweep results and their settings."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Keep nested DataFrames/Series in pickle; CSVs below make results easy to inspect.
    payload = {
        "window_its": window_its,
        "meta": dict(meta),}
    with (out_dir / "window_its.pkl").open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    sweep_rows = [df.assign(sample=sample) for sample, df in window_its.items()]
    sweep = (pd.concat(sweep_rows, ignore_index=True) if sweep_rows else pd.DataFrame(
        columns=["sample", "window", "n", "n_obs", "hac_maxlags", "beta2",
            "beta2_p_value", "beta2_ci_low", "beta2_ci_high"]))
    sweep.to_csv(out_dir / "window_sweep.csv", index=False)
    # Copy settings before turning dates into JSON-friendly strings.
    meta_out = dict(meta)
    meta_out["event_date"] = str(pd.Timestamp(meta_out["event_date"]).date())
    (out_dir / "meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    return out_dir


def load_window_its_cache(cache_dir):
    """Read the saved window-sweep cache."""
    cache_dir = Path(cache_dir)
    # The sweep has its own cache so it never overwrites the main ITS analysis.
    pkl = cache_dir / "window_its.pkl"
    if not pkl.exists():
        raise FileNotFoundError(
            f"Missing window-sweep cache: {pkl}. "
            "Run 3a-its-window-sweep.ipynb first.")
    with pkl.open("rb") as f:
        return pickle.load(f)
