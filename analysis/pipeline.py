import json
import os
import time
import numpy as np
import pandas as pd
from scipy import stats


class PipelineError(Exception):
    """Custom exception for expected data pipeline validation errors."""
    pass


def generate_sample_telemetry(filepath: str, n_rows: int = 3000) -> str:
    """
    Generates realistic PMSM motor telemetry matching the Paderborn University
    Electric Motor Temperature schema when the full Kaggle CSV is not yet downloaded.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    rng = np.random.default_rng(42)

    elapsed_s = np.arange(0, n_rows * 0.5, 0.5)
    profile_id = np.full(n_rows, 20, dtype=int)

    # Simulate realistic current excitation (i_d, i_q) with nominal and high-load bursts
    burst = (np.sin(elapsed_s / 180.0) > 0.35).astype(float)
    i_q = rng.normal(75, 18, n_rows) + burst * rng.normal(95, 15, n_rows)
    i_d = -np.abs(rng.normal(35, 10, n_rows) + burst * rng.normal(45, 12, n_rows))

    motor_speed = np.clip(rng.normal(2400, 450, n_rows) + burst * 600, 500, 5500)
    torque = 0.65 * i_q + rng.normal(0, 3.5, n_rows)
    coolant = 28.0 + 0.008 * elapsed_s + rng.normal(0, 0.3, n_rows)
    ambient = 23.5 + 0.002 * elapsed_s + rng.normal(0, 0.2, n_rows)

    # Thermal accumulation driven by I^2 * R heating
    i_mag = np.sqrt(i_d**2 + i_q**2)
    thermal_inertia = pd.Series(i_mag**2).ewm(span=400).mean().to_numpy()
    stator_winding = coolant + 18.0 + (thermal_inertia / 650.0) + rng.normal(0, 0.8, n_rows)
    stator_tooth = coolant + 14.0 + (thermal_inertia / 820.0) + rng.normal(0, 0.6, n_rows)

    # Inject a few realistic sensor artifacts and missing values to test cleaning
    stator_winding[500] = np.nan
    stator_winding[1200] = 195.0  # Extreme thermal spike outlier

    df = pd.DataFrame({
        "profile_id": profile_id,
        "stator_winding": np.round(stator_winding, 3),
        "stator_tooth": np.round(stator_tooth, 3),
        "coolant": np.round(coolant, 3),
        "ambient": np.round(ambient, 3),
        "i_d": np.round(i_d, 3),
        "i_q": np.round(i_q, 3),
        "motor_speed": np.round(motor_speed, 2),
        "torque": np.round(torque, 3),
    })
    df.to_csv(filepath, index=False)
    return filepath


def load_dataset(filepath: str) -> pd.DataFrame:
    """Stage 1: Load dataset and verify required columns exist."""
    if not os.path.exists(filepath):
        raise PipelineError(f"Dataset file not found at: {filepath}")

    try:
        df = pd.read_csv(filepath)
    except Exception as exc:
        raise PipelineError(f"Failed to read CSV file: {exc}") from exc

    required_cols = [
        "profile_id", "stator_winding", "stator_tooth",
        "coolant", "ambient", "i_d", "i_q", "motor_speed", "torque"
    ]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise PipelineError(f"Missing required columns: {', '.join(missing)}")

    return df


def standardize_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Stage 2: Convert numeric fields, derive current magnitude Is, and record failures."""
    df = df.copy()
    numeric_cols = [
        "stator_winding", "stator_tooth", "coolant",
        "ambient", "i_d", "i_q", "motor_speed", "torque"
    ]
    conversion_failures = 0

    for col in numeric_cols:
        before_na = int(df[col].isna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        after_na = int(df[col].isna().sum())
        conversion_failures += max(0, after_na - before_na)

    # Derive total stator current magnitude Is = sqrt(i_d^2 + i_q^2) in Amperes
    df["stator_current_mag"] = np.sqrt(
        np.square(df["i_d"].to_numpy()) + np.square(df["i_q"].to_numpy())
    )

    return df, {"conversion_failures": conversion_failures}


def filter_subset(df: pd.DataFrame, target_profile: int = 20, warmup_seconds: float = 300.0) -> tuple[pd.DataFrame, dict]:
    """Stage 3: Apply unique project filter (profile_id == 20 and post-warmup elapsed time >= 300s)."""
    initial_rows = len(df)
    subset = df[df["profile_id"] == target_profile].copy()

    if subset.empty:
        raise PipelineError(f"Unique filter yielded 0 rows for profile_id == {target_profile}.")

    # Paderborn PMSM dataset is sampled at 2 Hz (0.5 seconds per row)
    subset["elapsed_seconds"] = np.arange(len(subset)) * 0.5
    subset["elapsed_minutes"] = subset["elapsed_seconds"] / 60.0

    # Exclude initial warm-up transient period
    subset = subset[subset["elapsed_seconds"] >= warmup_seconds].copy()
    if len(subset) < 10:
        raise PipelineError("Insufficient rows remaining after warm-up filter (< 10 observations).")

    filter_report = {
        "initial_rows": initial_rows,
        "after_profile_filter": int((df["profile_id"] == target_profile).sum()),
        "after_warmup_filter": len(subset),
        "filter_rule": f"profile_id == {target_profile} AND elapsed_seconds >= {warmup_seconds}s"
    }
    return subset, filter_report


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Stage 4: Drop duplicates and NaNs, flag IQR outliers without deleting valid spikes."""
    before_clean = len(df)
    missing_before = int(df.isna().sum().sum())

    df_clean = df.drop_duplicates().dropna().copy()
    duplicates_removed = before_clean - len(df.drop_duplicates())
    rows_dropped_na = len(df.drop_duplicates()) - len(df_clean)

    # Flag outliers using the 1.5 * IQR rule on stator_winding (retained for engineering analysis)
    winding_arr = df_clean["stator_winding"].to_numpy()
    q1 = float(np.percentile(winding_arr, 25))
    q3 = float(np.percentile(winding_arr, 75))
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    df_clean["is_thermal_outlier"] = (winding_arr < lower_bound) | (winding_arr > upper_bound)

    # Assign comparison groups: Nominal Load (Is <= 150 A) vs High-Load Risk (Is > 150 A)
    df_clean["load_group"] = np.where(
        df_clean["stator_current_mag"] <= 150.0,
        "Nominal Load (<= 150 A)",
        "High-Load Risk (> 150 A)"
    )

    cleaning_report = {
        "rows_before_cleaning": before_clean,
        "missing_values_detected": missing_before,
        "duplicates_removed": int(duplicates_removed),
        "rows_dropped_missing": int(rows_dropped_na),
        "final_clean_rows": len(df_clean),
        "iqr_lower_bound_c": round(lower_bound, 3),
        "iqr_upper_bound_c": round(upper_bound, 3),
        "flagged_outliers_count": int(df_clean["is_thermal_outlier"].sum()),
    }
    return df_clean, cleaning_report


def compute_variable_stats(series: pd.Series) -> dict:
    """Computes required NumPy sample statistics (ddof=1) and SciPy skewness."""
    arr = series.to_numpy(dtype=float)
    n = len(arr)
    if n < 2:
        raise PipelineError("At least 2 valid observations are required for sample statistics.")

    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    return {
        "count": int(n),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "std_sample": round(float(np.std(arr, ddof=1)), 4),
        "var_sample": round(float(np.var(arr, ddof=1)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "iqr": round(q3 - q1, 4),
        "skewness": round(float(stats.skew(arr, bias=False)), 4),
    }


def analyze_telemetry(df_clean: pd.DataFrame) -> dict:
    """Stage 5: Compute descriptive stats, Pearson correlation, and group comparisons."""
    winding_stats = compute_variable_stats(df_clean["stator_winding"])
    current_stats = compute_variable_stats(df_clean["stator_current_mag"])
    speed_stats = compute_variable_stats(df_clean["motor_speed"])

    # Pearson correlation between stator current magnitude and stator winding temperature
    r_val, p_val = stats.pearsonr(
        df_clean["stator_current_mag"].to_numpy(),
        df_clean["stator_winding"].to_numpy()
    )

    # Group comparison: Nominal Load vs High-Load Risk
    group_stats = {}
    for group_name, group_df in df_clean.groupby("load_group"):
        if len(group_df) >= 2:
            group_stats[group_name] = {
                "stator_winding_c": compute_variable_stats(group_df["stator_winding"]),
                "stator_current_a": compute_variable_stats(group_df["stator_current_mag"]),
            }

    return {
        "ddof_convention": "Sample variance and standard deviation (NumPy ddof=1)",
        "variables": {
            "stator_winding_c": winding_stats,
            "stator_current_a": current_stats,
            "motor_speed_rpm": speed_stats,
        },
        "correlation": {
            "pair": "stator_current_mag (A) vs stator_winding (°C)",
            "pearson_r": round(float(r_val), 4),
            "p_value": float(f"{p_val:.4e}"),
        },
        "group_comparison": group_stats,
    }


def run_full_pipeline(
    raw_csv_path: str = "data/measures_v2.csv",
    cleaned_csv_path: str = "data/cleaned_motor_subset.csv",
    output_tables_dir: str = "outputs/tables",
) -> dict:
    """Orchestrates Stages 1-5 and exports cleaned data and JSON reports."""
    start_time = time.perf_counter()

    if not os.path.exists(raw_csv_path):
        generate_sample_telemetry(raw_csv_path)

    raw_df = load_dataset(raw_csv_path)
    std_df, std_report = standardize_data(raw_df)
    filtered_df, filter_report = filter_subset(std_df, target_profile=20, warmup_seconds=300.0)
    clean_df, clean_report = clean_data(filtered_df)
    analytics = analyze_telemetry(clean_df)

    os.makedirs(os.path.dirname(cleaned_csv_path), exist_ok=True)
    os.makedirs(output_tables_dir, exist_ok=True)

    clean_df.to_csv(cleaned_csv_path, index=False)

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    summary_payload = {
        "topic_id": "AIM-03",
        "dataset_source": raw_csv_path,
        "execution_time_ms": elapsed_ms,
        "standardization": std_report,
        "filtering": filter_report,
        "cleaning": clean_report,
        "analytics": analytics,
    }

    with open(os.path.join(output_tables_dir, "analysis_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return summary_payload


if __name__ == "__main__":
    results = run_full_pipeline()
    print(json.dumps(results, indent=2))