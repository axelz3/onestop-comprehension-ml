"""Build extra eye-tracking features from BOTH OneStop Ordinary Reading reports:
1. Distractor-span, pupil, and spillover features from ia_Paragraph_ordinary.csv.zip
2. Saccade, pupil dynamics, and temporal (early vs. late trial) features from
   fixations_Paragraph_ordinary.csv.zip

Saves data/processed/trial_features_full.parquet (all 9,718 initial trials).
"""
from pathlib import Path
import ast
import json
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IA_ZIP = ROOT / "data" / "raw" / "ia_Paragraph_ordinary.csv.zip"
FIX_ZIP = ROOT / "data" / "raw" / "fixations_Paragraph_ordinary.csv.zip"
BASE_PARQUET = ROOT / "data" / "processed" / "trial_features.parquet"
GROUPS_PATH = ROOT / "data" / "processed" / "feature_groups.json"
OUT_PARQUET = ROOT / "data" / "processed" / "trial_features_full.parquet"


def build_span_mask(df: pd.DataFrame, col_name: str) -> np.ndarray:
    """Mark words inside 0-based [start, end) spans using IA_ID - 1."""
    parsed = {}
    for s in df[col_name].dropna().unique():
        try:
            vals = ast.literal_eval(s)
            parsed[s] = vals if isinstance(vals, list) else []
        except Exception:
            parsed[s] = []

    word_pos = df["IA_ID"].to_numpy() - 1
    span_strs = df[col_name].to_numpy()
    mask = np.zeros(len(df), dtype=bool)
    for s_val, spans in parsed.items():
        if not spans:
            continue
        idx = np.where(span_strs == s_val)[0]
        wp = word_pos[idx]
        hit = np.zeros(len(idx), dtype=bool)
        for s0, e0 in spans:
            hit |= (wp >= s0) & (wp < e0)
        mask[idx] = hit
    return mask


def extract_ia_extras() -> pd.DataFrame:
    """Extract distractor-span, pupil, and spillover features from the IA report."""
    cols = [
        "participant_id", "TRIAL_INDEX", "question_preview", "practice_trial",
        "repeated_reading_trial", "IA_ID", "distractor_span_indices",
        "IA_DWELL_TIME", "IA_FIXATION_COUNT", "IA_SKIP", "IA_RUN_COUNT",
        "IA_REGRESSION_IN", "IA_AVERAGE_FIX_PUPIL_SIZE", "IA_MAX_FIX_PUPIL_SIZE",
        "IA_MIN_FIX_PUPIL_SIZE", "IA_SPILLOVER",
    ]
    print("Reading IA report for distractor-span, pupil, and spillover features...")
    with zipfile.ZipFile(IA_ZIP) as zf:
        df = pd.read_csv(zf.open("ia_Paragraph_ordinary.csv"), usecols=cols, na_values=["."], low_memory=False)

    df = df[
        (df["question_preview"] == False)
        & (df["practice_trial"] == False)
        & (df["repeated_reading_trial"] == False)
    ].copy()

    df["in_distractor"] = build_span_mask(df, "distractor_span_indices")
    df["is_reread"] = (df["IA_RUN_COUNT"] > 1).astype(float)
    df["reg_in_bin"] = (df["IA_REGRESSION_IN"].fillna(0.0) > 0).astype(float)
    df["pupil_range"] = df["IA_MAX_FIX_PUPIL_SIZE"] - df["IA_MIN_FIX_PUPIL_SIZE"]

    keys = ["participant_id", "TRIAL_INDEX"]
    g_all = df.groupby(keys, sort=False)
    out = pd.DataFrame(index=g_all.size().index)
    out["para_mean_pupil"] = g_all["IA_AVERAGE_FIX_PUPIL_SIZE"].mean()
    out["para_mean_pupil_range"] = g_all["pupil_range"].mean()
    out["para_mean_spillover"] = g_all["IA_SPILLOVER"].mean()

    dist_df = df[df["in_distractor"]]
    g_dist = dist_df.groupby(keys, sort=False)
    dist_words = g_dist["IA_ID"].count().astype(float)
    out["dist_has_span"] = 1.0
    out["dist_dwell_per_word"] = g_dist["IA_DWELL_TIME"].sum() / dist_words
    out["dist_fix_per_word"] = g_dist["IA_FIXATION_COUNT"].sum() / dist_words
    out["dist_total_skip_rate"] = (g_dist["IA_FIXATION_COUNT"].sum() == 0).astype(float)
    out["dist_word_skip_rate"] = g_dist["IA_SKIP"].mean()
    out["dist_reread_prop"] = g_dist["is_reread"].mean()
    out["dist_reg_in_rate"] = g_dist["reg_in_bin"].sum() / dist_words
    out["dist_mean_pupil"] = g_dist["IA_AVERAGE_FIX_PUPIL_SIZE"].mean()

    out["dist_has_span"] = out["dist_dwell_per_word"].notna().astype(float)
    return out.reset_index()


def extract_fixation_features() -> pd.DataFrame:
    """Extract saccade, pupil dynamics, and early-vs-late temporal features from fixations."""
    cols = [
        "participant_id", "TRIAL_INDEX", "question_preview", "practice_trial",
        "repeated_reading_trial", "CURRENT_FIX_INDEX", "CURRENT_FIX_DURATION",
        "CURRENT_FIX_PUPIL", "CURRENT_FIX_BLINK_AROUND",
        "NEXT_SAC_AMPLITUDE", "NEXT_SAC_AVG_VELOCITY", "NEXT_SAC_PEAK_VELOCITY",
        "NEXT_SAC_DIRECTION", "NEXT_SAC_CONTAINS_BLINK",
    ]
    print("Reading fixation report for saccade, pupil, and temporal scanpath features...")
    with zipfile.ZipFile(FIX_ZIP) as zf:
        df = pd.read_csv(zf.open("fixations_Paragraph_ordinary.csv"), usecols=cols, na_values=["."], low_memory=False)

    df = df[
        (df["question_preview"] == False)
        & (df["practice_trial"] == False)
        & (df["repeated_reading_trial"] == False)
    ].sort_values(["participant_id", "TRIAL_INDEX", "CURRENT_FIX_INDEX"]).copy()

    # Helper indicators
    df["is_left_sacc"] = (df["NEXT_SAC_DIRECTION"] == "LEFT").astype(float)
    df["has_blink"] = (df["CURRENT_FIX_BLINK_AROUND"].fillna("NONE") != "NONE").astype(float)

    # Split each trial into first half vs second half of fixations (early vs late reading)
    keys = ["participant_id", "TRIAL_INDEX"]
    fix_pos = df.groupby(keys, sort=False).cumcount()
    fix_tot = df.groupby(keys, sort=False)["CURRENT_FIX_INDEX"].transform("count")
    df["is_second_half"] = (fix_pos >= (fix_tot / 2.0)).astype(float)

    g = df.groupby(keys, sort=False)
    out = pd.DataFrame(index=g.size().index)
    out["fix_std_dur"] = g["CURRENT_FIX_DURATION"].std()
    out["fix_blink_rate"] = g["has_blink"].mean()
    out["fix_mean_sacc_amp"] = g["NEXT_SAC_AMPLITUDE"].mean()
    out["fix_std_sacc_amp"] = g["NEXT_SAC_AMPLITUDE"].std()
    out["fix_mean_sacc_vel"] = g["NEXT_SAC_AVG_VELOCITY"].mean()
    out["fix_mean_sacc_peak_vel"] = g["NEXT_SAC_PEAK_VELOCITY"].mean()
    out["fix_prop_left_sacc"] = g["is_left_sacc"].mean()
    out["fix_pupil_mean"] = g["CURRENT_FIX_PUPIL"].mean()
    out["fix_pupil_std"] = g["CURRENT_FIX_PUPIL"].std()

    # Second-half minus first-half dynamics (pupil dilation & late-trial regression shift)
    first_half = df[df["is_second_half"] == 0].groupby(keys, sort=False)
    second_half = df[df["is_second_half"] == 1].groupby(keys, sort=False)
    out["fix_pupil_shift_late_minus_early"] = second_half["CURRENT_FIX_PUPIL"].mean() - first_half["CURRENT_FIX_PUPIL"].mean()
    out["fix_dur_shift_late_minus_early"] = second_half["CURRENT_FIX_DURATION"].mean() - first_half["CURRENT_FIX_DURATION"].mean()
    out["fix_left_sacc_shift_late_minus_early"] = second_half["is_left_sacc"].mean() - first_half["is_left_sacc"].mean()

    return out.reset_index()


def main() -> None:
    base_df = pd.read_parquet(BASE_PARQUET)
    ia_extra = extract_ia_extras()
    fix_extra = extract_fixation_features()

    merged = base_df.merge(ia_extra, on=["participant_id", "TRIAL_INDEX"], how="left")
    merged = merged.merge(fix_extra, on=["participant_id", "TRIAL_INDEX"], how="left")

    # Critical-vs-distractor contrast features
    eps = 1e-6
    merged["crit_vs_dist_dwell_ratio"] = merged["crit_dwell_per_word"] / (merged["dist_dwell_per_word"] + eps)
    merged["crit_vs_dist_reread_diff"] = merged["crit_reread_prop"] - merged["dist_reread_prop"]
    merged["crit_vs_dist_reg_in_diff"] = merged["crit_reg_in_rate"] - merged["dist_reg_in_rate"]

    assert len(merged) == 9718, f"Expected 9,718 trials, got {len(merged)}"
    merged.to_parquet(OUT_PARQUET, index=False)

    # Add new feature group to feature_groups.json
    groups = json.loads(GROUPS_PATH.read_text(encoding="utf-8"))
    extra_cols = [
        "para_mean_pupil", "para_mean_pupil_range", "para_mean_spillover",
        "dist_has_span", "dist_dwell_per_word", "dist_fix_per_word",
        "dist_total_skip_rate", "dist_word_skip_rate", "dist_reread_prop",
        "dist_reg_in_rate", "dist_mean_pupil",
        "crit_vs_dist_dwell_ratio", "crit_vs_dist_reread_diff", "crit_vs_dist_reg_in_diff",
        "fix_std_dur", "fix_blink_rate", "fix_mean_sacc_amp", "fix_std_sacc_amp",
        "fix_mean_sacc_vel", "fix_mean_sacc_peak_vel", "fix_prop_left_sacc",
        "fix_pupil_mean", "fix_pupil_std", "fix_pupil_shift_late_minus_early",
        "fix_dur_shift_late_minus_early", "fix_left_sacc_shift_late_minus_early",
    ]
    groups["D_all_gaze_plus_fixations"] = groups["B_plus_C_full"] + extra_cols
    GROUPS_PATH.write_text(json.dumps(groups, indent=2), encoding="utf-8")

    print(f"\nSaved {len(merged):,} trials x {len(groups['D_all_gaze_plus_fixations'])} total features to {OUT_PARQUET}")


if __name__ == "__main__":
    main()
