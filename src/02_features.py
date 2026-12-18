"""Phase 4: Engineer cognitively grounded, leak-free trial-level eye-tracking features.

Strictly uses paragraph-reading eye movements from initial Ordinary Reading trials
(180 participants, 9,718 trials). Excludes all practice trials and post-reading
question/answer/feedback variables.

Span alignment note (verified in Phase 3):
  critical_span_indices uses 0-based [start, end) word positions, whereas EyeLink's
  IA_ID is 1-based (1..N). The pre-computed `auxiliary_span_type` column in the CSV
  has a 1-word off-by-one shift because it compares 0-based bounds directly to 1-based
  IA_ID. Here we map critical spans directly from `critical_span_indices` onto 0-based
  word positions (`word_pos = IA_ID - 1`) and verify full-dataset alignment.
"""
from pathlib import Path
import ast
import json
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_ZIP = ROOT / "data" / "raw" / "ia_Paragraph_ordinary.csv.zip"
CSV_MEMBER = "ia_Paragraph_ordinary.csv"
OUT_PARQUET = ROOT / "data" / "processed" / "trial_features.parquet"
OUT_GROUPS_JSON = ROOT / "data" / "processed" / "feature_groups.json"
OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)

USECOLS = [
    "participant_id",
    "TRIAL_INDEX",
    "article_batch",
    "article_id",
    "paragraph_id",
    "difficulty_level",
    "onestopqa_question_id",
    "question_preview",
    "practice_trial",
    "repeated_reading_trial",
    "is_correct",
    "critical_span_indices",
    "distractor_span_indices",
    "IA_ID",
    "IA_DWELL_TIME",
    "IA_FIXATION_COUNT",
    "IA_FIRST_FIXATION_DURATION",
    "IA_FIRST_RUN_DWELL_TIME",
    "IA_REGRESSION_IN",
    "IA_REGRESSION_OUT",
    "IA_REGRESSION_OUT_FULL_COUNT",
    "IA_REGRESSION_PATH_DURATION",
    "IA_RUN_COUNT",
    "IA_SKIP",
    "TRIAL_DWELL_TIME",
    "TRIAL_FIXATION_COUNT",
    "TRIAL_IA_COUNT",
    "PARAGRAPH_RT",
]


def build_span_mask(df: pd.DataFrame, col_name: str) -> np.ndarray:
    """Return boolean mask marking words inside 0-based [s, e) spans for each row."""
    # Parse unique span strings once to stay fast across 1M+ rows
    unique_spans = df[col_name].dropna().unique()
    parsed = {}
    for s in unique_spans:
        try:
            spans = ast.literal_eval(s)
            parsed[s] = spans if isinstance(spans, list) else []
        except Exception:
            parsed[s] = []

    word_pos = (df["IA_ID"].to_numpy() - 1)
    span_strs = df[col_name].to_numpy()
    mask = np.zeros(len(df), dtype=bool)

    # Vectorize by grouping identical span_str values (only ~486 unique questions)
    for s_val, spans in parsed.items():
        if not spans:
            continue
        row_idx = np.where(span_strs == s_val)[0]
        wp = word_pos[row_idx]
        in_span = np.zeros(len(row_idx), dtype=bool)
        for start, end in spans:
            in_span |= (wp >= start) & (wp < end)
        mask[row_idx] = in_span
    return mask


def aggregate_region(sub: pd.DataFrame, prefix: str, trial_keys: list[str]) -> pd.DataFrame:
    """Aggregate eye-tracking features per trial for a given word subset."""
    g = sub.groupby(trial_keys, sort=False)

    n_words = g["IA_ID"].count().astype(float)
    dwell_sum = g["IA_DWELL_TIME"].sum().astype(float)
    fix_sum = g["IA_FIXATION_COUNT"].sum().astype(float)
    reread_time_sum = g["reread_time"].sum().astype(float)

    out = pd.DataFrame(index=n_words.index)
    out[f"{prefix}_n_words"] = n_words
    out[f"{prefix}_fixated_flag"] = (fix_sum > 0).astype(float)
    out[f"{prefix}_dwell_ms"] = dwell_sum
    out[f"{prefix}_dwell_per_word"] = dwell_sum / n_words
    out[f"{prefix}_fix_per_word"] = fix_sum / n_words
    out[f"{prefix}_mean_fix_dur"] = np.where(fix_sum > 0, dwell_sum / fix_sum, np.nan)
    out[f"{prefix}_mean_ffd"] = g["IA_FIRST_FIXATION_DURATION"].mean()
    out[f"{prefix}_std_ffd"] = g["IA_FIRST_FIXATION_DURATION"].std()
    out[f"{prefix}_mean_fprt"] = g["IA_FIRST_RUN_DWELL_TIME"].mean()
    out[f"{prefix}_first_pass_skip_rate"] = g["IA_SKIP"].mean()
    out[f"{prefix}_total_skip_rate"] = g["is_never_fixated"].mean()
    out[f"{prefix}_reread_prop"] = g["is_reread"].mean()
    out[f"{prefix}_reread_time_ms"] = reread_time_sum
    out[f"{prefix}_reread_time_share"] = np.where(dwell_sum > 0, reread_time_sum / dwell_sum, 0.0)
    out[f"{prefix}_reg_in_rate"] = g["reg_in_bin"].sum() / n_words
    out[f"{prefix}_reg_out_rate"] = g["reg_out_bin"].sum() / n_words
    out[f"{prefix}_reg_out_full_per_word"] = g["reg_out_full_cnt"].sum() / n_words
    out[f"{prefix}_mean_go_past"] = g["IA_REGRESSION_PATH_DURATION"].mean()
    return out


def main() -> None:
    print("Loading filtered initial Ordinary Reading word-IA table...")
    with zipfile.ZipFile(RAW_ZIP) as zf:
        df = pd.read_csv(zf.open(CSV_MEMBER), usecols=USECOLS, na_values=["."], low_memory=False)

    df = df[
        (df["question_preview"] == False)
        & (df["practice_trial"] == False)
        & (df["repeated_reading_trial"] == False)
    ].copy()

    trial_keys = ["participant_id", "TRIAL_INDEX"]

    # Verify IA_ID runs 1..TRIAL_IA_COUNT cleanly per trial
    ia_check = df.groupby(trial_keys)["IA_ID"].agg(["min", "max", "count"])
    assert (ia_check["min"] == 1).all(), "Found trial where min(IA_ID) != 1"
    assert (ia_check["max"] == ia_check["count"]).all(), "Found trial with non-contiguous IA_ID"
    print(f"Verified contiguous 1..N IA_ID across all {len(ia_check):,} trials.")

    # Precompute word-level derived indicators (all strictly paragraph-reading)
    df["is_never_fixated"] = (df["IA_FIXATION_COUNT"] == 0).astype(float)
    df["is_reread"] = (df["IA_RUN_COUNT"] > 1).astype(float)
    fprt_filled = df["IA_FIRST_RUN_DWELL_TIME"].fillna(0.0)
    df["reread_time"] = np.maximum(0.0, df["IA_DWELL_TIME"].fillna(0.0) - fprt_filled)
    df["reg_in_bin"] = (df["IA_REGRESSION_IN"].fillna(0.0) > 0).astype(float)
    df["reg_out_bin"] = (df["IA_REGRESSION_OUT"].fillna(0.0) > 0).astype(float)
    df["reg_out_full_cnt"] = df["IA_REGRESSION_OUT_FULL_COUNT"].fillna(0.0)

    # Exact 0-based critical span mapping
    df["in_critical"] = build_span_mask(df, "critical_span_indices")
    crit_word_counts = df.groupby(trial_keys)["in_critical"].sum()
    assert (crit_word_counts > 0).all(), "Found trial with 0 words in critical_span_indices"
    print(
        f"Mapped critical_span_indices: mean {crit_word_counts.mean():.1f} critical words/trial "
        f"(min={crit_word_counts.min()}, max={crit_word_counts.max()}, "
        f"share={100 * df['in_critical'].mean():.1f}% of all words)."
    )

    # Trial-level metadata & Reading-Time baseline (Group A)
    meta = (
        df.drop_duplicates(subset=trial_keys)
        .set_index(trial_keys)[
            [
                "article_batch",
                "article_id",
                "paragraph_id",
                "difficulty_level",
                "onestopqa_question_id",
                "is_correct",
                "PARAGRAPH_RT",
                "TRIAL_DWELL_TIME",
                "TRIAL_FIXATION_COUNT",
                "TRIAL_IA_COUNT",
            ]
        ]
        .copy()
    )
    meta["target"] = meta["is_correct"].astype(int)
    meta["article_uid"] = (
        meta["article_batch"].astype(str) + "_" + meta["article_id"].astype(str)
    )
    meta["paragraph_uid"] = (
        meta["article_uid"] + "_" + meta["paragraph_id"].astype(str)
    )

    # Group A: Reading-time baseline
    meta["para_rt_ms"] = meta["PARAGRAPH_RT"].astype(float)
    meta["para_reading_speed_wps"] = meta["TRIAL_IA_COUNT"] / (meta["PARAGRAPH_RT"] / 1000.0)

    # Aggregate paragraph-level (all words), critical-span, and non-critical words
    print("Aggregating paragraph-level, critical-span, and non-critical features...")
    para_agg = aggregate_region(df, "para", trial_keys)
    crit_agg = aggregate_region(df[df["in_critical"]], "crit", trial_keys)
    noncrit_agg = aggregate_region(df[~df["in_critical"]], "noncrit", trial_keys)

    feat_df = meta.join([para_agg, crit_agg, noncrit_agg], how="left")
    assert len(feat_df) == 9718, f"Expected 9,718 trials, got {len(feat_df)}"

    # Relative attention allocation features (critical span vs. rest of paragraph)
    eps = 1e-6
    feat_df["crit_dwell_share"] = feat_df["crit_dwell_ms"] / (feat_df["para_dwell_ms"] + eps)
    feat_df["crit_word_share"] = feat_df["crit_n_words"] / feat_df["para_n_words"]
    feat_df["crit_dwell_enrichment"] = feat_df["crit_dwell_share"] / (feat_df["crit_word_share"] + eps)
    feat_df["crit_vs_noncrit_dwell_ratio"] = feat_df["crit_dwell_per_word"] / (feat_df["noncrit_dwell_per_word"] + eps)
    feat_df["crit_vs_noncrit_fix_ratio"] = feat_df["crit_fix_per_word"] / (feat_df["noncrit_fix_per_word"] + eps)
    feat_df["crit_vs_noncrit_skip_diff"] = feat_df["crit_total_skip_rate"] - feat_df["noncrit_total_skip_rate"]
    feat_df["crit_vs_noncrit_reread_diff"] = feat_df["crit_reread_prop"] - feat_df["noncrit_reread_prop"]
    feat_df["crit_vs_noncrit_ffd_diff"] = feat_df["crit_mean_ffd"] - feat_df["noncrit_mean_ffd"]

    # Define cognitively grounded feature groups
    group_A = [
        "para_rt_ms",
        "para_reading_speed_wps",
    ]
    group_B1 = [
        "para_mean_fix_dur",
        "para_fix_per_word",
        "para_mean_ffd",
        "para_std_ffd",
        "para_mean_fprt",
        "para_first_pass_skip_rate",
        "para_total_skip_rate",
    ]
    group_B2 = [
        "para_reread_prop",
        "para_reread_time_ms",
        "para_reread_time_share",
        "para_reg_in_rate",
        "para_reg_out_rate",
        "para_reg_out_full_per_word",
        "para_mean_go_past",
    ]
    group_C_raw = [
        "crit_fixated_flag",
        "crit_dwell_ms",
        "crit_dwell_per_word",
        "crit_fix_per_word",
        "crit_mean_fix_dur",
        "crit_mean_ffd",
        "crit_mean_fprt",
        "crit_first_pass_skip_rate",
        "crit_total_skip_rate",
        "crit_reread_prop",
        "crit_reread_time_share",
        "crit_reg_in_rate",
        "crit_reg_out_rate",
        "crit_mean_go_past",
    ]
    group_C_rel = [
        "crit_dwell_enrichment",
        "crit_vs_noncrit_dwell_ratio",
        "crit_vs_noncrit_fix_ratio",
        "crit_vs_noncrit_skip_diff",
        "crit_vs_noncrit_reread_diff",
        "crit_vs_noncrit_ffd_diff",
    ]

    feature_groups = {
        "A_reading_time": group_A,
        "B1_early_basic": group_B1,
        "B2_late_reread_reg": group_B2,
        "A_plus_B1": group_A + group_B1,
        "A_plus_B2": group_A + group_B2,
        "B_all_paragraph": group_A + group_B1 + group_B2,
        "C_critical_only": group_C_raw,
        "C_critical_plus_rel": group_C_raw + group_C_rel,
        "B_plus_C_raw": group_A + group_B1 + group_B2 + group_C_raw,
        "B_plus_C_full": group_A + group_B1 + group_B2 + group_C_raw + group_C_rel,
    }

    # Sanity check missingness across all feature columns
    all_feats = sorted(set(sum(feature_groups.values(), [])))
    null_counts = feat_df[all_feats].isna().sum()
    print("\nFeature NaN counts (to be imputed inside CV folds):")
    nonzero_nulls = null_counts[null_counts > 0]
    if len(nonzero_nulls) == 0:
        print("  None (0 NaNs)")
    else:
        for k, v in nonzero_nulls.items():
            print(f"  {k}: {v} / {len(feat_df)} ({100*v/len(feat_df):.3f}%)")

    # Quick descriptive check: mean of key features by comprehension outcome (correct vs incorrect)
    print("\nQuick descriptive check (mean by is_correct):")
    check_cols = [
        "para_rt_ms", "para_reading_speed_wps", "para_mean_fix_dur",
        "para_total_skip_rate", "para_reread_prop", "para_reg_out_rate",
        "crit_dwell_per_word", "crit_total_skip_rate", "crit_reread_prop",
        "crit_dwell_enrichment", "crit_vs_noncrit_skip_diff",
    ]
    print(feat_df.groupby("target")[check_cols].mean().T.round(4))

    feat_df.reset_index().to_parquet(OUT_PARQUET, index=False)
    OUT_GROUPS_JSON.write_text(json.dumps(feature_groups, indent=2), encoding="utf-8")
    print(f"\nSaved {len(feat_df):,} trials x {len(all_feats)} engineered features to {OUT_PARQUET}")
    print(f"Saved feature group definitions to {OUT_GROUPS_JSON}")


if __name__ == "__main__":
    main()
