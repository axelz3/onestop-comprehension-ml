"""Phase 5: Leakage-free training and evaluation across cognitive feature groups and models.

Primary validation:
  - 5-fold StratifiedGroupKFold grouped by participant_id (unseen-reader generalization).
  - All preprocessing (median imputation, scaling) and hyperparameter selection (inner
    3-fold StratifiedGroupKFold optimizing AUROC) run strictly inside each training fold.
  - Primary metrics: Balanced Accuracy and AUROC (mean +/- SD across folds, plus
    participant-clustered bootstrap 95% CIs on out-of-fold predictions).

Secondary generalization check:
  - 5-fold StratifiedGroupKFold grouped by article_uid (unseen-article generalization)
    on key feature sets (A, B, C_only, B+C_raw, B+C_full).
"""
from pathlib import Path
import json
import os
import time
import warnings

os.environ["LOKY_MAX_CPU_COUNT"] = "1"
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "trial_features.parquet"
GROUPS_PATH = ROOT / "data" / "processed" / "feature_groups.json"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
N_BOOT = 2000


def get_model_specs() -> dict:
    return {
        "LogisticRegression": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                )),
            ]),
            {"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
        ),
        "RandomForest": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(
                    n_estimators=120,
                    min_samples_leaf=25,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                )),
            ]),
            {
                "clf__max_depth": [5, 10],
            },
        ),
        "GradientBoosting": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", HistGradientBoostingClassifier(
                    class_weight="balanced",
                    max_iter=100,
                    learning_rate=0.04,
                    min_samples_leaf=40,
                    l2_regularization=1.0,
                    random_state=RANDOM_STATE,
                )),
            ]),
            {
                "clf__max_depth": [3, 5],
            },
        ),
    }


def evaluate_nested_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    group_col: str,
    model_name: str,
    pipeline: Pipeline,
    param_grid: dict,
) -> tuple[dict, np.ndarray, np.ndarray]:
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["target"].to_numpy(dtype=int)
    groups = df[group_col].to_numpy()

    outer_cv = StratifiedGroupKFold(n_splits=N_OUTER_FOLDS)
    oof_prob = np.zeros(len(df), dtype=float)
    oof_pred = np.zeros(len(df), dtype=int)

    fold_auroc, fold_bacc, fold_f1_macro, fold_f1_neg = [], [], [], []
    best_params_list = []

    for train_idx, test_idx in outer_cv.split(X, y, groups):
        X_tr, y_tr, g_tr = X[train_idx], y[train_idx], groups[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]

        inner_cv = StratifiedGroupKFold(n_splits=N_INNER_FOLDS)
        gs = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=1,
            refit=True,
        )
        gs.fit(X_tr, y_tr, groups=g_tr)
        best_model = gs.best_estimator_
        best_params_list.append(gs.best_params_)

        prob = best_model.predict_proba(X_te)[:, 1]
        pred = best_model.predict(X_te)

        oof_prob[test_idx] = prob
        oof_pred[test_idx] = pred

        fold_auroc.append(roc_auc_score(y_te, prob))
        fold_bacc.append(balanced_accuracy_score(y_te, pred))
        fold_f1_macro.append(f1_score(y_te, pred, average="macro"))
        fold_f1_neg.append(f1_score(y_te, pred, pos_label=0))

    metrics = {
        "model": model_name,
        "auroc_mean": float(np.mean(fold_auroc)),
        "auroc_sd": float(np.std(fold_auroc, ddof=1)),
        "bacc_mean": float(np.mean(fold_bacc)),
        "bacc_sd": float(np.std(fold_bacc, ddof=1)),
        "f1_macro_mean": float(np.mean(fold_f1_macro)),
        "f1_incorrect_mean": float(np.mean(fold_f1_neg)),
        "oof_auroc": float(roc_auc_score(y, oof_prob)),
        "oof_bacc": float(balanced_accuracy_score(y, oof_pred)),
        "fold_aurocs": [round(x, 5) for x in fold_auroc],
        "fold_baccs": [round(x, 5) for x in fold_bacc],
    }
    return metrics, oof_prob, oof_pred


def cluster_bootstrap_diff(
    y: np.ndarray,
    groups: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = RANDOM_STATE,
) -> dict:
    """Participant-clustered bootstrap comparing B minus A on AUROC and Balanced Accuracy."""
    rng = np.random.default_rng(seed)
    uniq_groups = np.unique(groups)
    group_to_idx = {g: np.where(groups == g)[0] for g in uniq_groups}

    diffs_auc = np.empty(n_boot, dtype=float)
    diffs_bacc = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        sampled_g = rng.choice(uniq_groups, size=len(uniq_groups), replace=True)
        idx = np.concatenate([group_to_idx[g] for g in sampled_g])
        yb = y[idx]
        diffs_auc[b] = roc_auc_score(yb, prob_b[idx]) - roc_auc_score(yb, prob_a[idx])
        diffs_bacc[b] = balanced_accuracy_score(yb, pred_b[idx]) - balanced_accuracy_score(yb, pred_a[idx])

    def summarize(arr: np.ndarray) -> dict:
        p_two = 2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0)))
        return {
            "delta_mean": float(np.mean(arr)),
            "ci_low": float(np.percentile(arr, 2.5)),
            "ci_high": float(np.percentile(arr, 97.5)),
            "p_boot_two_sided": min(1.0, p_two),
        }

    return {
        "auroc": summarize(diffs_auc),
        "bacc": summarize(diffs_bacc),
    }


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(DATA_PATH)
    feature_groups = json.loads(GROUPS_PATH.read_text(encoding="utf-8"))
    y = df["target"].to_numpy(dtype=int)
    p_groups = df["participant_id"].to_numpy()

    print(f"Loaded {len(df):,} trials ({df['participant_id'].nunique()} participants, "
          f"{df['article_uid'].nunique()} articles). Positive rate={y.mean():.4f}")

    # 0. Majority-class baseline (participant-grouped CV)
    outer_cv = StratifiedGroupKFold(n_splits=N_OUTER_FOLDS)
    dummy_aucs, dummy_baccs, dummy_f1s = [], [], []
    for tr, te in outer_cv.split(df, y, p_groups):
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(np.zeros((len(tr), 1)), y[tr])
        prob = dummy.predict_proba(np.zeros((len(te), 1)))[:, 1]
        pred = dummy.predict(np.zeros((len(te), 1)))
        dummy_aucs.append(roc_auc_score(y[te], prob))
        dummy_baccs.append(balanced_accuracy_score(y[te], pred))
        dummy_f1s.append(f1_score(y[te], pred, average="macro"))

    rows = [{
        "cv_split": "participant_5fold",
        "feature_group": "0_majority_baseline",
        "n_features": 0,
        "model": "MajorityBaseline",
        "auroc_mean": float(np.mean(dummy_aucs)),
        "auroc_sd": float(np.std(dummy_aucs, ddof=1)),
        "bacc_mean": float(np.mean(dummy_baccs)),
        "bacc_sd": float(np.std(dummy_baccs, ddof=1)),
        "f1_macro_mean": float(np.mean(dummy_f1s)),
        "f1_incorrect_mean": 0.0,
        "oof_auroc": 0.5,
        "oof_bacc": 0.5,
    }]

    model_specs = get_model_specs()
    oof_store = {}  # (model_name, fg_name) -> (prob, pred)

    print("\n=== Primary Evaluation: 5-fold Participant-Grouped CV ===")
    for fg_name, cols in feature_groups.items():
        for m_name, (pipe, grid) in model_specs.items():
            metrics, oof_p, oof_y = evaluate_nested_cv(
                df, cols, "participant_id", m_name, pipe, grid
            )
            oof_store[(m_name, fg_name)] = (oof_p, oof_y)
            row = {
                "cv_split": "participant_5fold",
                "feature_group": fg_name,
                "n_features": len(cols),
                **{k: v for k, v in metrics.items() if not k.startswith("fold_")},
            }
            rows.append(row)
            print(
                f"  [{fg_name:20s} | {len(cols):2d}f] {m_name:18s} -> "
                f"AUROC={metrics['auroc_mean']:.4f} +/- {metrics['auroc_sd']:.4f} | "
                f"BalAcc={metrics['bacc_mean']:.4f} +/- {metrics['bacc_sd']:.4f}",
                flush=True,
            )
        pd.DataFrame(rows).to_csv(RES_DIR / "cv_metrics.csv", index=False)

    # Hypothesis contrast tests via participant-clustered bootstrap
    contrasts_to_test = [
        ("H2_early_vs_RT", "A_reading_time", "A_plus_B1"),
        ("H1_late_vs_RT", "A_reading_time", "A_plus_B2"),
        ("AllPara_vs_RT", "A_reading_time", "B_all_paragraph"),
        ("H3_BplusCraw_vs_B", "B_all_paragraph", "B_plus_C_raw"),
        ("H3_BplusCfull_vs_B", "B_all_paragraph", "B_plus_C_full"),
        ("CritOnly_vs_B", "B_all_paragraph", "C_critical_only"),
        ("CritPlusRel_vs_B", "B_all_paragraph", "C_critical_plus_rel"),
        ("CritOnly_vs_RT", "A_reading_time", "C_critical_only"),
    ]
    contrast_results = []
    print("\n=== Participant-Clustered Bootstrap Contrasts (2,000 resamples) ===")
    for m_name in model_specs.keys():
        for label, fg_a, fg_b in contrasts_to_test:
            pa, ya = oof_store[(m_name, fg_a)]
            pb, yb = oof_store[(m_name, fg_b)]
            res = cluster_bootstrap_diff(y, p_groups, pa, pb, ya, yb)
            contrast_results.append({
                "model": m_name,
                "contrast": label,
                "baseline_group": fg_a,
                "comparison_group": fg_b,
                "delta_auroc": res["auroc"]["delta_mean"],
                "auroc_ci_low": res["auroc"]["ci_low"],
                "auroc_ci_high": res["auroc"]["ci_high"],
                "auroc_p": res["auroc"]["p_boot_two_sided"],
                "delta_bacc": res["bacc"]["delta_mean"],
                "bacc_ci_low": res["bacc"]["ci_low"],
                "bacc_ci_high": res["bacc"]["ci_high"],
                "bacc_p": res["bacc"]["p_boot_two_sided"],
            })
            print(
                f"  {m_name:18s} | {label:20s}: "
                f"dAUROC={res['auroc']['delta_mean']:+.4f} "
                f"[{res['auroc']['ci_low']:+.4f}, {res['auroc']['ci_high']:+.4f}] (p={res['auroc']['p_boot_two_sided']:.4f}) | "
                f"dBalAcc={res['bacc']['delta_mean']:+.4f} "
                f"[{res['bacc']['ci_low']:+.4f}, {res['bacc']['ci_high']:+.4f}]"
            )

    # Secondary Generalization Check: 5-fold Article-Grouped CV (unseen texts)
    print("\n=== Secondary Generalization Check: 5-fold Article-Grouped CV ===")
    sec_groups = ["A_reading_time", "B_all_paragraph", "C_critical_only", "C_critical_plus_rel", "B_plus_C_raw", "B_plus_C_full"]
    for fg_name in sec_groups:
        cols = feature_groups[fg_name]
        for m_name, (pipe, grid) in model_specs.items():
            metrics, _, _ = evaluate_nested_cv(
                df, cols, "article_uid", m_name, pipe, grid
            )
            rows.append({
                "cv_split": "article_5fold",
                "feature_group": fg_name,
                "n_features": len(cols),
                **{k: v for k, v in metrics.items() if not k.startswith("fold_")},
            })
            print(
                f"  [ART | {fg_name:20s}] {m_name:18s} -> "
                f"AUROC={metrics['auroc_mean']:.4f} +/- {metrics['auroc_sd']:.4f} | "
                f"BalAcc={metrics['bacc_mean']:.4f} +/- {metrics['bacc_sd']:.4f}",
                flush=True,
            )
        pd.DataFrame(rows).to_csv(RES_DIR / "cv_metrics.csv", index=False)

    # Save results and out-of-fold predictions
    res_df = pd.DataFrame(rows)
    res_df.to_csv(RES_DIR / "cv_metrics.csv", index=False)

    contrast_df = pd.DataFrame(contrast_results)
    contrast_df.to_csv(RES_DIR / "bootstrap_contrasts.csv", index=False)

    oof_df = df[["participant_id", "TRIAL_INDEX", "article_uid", "paragraph_uid", "difficulty_level", "target"]].copy()
    for (m_name, fg_name), (p, yhat) in oof_store.items():
        oof_df[f"prob__{m_name}__{fg_name}"] = p
        oof_df[f"pred__{m_name}__{fg_name}"] = yhat
    oof_df.to_parquet(RES_DIR / "oof_predictions_participant_cv.parquet", index=False)

    print(f"\nSaved cv_metrics.csv, bootstrap_contrasts.csv, and oof predictions in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
