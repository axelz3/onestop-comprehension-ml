"""Phase 6: Interpretability, directional feature analysis, leave-one-group-out ablation,
and participant/difficulty error variability analysis.

Computes:
  1. Standardized Logistic Regression coefficients (averaged across 5 participant folds)
     on B_plus_C_full, showing linear directionality.
  2. Fold-aggregated TreeSHAP values (HistGradientBoostingClassifier) on B_plus_C_full,
     plus feature-value vs. SHAP correlation to check directionality (does more effort /
     rereading / dwelling predict higher or lower comprehension?).
  3. Leave-one-group-out (LOGO) ablation on the full model (removing A, B1, B2, C_raw,
     or C_rel one at a time) under 5-fold participant-grouped CV.
  4. Participant-level and text-difficulty (Ele vs. Adv) breakdown of out-of-fold
     AUROC and Balanced Accuracy.
"""
from pathlib import Path
import json
import os
import warnings
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.environ["LOKY_MAX_CPU_COUNT"] = "1"
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "trial_features.parquet"
GROUPS_PATH = ROOT / "data" / "processed" / "feature_groups.json"
OOF_PATH = ROOT / "results" / "oof_predictions_participant_cv.parquet"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    groups_map = json.loads(GROUPS_PATH.read_text(encoding="utf-8"))
    y = df["target"].to_numpy(dtype=int)
    p_groups = df["participant_id"].to_numpy()
    cv = StratifiedGroupKFold(n_splits=5)

    full_cols = groups_map["B_plus_C_full"]
    X_full = df[full_cols].to_numpy(dtype=float)

    # 1. Standardized Logistic Regression coefficients across 5 participant folds
    lr_coefs = []
    for tr, te in cv.split(X_full, y, p_groups):
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
        ])
        pipe.fit(X_full[tr], y[tr])
        lr_coefs.append(pipe.named_steps["clf"].coef_[0])
    lr_coefs = np.vstack(lr_coefs)

    # 2. Fold-aggregated TreeSHAP values on HistGradientBoostingClassifier (out-of-fold test samples!)
    oof_shap = np.zeros_like(X_full, dtype=float)
    oof_X_imp = np.zeros_like(X_full, dtype=float)
    for tr, te in cv.split(X_full, y, p_groups):
        imp = SimpleImputer(strategy="median")
        X_tr = imp.fit_transform(X_full[tr])
        X_te = imp.transform(X_full[te])
        clf = HistGradientBoostingClassifier(
            class_weight="balanced",
            max_iter=120,
            learning_rate=0.04,
            max_depth=3,
            min_samples_leaf=60,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_tr, y[tr])
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_te)
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]
        oof_shap[te] = sv
        oof_X_imp[te] = X_te

    # Map each feature to its cognitive group
    group_lookup = {}
    for col in groups_map["A_reading_time"]:
        group_lookup[col] = "A: Reading Time"
    for col in groups_map["B1_early_basic"]:
        group_lookup[col] = "B1: Early/Basic Para"
    for col in groups_map["B2_late_reread_reg"]:
        group_lookup[col] = "B2: Late Para"
    for col in groups_map["C_critical_only"]:
        group_lookup[col] = "C: Critical Span"
    for col in groups_map["B_plus_C_full"]:
        if col not in group_lookup:
            group_lookup[col] = "C_rel: Relative Critical"

    feat_summary = []
    for i, col in enumerate(full_cols):
        sv_i = oof_shap[:, i]
        x_i = oof_X_imp[:, i]
        if np.std(sv_i) > 1e-12 and np.std(x_i) > 1e-12:
            corr = float(np.corrcoef(x_i, sv_i)[0, 1])
        else:
            corr = 0.0
        feat_summary.append({
            "feature": col,
            "cognitive_group": group_lookup[col],
            "mean_abs_shap": float(np.mean(np.abs(sv_i))),
            "shap_value_corr": corr,
            "shap_direction": "Higher -> Correct" if corr > 0.05 else ("Higher -> Incorrect" if corr < -0.05 else "Mixed/Nonlinear"),
            "lr_coef_mean": float(np.mean(lr_coefs[:, i])),
            "lr_coef_sd": float(np.std(lr_coefs[:, i], ddof=1)),
        })

    shap_df = pd.DataFrame(feat_summary).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(RES_DIR / "feature_importance_shap_lr.csv", index=False)
    np.savez_compressed(
        RES_DIR / "oof_shap_arrays.npz",
        shap_values=oof_shap,
        X_imp=oof_X_imp,
        feature_names=np.array(full_cols),
    )

    print("=== Top 15 Features by Out-of-Fold Mean |SHAP| (Gradient Boosting, B+C_full) ===")
    print(shap_df.head(15).to_string(index=False))

    print("\n=== Mean |SHAP| Summed by Cognitive Group ===")
    grp_shap = shap_df.groupby("cognitive_group")["mean_abs_shap"].agg(["count", "sum", "mean"]).sort_values("sum", ascending=False)
    grp_shap["share_pct"] = 100.0 * grp_shap["sum"] / grp_shap["sum"].sum()
    print(grp_shap.round(4))
    grp_shap.to_csv(RES_DIR / "shap_by_cognitive_group.csv")

    base_blocks = {
        "A_reading_time": groups_map["A_reading_time"],
        "B1_early_basic": groups_map["B1_early_basic"],
        "B2_late_reread_reg": groups_map["B2_late_reread_reg"],
        "C_critical_only": groups_map["C_critical_only"],
        "C_rel": [c for c in groups_map["B_plus_C_full"] if c not in groups_map["B_plus_C_raw"]],
    }
    logo_rows = []
    for drop_name in ["NONE (Full B+C)"] + list(base_blocks.keys()):
        if drop_name == "NONE (Full B+C)":
            cols = full_cols
        else:
            drop_set = set(base_blocks[drop_name])
            cols = [c for c in full_cols if c not in drop_set]
        X_sub = df[cols].to_numpy(dtype=float)

        for m_name, clf in [
            ("LogisticRegression", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
            ])),
            ("GradientBoosting", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("clf", HistGradientBoostingClassifier(
                    class_weight="balanced", max_iter=120, learning_rate=0.04,
                    max_depth=3, min_samples_leaf=60, l2_regularization=1.0,
                    random_state=RANDOM_STATE,
                )),
            ])),
        ]:
            aucs, baccs = [], []
            for tr, te in cv.split(X_sub, y, p_groups):
                clf.fit(X_sub[tr], y[tr])
                aucs.append(roc_auc_score(y[te], clf.predict_proba(X_sub[te])[:, 1]))
                baccs.append(balanced_accuracy_score(y[te], clf.predict(X_sub[te])))
            logo_rows.append({
                "dropped_group": drop_name,
                "n_features": len(cols),
                "model": m_name,
                "auroc_mean": float(np.mean(aucs)),
                "auroc_sd": float(np.std(aucs, ddof=1)),
                "bacc_mean": float(np.mean(baccs)),
                "bacc_sd": float(np.std(baccs, ddof=1)),
            })
    logo_df = pd.DataFrame(logo_rows)
    logo_df.to_csv(RES_DIR / "logo_ablation.csv", index=False)
    print("\n=== Leave-One-Group-Out (LOGO) Ablation ===")
    print(logo_df.to_string(index=False))

    if OOF_PATH.exists():
        oof = pd.read_parquet(OOF_PATH)
        prob_cols = [c for c in oof.columns if c.startswith("prob__")]
        best_col = max(prob_cols, key=lambda c: roc_auc_score(oof["target"], oof[c]))
        best_pred_col = best_col.replace("prob__", "pred__", 1)
        print(f"\n=== Error & Variability Analysis for Best OOF Model: {best_col} ===")
        print(f"Overall OOF AUROC={roc_auc_score(oof['target'], oof[best_col]):.4f}, "
              f"BalAcc={balanced_accuracy_score(oof['target'], oof[best_pred_col]):.4f}")

        for lvl, sub in oof.groupby("difficulty_level"):
            print(
                f"  Difficulty={lvl}: n={len(sub)}, acc={sub['target'].mean():.4f}, "
                f"AUROC={roc_auc_score(sub['target'], sub[best_col]):.4f}, "
                f"BalAcc={balanced_accuracy_score(sub['target'], sub[best_pred_col]):.4f}"
            )

        p_aucs, p_baccs = [], []
        for pid, sub in oof.groupby("participant_id"):
            if sub["target"].nunique() == 2:
                p_aucs.append(roc_auc_score(sub["target"], sub[best_col]))
                p_baccs.append(balanced_accuracy_score(sub["target"], sub[best_pred_col]))
        print(
            f"  Per-participant AUROC (n={len(p_aucs)} readers with both classes): "
            f"mean={np.mean(p_aucs):.4f}, sd={np.std(p_aucs, ddof=1):.4f}, "
            f"median={np.median(p_aucs):.4f}, IQR=[{np.percentile(p_aucs, 25):.4f}, {np.percentile(p_aucs, 75):.4f}]"
        )
        print(
            f"  Per-participant BalAcc: mean={np.mean(p_baccs):.4f}, sd={np.std(p_baccs, ddof=1):.4f}, "
            f"median={np.median(p_baccs):.4f}"
        )


if __name__ == "__main__":
    main()
