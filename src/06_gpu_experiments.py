"""Phase 6 (GPU / Stronger Machine): Upgraded tabular boosting (XGBoost, LightGBM),
crossed double-unseen evaluation (unseen readers x unseen articles), and lightweight
PyTorch word-level gaze sequence models (1D-CNN and BiGRU).

Uses the exact same 5-fold StratifiedGroupKFold (grouped by participant_id) and the
exact same 9,718 initial Ordinary Reading trials (180 participants) as 03_train_eval.py
so all metrics are directly comparable.

Usage (on NVIDIA GPU machine):
    python src/06_gpu_experiments.py
Optional flags:
    --skip-tabular       Skip tabular boosting + crossed split
    --skip-sequence      Skip PyTorch 1D-CNN and BiGRU sequence models
    --include-cpu-lgbm   Run LightGBM even if only CPU wheel is installed
    --epochs 30          Max epochs for PyTorch models (early stopping enabled)
"""
from __future__ import annotations

import argparse
import ast
import json
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW_ZIP = ROOT / "data" / "raw" / "ia_Paragraph_ordinary.csv.zip"
CSV_MEMBER = "ia_Paragraph_ordinary.csv"
TABULAR_FULL_PATH = ROOT / "data" / "processed" / "trial_features_full.parquet"
TABULAR_BASE_PATH = ROOT / "data" / "processed" / "trial_features.parquet"
GROUPS_PATH = ROOT / "data" / "processed" / "feature_groups.json"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
N_BOOT = 2000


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
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(groups)
    g2idx = {g: np.where(groups == g)[0] for g in uniq_g}
    d_auc = np.empty(n_boot, dtype=float)
    d_bacc = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sg = rng.choice(uniq_g, size=len(uniq_g), replace=True)
        idx = np.concatenate([g2idx[g] for g in sg])
        yb = y[idx]
        d_auc[b] = roc_auc_score(yb, prob_b[idx]) - roc_auc_score(yb, prob_a[idx])
        d_bacc[b] = balanced_accuracy_score(yb, pred_b[idx]) - balanced_accuracy_score(yb, pred_a[idx])

    def summarize(arr: np.ndarray) -> dict:
        p_two = 2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0)))
        return {
            "delta": float(np.mean(arr)),
            "ci_low": float(np.percentile(arr, 2.5)),
            "ci_high": float(np.percentile(arr, 97.5)),
            "p": min(1.0, p_two),
        }

    return {"auroc": summarize(d_auc), "bacc": summarize(d_bacc)}


# =============================================================================
# PART A: Upgraded Tabular Boosting (XGBoost GPU + LightGBM) + Crossed Split
# =============================================================================
def run_tabular_gpu_experiments(has_cuda: bool, include_cpu_lgbm: bool = False) -> tuple[list[dict], list[dict]]:
    data_path = TABULAR_FULL_PATH if TABULAR_FULL_PATH.exists() else TABULAR_BASE_PATH
    df = pd.read_parquet(data_path)
    fg_map = json.loads(GROUPS_PATH.read_text(encoding="utf-8"))
    y = df["target"].to_numpy(dtype=int)
    p_groups = df["participant_id"].to_numpy()
    a_groups = df["article_uid"].to_numpy()

    models: dict[str, tuple[Pipeline, dict]] = {}

    try:
        from xgboost import XGBClassifier

        xgb_device = "cuda" if has_cuda else "cpu"
        # Compute scale_pos_weight dynamically inside CV via sample_weight or fixed ratio?
        # Here we compute fold-exact scale_pos_weight via a thin wrapper? Simpler:
        # positive class is majority (81%), negative is minority (19%), so scale_pos_weight = n_neg / n_pos (~0.232)
        # balances both classes so p=0.5 aligns with Balanced Accuracy!
        models["XGBoost"] = (
            Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("clf", XGBClassifier(
                    n_estimators=220,
                    learning_rate=0.03,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    tree_method="hist",
                    device=xgb_device,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )),
            ]),
            {
                "clf__max_depth": [3, 5],
                "clf__min_child_weight": [15, 40],
                "clf__reg_lambda": [1.0, 5.0],
            },
        )
        print(f"XGBoost enabled (device={xgb_device}).")
    except ImportError:
        print("XGBoost not installed (pip install xgboost). Skipping XGBoost.")

    try:
        from catboost import CatBoostClassifier

        cb_task = "GPU" if has_cuda else "CPU"
        models["CatBoost"] = (
            Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("clf", CatBoostClassifier(
                    iterations=300,
                    learning_rate=0.04,
                    auto_class_weights="Balanced",
                    task_type=cb_task,
                    random_seed=RANDOM_STATE,
                    verbose=0,
                )),
            ]),
            {
                "clf__depth": [4, 6],
                "clf__l2_leaf_reg": [3.0, 10.0],
            },
        )
        print(f"CatBoost enabled (task_type={cb_task}).")
    except ImportError:
        print("CatBoost not installed (pip install catboost). Skipping CatBoost.")

    lgbm_device = "cpu"
    try:
        from lightgbm import LGBMClassifier

        # Try CUDA/GPU first if an NVIDIA GPU is available, falling back to CPU
        # if the installed LightGBM wheel was not compiled with GPU/CUDA support.
        if has_cuda:
            rng_probe = np.random.default_rng(0)
            X_probe = rng_probe.normal(size=(40, 4))
            y_probe = np.array([0, 1] * 20)
            for cand in ("cuda", "gpu"):
                try:
                    probe = LGBMClassifier(n_estimators=2, device=cand, verbose=-1)
                    probe.fit(X_probe, y_probe)
                    lgbm_device = cand
                    break
                except Exception:
                    pass

        if has_cuda and lgbm_device == "cpu" and not include_cpu_lgbm:
            print(
                "LightGBM wheel is CPU-only (skipping to keep run on GPU; "
                "pass --include-cpu-lgbm to run it on CPU)."
            )
        else:
            models["LightGBM"] = (
                Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("clf", LGBMClassifier(
                        n_estimators=220,
                        learning_rate=0.03,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        class_weight="balanced",
                        device=lgbm_device,
                        random_state=RANDOM_STATE,
                        n_jobs=1 if lgbm_device != "cpu" else -1,
                        verbose=-1,
                    )),
                ]),
                {
                    "clf__max_depth": [3, 5],
                    "clf__num_leaves": [7, 15],
                    "clf__min_child_samples": [30, 60],
                    "clf__reg_lambda": [1.0, 5.0],
                },
            )
            print(f"LightGBM enabled (device={lgbm_device}).")
    except ImportError:
        print("LightGBM not installed (pip install lightgbm). Skipping LightGBM.")

    if not models:
        return [], []

    fg_list = [
        "A_reading_time",
        "A_plus_B1",
        "A_plus_B2",
        "B_all_paragraph",
        "C_critical_only",
        "C_critical_plus_rel",
        "B_plus_C_raw",
        "B_plus_C_full",
    ]
    if "D_all_gaze_plus_fixations" in fg_map and TABULAR_FULL_PATH.exists():
        fg_list.append("D_all_gaze_plus_fixations")

    outer_cv = StratifiedGroupKFold(n_splits=N_OUTER_FOLDS)
    rows: list[dict] = []
    oof_store: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    print("\n=== PART A1: 5-Fold Participant-Grouped CV (XGBoost / LightGBM) ===")
    for fg in fg_list:
        cols = fg_map[fg]
        X = df[cols].to_numpy(dtype=float)
        for m_name, (pipe, grid) in models.items():
            oof_prob = np.zeros(len(df), dtype=float)
            oof_pred = np.zeros(len(df), dtype=int)
            fold_aucs, fold_baccs = [], []

            for tr, te in outer_cv.split(X, y, p_groups):
                if m_name == "XGBoost":
                    pipe.set_params(clf__scale_pos_weight=float((y[tr] == 0).sum() / (y[tr] == 1).sum()))
                inner_cv = StratifiedGroupKFold(n_splits=N_INNER_FOLDS)
                # Use n_jobs=1 for GridSearchCV when XGBoost runs on CUDA to avoid GPU contention
                # Use n_jobs=1 for GridSearchCV when a model runs on GPU to avoid contention
                use_gpu = has_cuda and (
                    m_name in ("XGBoost", "CatBoost")
                    or (m_name == "LightGBM" and lgbm_device != "cpu")
                )
                gs_jobs = 1 if use_gpu else -1
                gs = GridSearchCV(
                    pipe, grid, scoring="roc_auc", cv=inner_cv, n_jobs=gs_jobs, refit=True
                )
                gs.fit(X[tr], y[tr], groups=p_groups[tr])
                best = gs.best_estimator_
                prob = best.predict_proba(X[te])[:, 1]
                pred = best.predict(X[te])
                oof_prob[te] = prob
                oof_pred[te] = pred
                fold_aucs.append(roc_auc_score(y[te], prob))
                fold_baccs.append(balanced_accuracy_score(y[te], pred))

            oof_store[(m_name, fg)] = (oof_prob, oof_pred)
            row = {
                "experiment": "tabular_participant_5fold",
                "feature_group": fg,
                "n_features": len(cols),
                "model": m_name,
                "auroc_mean": float(np.mean(fold_aucs)),
                "auroc_sd": float(np.std(fold_aucs, ddof=1)),
                "bacc_mean": float(np.mean(fold_baccs)),
                "bacc_sd": float(np.std(fold_baccs, ddof=1)),
                "oof_auroc": float(roc_auc_score(y, oof_prob)),
                "oof_bacc": float(balanced_accuracy_score(y, oof_pred)),
            }
            rows.append(row)
            print(
                f"  [{fg:20s}] {m_name:10s} -> "
                f"AUROC={row['auroc_mean']:.4f} +/- {row['auroc_sd']:.4f} | "
                f"BalAcc={row['bacc_mean']:.4f} +/- {row['bacc_sd']:.4f}",
                flush=True,
            )

    # Bootstrap contrasts
    contrasts_out: list[dict] = []
    contrast_pairs = [
        ("H2_early_vs_RT", "A_reading_time", "A_plus_B1"),
        ("H1_late_vs_RT", "A_reading_time", "A_plus_B2"),
        ("H3_BplusCraw_vs_B", "B_all_paragraph", "B_plus_C_raw"),
        ("H3_BplusCfull_vs_B", "B_all_paragraph", "B_plus_C_full"),
        ("CritOnly_vs_B", "B_all_paragraph", "C_critical_only"),
    ]
    print("\n=== PART A2: Participant-Clustered Bootstrap Contrasts ===")
    for m_name in models:
        for cname, fa, fb in contrast_pairs:
            pa, ya = oof_store[(m_name, fa)]
            pb, yb = oof_store[(m_name, fb)]
            res = cluster_bootstrap_diff(y, p_groups, pa, pb, ya, yb)
            contrasts_out.append({
                "model": m_name,
                "contrast": cname,
                "delta_auroc": res["auroc"]["delta"],
                "auroc_ci_low": res["auroc"]["ci_low"],
                "auroc_ci_high": res["auroc"]["ci_high"],
                "auroc_p": res["auroc"]["p"],
                "delta_bacc": res["bacc"]["delta"],
                "bacc_ci_low": res["bacc"]["ci_low"],
                "bacc_ci_high": res["bacc"]["ci_high"],
                "bacc_p": res["bacc"]["p"],
            })
            print(
                f"  {m_name:10s} | {cname:20s}: "
                f"dAUROC={res['auroc']['delta']:+.4f} "
                f"[{res['auroc']['ci_low']:+.4f}, {res['auroc']['ci_high']:+.4f}] (p={res['auroc']['p']:.4f})",
                flush=True,
            )

    # PART A3: Crossed Double-Unseen Evaluation (Simultaneously Unseen Readers AND Unseen Articles)
    print("\n=== PART A3: Crossed Double-Unseen Splits (5x Unseen Readers AND Unseen Articles) ===")
    p_splitter = GroupShuffleSplit(n_splits=5, test_size=0.25, random_state=RANDOM_STATE)
    a_splitter = GroupShuffleSplit(n_splits=5, test_size=0.25, random_state=RANDOM_STATE + 7)
    p_splits = list(p_splitter.split(df, y, p_groups))
    a_splits = list(a_splitter.split(df, y, a_groups))

    for fg in ["A_reading_time", "B_all_paragraph", "C_critical_only", "B_plus_C_raw", "B_plus_C_full"]:
        cols = fg_map[fg]
        X = df[cols].to_numpy(dtype=float)
        for m_name, (pipe, grid) in models.items():
            aucs, baccs = [], []
            for (p_tr, p_te), (a_tr, a_te) in zip(p_splits, a_splits):
                tr_mask = np.zeros(len(df), dtype=bool)
                te_mask = np.zeros(len(df), dtype=bool)
                tr_p = set(p_groups[p_tr])
                te_p = set(p_groups[p_te])
                tr_a = set(a_groups[a_tr])
                te_a = set(a_groups[a_te])
                for i in range(len(df)):
                    if p_groups[i] in tr_p and a_groups[i] in tr_a:
                        tr_mask[i] = True
                    elif p_groups[i] in te_p and a_groups[i] in te_a:
                        te_mask[i] = True
                tr_idx = np.where(tr_mask)[0]
                te_idx = np.where(te_mask)[0]

                if m_name == "XGBoost":
                    pipe.set_params(clf__scale_pos_weight=float((y[tr_idx] == 0).sum() / (y[tr_idx] == 1).sum()))
                inner_cv = StratifiedGroupKFold(n_splits=N_INNER_FOLDS)
                # Use n_jobs=1 for GridSearchCV when a model runs on GPU to avoid contention
                use_gpu = has_cuda and (
                    m_name in ("XGBoost", "CatBoost")
                    or (m_name == "LightGBM" and lgbm_device != "cpu")
                )
                gs_jobs = 1 if use_gpu else -1
                gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner_cv, n_jobs=gs_jobs, refit=True)
                gs.fit(X[tr_idx], y[tr_idx], groups=p_groups[tr_idx])
                best = gs.best_estimator_
                aucs.append(roc_auc_score(y[te_idx], best.predict_proba(X[te_idx])[:, 1]))
                baccs.append(balanced_accuracy_score(y[te_idx], best.predict(X[te_idx])))

            row = {
                "experiment": "crossed_double_unseen_5x",
                "feature_group": fg,
                "n_features": len(cols),
                "model": m_name,
                "auroc_mean": float(np.mean(aucs)),
                "auroc_sd": float(np.std(aucs, ddof=1)),
                "bacc_mean": float(np.mean(baccs)),
                "bacc_sd": float(np.std(baccs, ddof=1)),
                "oof_auroc": np.nan,
                "oof_bacc": np.nan,
            }
            rows.append(row)
            print(
                f"  [CROSSED | {fg:18s}] {m_name:10s} -> "
                f"AUROC={row['auroc_mean']:.4f} +/- {row['auroc_sd']:.4f} | "
                f"BalAcc={row['bacc_mean']:.4f} +/- {row['bacc_sd']:.4f}",
                flush=True,
            )

    return rows, contrasts_out


# =============================================================================
# PART B: Lightweight PyTorch Word-Level Gaze Sequence Models (1D-CNN & BiGRU)
# =============================================================================
def build_word_sequences() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load filtered initial Ordinary Reading word-level gaze sequences.

    Returns:
      X_seq: (N_trials, MAX_LEN, 12) float32 tensor
             Channels 0..9 = gaze measures; Channel 10 = in_critical; Channel 11 = in_distractor
      lengths: (N_trials,) int32 actual paragraph word lengths
      y: (N_trials,) int64 comprehension target (0/1)
      participants: (N_trials,) participant_id strings aligned with trial_features.parquet
    """
    usecols = [
        "participant_id", "TRIAL_INDEX", "question_preview", "practice_trial",
        "repeated_reading_trial", "is_correct", "critical_span_indices",
        "distractor_span_indices", "IA_ID", "IA_DWELL_TIME", "IA_FIXATION_COUNT",
        "IA_FIRST_FIXATION_DURATION", "IA_FIRST_RUN_DWELL_TIME",
        "IA_REGRESSION_PATH_DURATION", "IA_SKIP", "IA_RUN_COUNT",
        "IA_REGRESSION_IN", "IA_REGRESSION_OUT_FULL_COUNT",
    ]
    print("\nLoading word-level sequences from raw zip (exact 9,718 initial trials)...")
    with zipfile.ZipFile(RAW_ZIP) as zf:
        df = pd.read_csv(zf.open(CSV_MEMBER), usecols=usecols, na_values=["."], low_memory=False)

    df = df[
        (df["question_preview"] == False)
        & (df["practice_trial"] == False)
        & (df["repeated_reading_trial"] == False)
    ].sort_values(["participant_id", "TRIAL_INDEX", "IA_ID"]).reset_index(drop=True)

    # Exact 0-based span masks (fixing auxiliary_span_type 1-word offset)
    def span_mask(col_name: str) -> np.ndarray:
        parsed = {}
        for s in df[col_name].dropna().unique():
            try:
                v = ast.literal_eval(s)
                parsed[s] = v if isinstance(v, list) else []
            except Exception:
                parsed[s] = []
        wp = df["IA_ID"].to_numpy() - 1
        vals = df[col_name].to_numpy()
        mask = np.zeros(len(df), dtype=np.float32)
        for s_val, spans in parsed.items():
            if not spans:
                continue
            idx = np.where(vals == s_val)[0]
            w = wp[idx]
            hit = np.zeros(len(idx), dtype=bool)
            for s0, e0 in spans:
                hit |= (w >= s0) & (w < e0)
            mask[idx] = hit.astype(np.float32)
        return mask

    in_crit = span_mask("critical_span_indices")
    in_dist = span_mask("distractor_span_indices")

    feats = np.column_stack([
        np.log1p(df["IA_DWELL_TIME"].fillna(0.0).clip(lower=0).to_numpy(dtype=np.float32)),
        df["IA_FIXATION_COUNT"].fillna(0.0).to_numpy(dtype=np.float32),
        np.log1p(df["IA_FIRST_FIXATION_DURATION"].fillna(0.0).clip(lower=0).to_numpy(dtype=np.float32)),
        np.log1p(df["IA_FIRST_RUN_DWELL_TIME"].fillna(0.0).clip(lower=0).to_numpy(dtype=np.float32)),
        np.log1p(df["IA_REGRESSION_PATH_DURATION"].fillna(0.0).clip(lower=0).to_numpy(dtype=np.float32)),
        df["IA_SKIP"].fillna(0.0).to_numpy(dtype=np.float32),
        (df["IA_FIXATION_COUNT"].fillna(0.0) == 0).to_numpy(dtype=np.float32),
        (df["IA_RUN_COUNT"].fillna(0.0) > 1).to_numpy(dtype=np.float32),
        (df["IA_REGRESSION_IN"].fillna(0.0) > 0).to_numpy(dtype=np.float32),
        df["IA_REGRESSION_OUT_FULL_COUNT"].fillna(0.0).to_numpy(dtype=np.float32),
        in_crit,
        in_dist,
    ])

    # Pack into padded (N_trials, MAX_LEN, 12) tensor
    trial_ids = df.groupby(["participant_id", "TRIAL_INDEX"], sort=False).ngroup().to_numpy()
    n_trials = int(trial_ids.max()) + 1
    assert n_trials == 9718, f"Expected 9,718 trials, got {n_trials}"

    # Start indices of each trial
    change_idx = np.flatnonzero(np.diff(trial_ids)) + 1
    starts = np.concatenate([[0], change_idx])
    ends = np.concatenate([change_idx, [len(df)]])
    lengths = (ends - starts).astype(np.int32)
    max_len = int(lengths.max())

    X_seq = np.zeros((n_trials, max_len, feats.shape[1]), dtype=np.float32)
    y = np.zeros(n_trials, dtype=np.int64)
    participants = np.empty(n_trials, dtype=object)

    y_col = df["is_correct"].to_numpy(dtype=np.int64)
    p_col = df["participant_id"].to_numpy()

    for t in range(n_trials):
        s, e = starts[t], ends[t]
        X_seq[t, : e - s, :] = feats[s:e]
        y[t] = y_col[s]
        participants[t] = p_col[s]

    print(f"Built sequence tensor: shape={X_seq.shape}, max_len={max_len}, positive_rate={y.mean():.4f}")
    return X_seq, lengths, y, participants


def run_sequence_gpu_experiments(max_epochs: int = 30) -> tuple[list[dict], list[dict]]:
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        print("\nPyTorch not installed. Install with CUDA using:")
        print("  pip install torch --index-url https://download.pytorch.org/whl/cu124")
        return [], []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== PART B: PyTorch Word-Level Gaze Sequence Models (device={device}) ===")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    X_seq_all, lengths, y, p_groups = build_word_sequences()
    n_trials, max_len, _ = X_seq_all.shape
    valid_mask_all = (np.arange(max_len)[None, :] < lengths[:, None]).astype(np.float32)

    class GazeCNN1D(nn.Module):
        def __init__(self, in_ch: int, hidden: int = 64, dropout: float = 0.35):
            super().__init__()
            self.conv3 = nn.Conv1d(in_ch, hidden // 2, kernel_size=3, padding=1)
            self.conv5 = nn.Conv1d(in_ch, hidden // 2, kernel_size=5, padding=2)
            self.bn1 = nn.BatchNorm1d(hidden)
            self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm1d(hidden)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Sequential(
                nn.Linear(hidden * 2, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            # x: (B, L, C) -> (B, C, L)
            xt = x.transpose(1, 2)
            h = torch.cat([self.conv3(xt), self.conv5(xt)], dim=1)
            h = self.drop(torch.relu(self.bn1(h)))
            h = self.drop(torch.relu(self.bn2(self.conv2(h))))  # (B, H, L)
            m = mask.unsqueeze(1)  # (B, 1, L)
            mean_pool = (h * m).sum(dim=2) / m.sum(dim=2).clamp(min=1.0)
            max_pool = h.masked_fill(m == 0, -1e9).max(dim=2).values
            return self.head(torch.cat([mean_pool, max_pool], dim=1)).squeeze(-1)

    class GazeBiGRU(nn.Module):
        def __init__(self, in_ch: int, hidden: int = 48, dropout: float = 0.35):
            super().__init__()
            self.gru = nn.GRU(in_ch, hidden, num_layers=1, batch_first=True, bidirectional=True)
            self.drop = nn.Dropout(dropout)
            self.attn = nn.Linear(hidden * 2, 1)
            self.head = nn.Sequential(
                nn.Linear(hidden * 4, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            h, _ = self.gru(x)  # (B, L, 2H)
            h = self.drop(h)
            scores = self.attn(h).squeeze(-1).masked_fill(mask == 0, -1e9)
            weights = torch.softmax(scores, dim=1).unsqueeze(-1)
            attn_pool = (h * weights).sum(dim=1)
            m = mask.unsqueeze(-1)
            mean_pool = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            return self.head(torch.cat([attn_pool, mean_pool], dim=1)).squeeze(-1)

    configs = [
        ("Seq_ParagraphOnly", list(range(10))),
        ("Seq_WithSpans", list(range(12))),
    ]
    arch_specs = [
        ("CNN1D", GazeCNN1D),
        ("BiGRU", GazeBiGRU),
    ]

    outer_cv = StratifiedGroupKFold(n_splits=N_OUTER_FOLDS)
    rows: list[dict] = []
    oof_store: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    for cfg_name, ch_idx in configs:
        X_cfg = X_seq_all[:, :, ch_idx]
        for arch_name, arch_cls in arch_specs:
            oof_prob = np.zeros(n_trials, dtype=float)
            oof_pred = np.zeros(n_trials, dtype=int)
            fold_aucs, fold_baccs = [], []

            for fold_i, (tr_full, te) in enumerate(outer_cv.split(X_cfg, y, p_groups)):
                torch.manual_seed(RANDOM_STATE + fold_i)

                # Inner participant-grouped validation split (15% of train readers) for early stopping
                inner_split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_STATE + fold_i)
                tr_rel, val_rel = next(inner_split.split(tr_full, y[tr_full], p_groups[tr_full]))
                tr = tr_full[tr_rel]
                val = tr_full[val_rel]

                # Standardize continuous gaze channels strictly on valid tokens in `tr`
                X_tr = X_cfg[tr].copy()
                X_val = X_cfg[val].copy()
                X_te = X_cfg[te].copy()
                m_tr = valid_mask_all[tr]
                m_val = valid_mask_all[val]
                m_te = valid_mask_all[te]

                valid_bool = m_tr.astype(bool)
                for c in range(min(10, len(ch_idx))):
                    vals_c = X_tr[:, :, c][valid_bool]
                    mu, sd = float(vals_c.mean()), float(vals_c.std()) + 1e-6
                    X_tr[:, :, c] = ((X_tr[:, :, c] - mu) / sd) * m_tr
                    X_val[:, :, c] = ((X_val[:, :, c] - mu) / sd) * m_val
                    X_te[:, :, c] = ((X_te[:, :, c] - mu) / sd) * m_te

                # Balance classes via pos_weight = n_neg / n_pos on training fold
                n_pos = float((y[tr] == 1).sum())
                n_neg = float((y[tr] == 0).sum())
                pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=device)

                tr_loader = DataLoader(
                    TensorDataset(
                        torch.from_numpy(X_tr),
                        torch.from_numpy(m_tr),
                        torch.from_numpy(y[tr].astype(np.float32)),
                    ),
                    batch_size=128,
                    shuffle=True,
                )

                model = arch_cls(in_ch=len(ch_idx)).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
                loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

                best_val_auc = -1.0
                best_state = None
                patience, bad_epochs = 6, 0

                X_val_t = torch.from_numpy(X_val).to(device)
                m_val_t = torch.from_numpy(m_val).to(device)

                for _epoch in range(max_epochs):
                    model.train()
                    for bx, bm, by in tr_loader:
                        bx, bm, by = bx.to(device), bm.to(device), by.to(device)
                        opt.zero_grad()
                        logits = model(bx, bm)
                        loss = loss_fn(logits, by)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()

                    model.eval()
                    with torch.no_grad():
                        val_probs = torch.sigmoid(model(X_val_t, m_val_t)).cpu().numpy()
                    val_auc = roc_auc_score(y[val], val_probs)
                    if val_auc > best_val_auc + 1e-4:
                        best_val_auc = val_auc
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        bad_epochs = 0
                    else:
                        bad_epochs += 1
                        if bad_epochs >= patience:
                            break

                if best_state is not None:
                    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                model.eval()
                with torch.no_grad():
                    te_probs = torch.sigmoid(
                        model(torch.from_numpy(X_te).to(device), torch.from_numpy(m_te).to(device))
                    ).cpu().numpy()
                te_preds = (te_probs >= 0.5).astype(int)

                oof_prob[te] = te_probs
                oof_pred[te] = te_preds
                fold_aucs.append(roc_auc_score(y[te], te_probs))
                fold_baccs.append(balanced_accuracy_score(y[te], te_preds))

            oof_store[(arch_name, cfg_name)] = (oof_prob, oof_pred)
            row = {
                "experiment": "sequence_participant_5fold",
                "feature_group": cfg_name,
                "n_features": len(ch_idx),
                "model": arch_name,
                "auroc_mean": float(np.mean(fold_aucs)),
                "auroc_sd": float(np.std(fold_aucs, ddof=1)),
                "bacc_mean": float(np.mean(fold_baccs)),
                "bacc_sd": float(np.std(fold_baccs, ddof=1)),
                "oof_auroc": float(roc_auc_score(y, oof_prob)),
                "oof_bacc": float(balanced_accuracy_score(y, oof_pred)),
            }
            rows.append(row)
            print(
                f"  [{cfg_name:18s} | {len(ch_idx):2d}ch] {arch_name:8s} -> "
                f"AUROC={row['auroc_mean']:.4f} +/- {row['auroc_sd']:.4f} | "
                f"BalAcc={row['bacc_mean']:.4f} +/- {row['bacc_sd']:.4f}",
                flush=True,
            )

    # Sequence H3 contrast: WithSpans vs ParagraphOnly
    contrasts_out: list[dict] = []
    for arch_name, _ in arch_specs:
        pa, ya = oof_store[(arch_name, "Seq_ParagraphOnly")]
        pb, yb = oof_store[(arch_name, "Seq_WithSpans")]
        res = cluster_bootstrap_diff(y, p_groups, pa, pb, ya, yb)
        contrasts_out.append({
            "model": arch_name,
            "contrast": "H3_SeqWithSpans_vs_SeqParaOnly",
            "delta_auroc": res["auroc"]["delta"],
            "auroc_ci_low": res["auroc"]["ci_low"],
            "auroc_ci_high": res["auroc"]["ci_high"],
            "auroc_p": res["auroc"]["p"],
            "delta_bacc": res["bacc"]["delta"],
            "bacc_ci_low": res["bacc"]["ci_low"],
            "bacc_ci_high": res["bacc"]["ci_high"],
            "bacc_p": res["bacc"]["p"],
        })
        print(
            f"  Bootstrap {arch_name:6s} (WithSpans vs ParaOnly): "
            f"dAUROC={res['auroc']['delta']:+.4f} "
            f"[{res['auroc']['ci_low']:+.4f}, {res['auroc']['ci_high']:+.4f}] (p={res['auroc']['p']:.4f})",
            flush=True,
        )

    return rows, contrasts_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tabular", action="store_true")
    parser.add_argument("--skip-sequence", action="store_true")
    parser.add_argument("--include-cpu-lgbm", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    t0 = time.time()
    try:
        import torch
        has_cuda = bool(torch.cuda.is_available())
    except ImportError:
        has_cuda = False
    print(f"CUDA GPU available: {has_cuda}")

    all_rows: list[dict] = []
    all_contrasts: list[dict] = []

    if not args.skip_tabular:
        r_tab, c_tab = run_tabular_gpu_experiments(
            has_cuda=has_cuda, include_cpu_lgbm=args.include_cpu_lgbm
        )
        all_rows.extend(r_tab)
        all_contrasts.extend(c_tab)

    if not args.skip_sequence:
        r_seq, c_seq = run_sequence_gpu_experiments(max_epochs=args.epochs)
        all_rows.extend(r_seq)
        all_contrasts.extend(c_seq)

    if all_rows:
        out_metrics = RES_DIR / "gpu_experiments_summary.csv"
        pd.DataFrame(all_rows).to_csv(out_metrics, index=False)
        print(f"\nSaved {out_metrics}")
    if all_contrasts:
        out_boot = RES_DIR / "gpu_bootstrap_contrasts.csv"
        pd.DataFrame(all_contrasts).to_csv(out_boot, index=False)
        print(f"Saved {out_boot}")
    print(f"All GPU experiments finished in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
