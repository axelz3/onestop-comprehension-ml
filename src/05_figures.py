"""Phase 7a: Generate publication-ready figures (300 DPI PNG + PDF) and formatted tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
VAL_JSON = RES_DIR / "validation_summary.json"
CV_CSV = RES_DIR / "cv_metrics.csv"
BOOT_CSV = RES_DIR / "bootstrap_contrasts.csv"
SHAP_CSV = RES_DIR / "feature_importance_shap_lr.csv"
SHAP_GRP_CSV = RES_DIR / "shap_by_cognitive_group.csv"
SHAP_NPZ = RES_DIR / "oof_shap_arrays.npz"
LOGO_CSV = RES_DIR / "logo_ablation.csv"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

NICE_LABELS = {
    "para_reg_out_full_per_word": "Para: Outgoing regressions / word (B2)",
    "crit_total_skip_rate": "Crit: Never-fixated word rate (C)",
    "crit_vs_noncrit_skip_diff": "Rel: Crit vs. rest skip diff (C_rel)",
    "para_reg_in_rate": "Para: Incoming regression rate (B2)",
    "para_rt_ms": "Para: Total reading time (A)",
    "para_mean_fprt": "Para: Mean first-pass gaze dur. (B1)",
    "crit_dwell_enrichment": "Rel: Crit dwell enrichment (C_rel)",
    "crit_mean_fix_dur": "Crit: Mean fixation duration (C)",
    "crit_vs_noncrit_ffd_diff": "Rel: Crit vs. rest FFD diff (C_rel)",
    "para_mean_go_past": "Para: Mean go-past duration (B2)",
    "crit_mean_fprt": "Crit: Mean first-pass gaze dur. (C)",
    "crit_dwell_per_word": "Crit: Dwell time / word (C)",
    "para_total_skip_rate": "Para: Never-fixated word rate (B1)",
    "para_mean_ffd": "Para: Mean first-fixation dur. (B1)",
    "crit_reg_in_rate": "Crit: Incoming regression rate (C)",
}


def make_fig1(cv_df: pd.DataFrame) -> None:
    """Figure 1: Model x Feature Group comparison (Unseen-Reader 5-fold CV AUROC & BalAcc)."""
    part = cv_df[cv_df["cv_split"] == "participant_5fold"].copy()

    fg_order = [
        ("A_reading_time", "A\nRT (2)"),
        ("A_plus_B1", "A+B1\nEarly (9)"),
        ("A_plus_B2", "A+B2\nLate (9)"),
        ("B_all_paragraph", "B\nPara (16)"),
        ("C_critical_only", "C\nCrit (14)"),
        ("C_critical_plus_rel", "C+rel\n(20)"),
        ("B_plus_C_raw", "B+C\n(30)"),
        ("B_plus_C_full", "B+C+rel\n(36)"),
    ]
    models = [
        ("LogisticRegression", "Logistic Regression", "#1f77b4", "o"),
        ("RandomForest", "Random Forest", "#2ca02c", "s"),
        ("GradientBoosting", "Gradient Boosting", "#d95f02", "^"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=False)
    x = np.arange(len(fg_order))
    offsets = [-0.20, 0.0, 0.20]

    for ax, metric, sd_col, ylabel, title, ylim in [
        (axes[0], "auroc_mean", "auroc_sd", "AUROC (mean ± 1 SD across 5 folds)",
         "A. Unseen-Reader Discrimination (AUROC)", (0.482, 0.582)),
        (axes[1], "bacc_mean", "bacc_sd", "Balanced Accuracy (mean ± 1 SD across 5 folds)",
         "B. Unseen-Reader Balanced Accuracy", (0.482, 0.565)),
    ]:
        ax.axvspan(3.5, len(fg_order) - 0.5, color="#f0f5fa", alpha=0.85, zorder=0)
        ax.axvline(3.5, color="#7f8c8d", linestyle=":", linewidth=1.0, zorder=1)
        ax.axhline(0.50, color="#555555", linestyle="--", linewidth=1.0, label="Majority baseline (0.50)", zorder=1)

        for (m_key, m_label, color, marker), off in zip(models, offsets):
            sub = part[part["model"] == m_key].set_index("feature_group")
            means = [sub.loc[fg, metric] for fg, _ in fg_order]
            sds = [sub.loc[fg, sd_col] for fg, _ in fg_order]
            ax.errorbar(
                x + off, means, yerr=sds,
                fmt=marker, color=color, ecolor=color,
                elinewidth=1.2, capsize=3, markersize=6,
                label=m_label, zorder=3,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in fg_order], fontsize=8.0)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)

        ax.text(1.5, ylim[1] - 0.004, "Paragraph-Level Features", ha="center", va="top",
                fontsize=8.2, color="#444444", style="italic")
        ax.text(5.5, ylim[1] - 0.004, "Question-Relevant (Critical Span)", ha="center", va="top",
                fontsize=8.2, color="#1b4f72", fontweight="bold")

    axes[0].annotate(
        "H3 (B+C vs. B): +0.016 AUROC\n(GB p = 0.019; RF p = 0.046)",
        xy=(6.2, 0.517), xytext=(4.25, 0.486),
        fontsize=7.8, color="#1b4f72",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#1b4f72", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=0.9),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.06, 1, 1])

    for ext in ["png", "pdf"]:
        out = RES_DIR / f"fig1_model_feature_comparison.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_model_feature_comparison.png/.pdf")


def make_fig2(shap_df: pd.DataFrame, shap_grp: pd.DataFrame) -> None:
    """Figure 2: Out-of-fold SHAP Beeswarm (Top 12) + Attribution Share by Cognitive Group."""
    npz = np.load(SHAP_NPZ, allow_pickle=True)
    shap_vals = npz["shap_values"]
    X_imp = npz["X_imp"]
    feat_names = list(npz["feature_names"])

    top_feats = shap_df["feature"].head(12).tolist()
    top_idx = [feat_names.index(f) for f in top_feats]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    rng = np.random.default_rng(42)
    sample_rows = rng.choice(shap_vals.shape[0], size=min(2500, shap_vals.shape[0]), replace=False)
    cmap = plt.get_cmap("coolwarm")

    ax1.axvline(0.0, color="#444444", linestyle="--", linewidth=0.9, zorder=1)
    y_positions = np.arange(len(top_feats))[::-1]

    for row_y, f_idx, f_name in zip(y_positions, top_idx, top_feats):
        sv = shap_vals[sample_rows, f_idx]
        xv = X_imp[sample_rows, f_idx]
        lo, hi = np.percentile(xv, [5, 95])
        if hi - lo < 1e-12:
            norm_x = np.full_like(xv, 0.5)
        else:
            norm_x = np.clip((xv - lo) / (hi - lo), 0.0, 1.0)
        jitter = rng.uniform(-0.24, 0.24, size=len(sv))
        ax1.scatter(
            sv, row_y + jitter, c=norm_x, cmap=cmap,
            s=6, alpha=0.55, edgecolors="none", rasterized=True, zorder=2
        )

    ax1.set_yticks(y_positions)
    ax1.set_yticklabels([NICE_LABELS.get(f, f) for f in top_feats], fontsize=8.3)
    ax1.set_xlabel("SHAP value (log-odds impact on predicting Correct)")
    ax1.set_title("A. Top 12 Features: Importance & Directionality", fontweight="bold", pad=8)
    ax1.grid(axis="x", linestyle=":", alpha=0.5, zorder=0)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax1, fraction=0.032, pad=0.02, aspect=28)
    cbar.set_ticks([0.05, 0.95])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature value", fontsize=8.2)

    grp_order = [
        ("C: Critical Span", "C: Critical Span\n(14 features)", "#1b4f72"),
        ("C_rel: Relative Critical", "C_rel: Relative Critical\n(6 features)", "#5499c7"),
        ("B2: Late Para", "B2: Late Paragraph\n(7 features)", "#d95f02"),
        ("B1: Early/Basic Para", "B1: Early/Basic Para\n(7 features)", "#7570b3"),
        ("A: Reading Time", "A: Reading Time\n(2 features)", "#7f8c8d"),
    ]
    grp_idx = shap_grp.set_index("cognitive_group") if "cognitive_group" in shap_grp.columns else shap_grp
    shares = [grp_idx.loc[k, "share_pct"] for k, _, _ in grp_order]
    labels = [lbl for _, lbl, _ in grp_order]
    colors = [col for _, _, col in grp_order]

    y_b = np.arange(len(grp_order))[::-1]
    bars = ax2.barh(y_b, shares, color=colors, height=0.62, edgecolor="white", zorder=2)
    for bar, val in zip(bars, shares):
        ax2.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
                 va="center", ha="left", fontsize=8.8, fontweight="bold", color="#222222")

    ax2.set_yticks(y_b)
    ax2.set_yticklabels(labels, fontsize=8.4)
    ax2.set_xlabel("Share of Total Mean |SHAP| (%)")
    ax2.set_title("B. Attribution Share by Cognitive Group", fontweight="bold", pad=8)
    ax2.set_xlim(0, 44)
    ax2.grid(axis="x", linestyle=":", alpha=0.5, zorder=0)

    crit_total = shares[0] + shares[1]
    ax2.text(
        0.96, 0.10,
        f"Combined Critical-Span\n(C + C_rel): {crit_total:.1f}%",
        transform=ax2.transAxes, ha="right", va="bottom",
        fontsize=8.4, fontweight="bold", color="#1b4f72",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eef5fb", ec="#1b4f72"),
    )

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        out = RES_DIR / f"fig2_shap_importance_direction.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_shap_importance_direction.png/.pdf")


def make_tables_md(
    val: dict, cv_df: pd.DataFrame, boot_df: pd.DataFrame, shap_df: pd.DataFrame, logo_df: pd.DataFrame
) -> None:
    """Export clean Markdown tables ready to embed into the 4-5 page paper."""
    lines = []
    lines.append("# Paper Tables (Auto-Generated from Saved Results)\n")

    lines.append("## Table 1: Cognitively Grounded Feature Groups\n")
    lines.append("| Group | Cognitive Role | # Features | Key Measurements |")
    lines.append("| :--- | :--- | :---: | :--- |")
    lines.append("| **0: Majority Baseline** | Chance / class-prior reference | 0 | Predicts majority class (correct = 81.19%) |")
    lines.append("| **A: Reading Time** | Global time-on-task | 2 | Total paragraph RT (`PARAGRAPH_RT`), reading speed (words/s) |")
    lines.append("| **B1: Early / Basic Para** | Visual sampling & early lexical access | 7 | Mean fix. duration, fix./word, FFD (mean & SD), FPRT/GD, first-pass skip rate, never-fixated rate |")
    lines.append("| **B2: Late Paragraph** | Syntactic integration & reanalysis | 7 | Rereading word proportion, rereading time & share, incoming/outgoing regression rates, outgoing reg. count/word, go-past duration |")
    lines.append("| **C: Critical Span** | Attention on question-relevant words (`critical_span_indices`) | 14 | Fixated flag, dwell time & dwell/word, fix./word, mean fix. dur., FFD, FPRT, first-pass & total skip rate, rereading prop. & share, reg.-in/out rates, go-past dur. |")
    lines.append("| **C_rel: Relative Critical** | Selective attention to critical span vs. rest of paragraph | 6 | Dwell enrichment, crit-vs-noncrit dwell & fixation ratios, skip diff., rereading diff., FFD diff. |\n")

    lines.append("## Table 2: 5-Fold Participant-Grouped CV Results (Unseen Readers; Mean ± SD)\n")
    part = cv_df[cv_df["cv_split"] == "participant_5fold"].copy()
    fg_show = [
        ("0_majority_baseline", "0: Majority Baseline"),
        ("A_reading_time", "A: Reading Time (2)"),
        ("B1_early_basic", "B1: Early/Basic Only (7)"),
        ("B2_late_reread_reg", "B2: Late Only (7)"),
        ("A_plus_B1", "A + B1 (9) [H2]"),
        ("A_plus_B2", "A + B2 (9) [H1]"),
        ("B_all_paragraph", "B: All Paragraph (16)"),
        ("C_critical_only", "C: Critical Only (14)"),
        ("C_critical_plus_rel", "C + C_rel (20)"),
        ("B_plus_C_raw", "B + C (30) [H3]"),
        ("B_plus_C_full", "B + C + C_rel (36) [H3]"),
    ]
    lines.append("| Feature Group | LR AUROC | LR BalAcc | RF AUROC | RF BalAcc | GB AUROC | GB BalAcc |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for fg_key, fg_lbl in fg_show:
        if fg_key == "0_majority_baseline":
            lines.append(f"| {fg_lbl} | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |")
            continue
        cells = [fg_lbl]
        for m in ["LogisticRegression", "RandomForest", "GradientBoosting"]:
            r = part[(part["feature_group"] == fg_key) & (part["model"] == m)].iloc[0]
            cells.append(f"{r['auroc_mean']:.3f} ± {r['auroc_sd']:.3f}")
            cells.append(f"{r['bacc_mean']:.3f} ± {r['bacc_sd']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## Table 3: Participant-Clustered Bootstrap Hypothesis Contrasts (2,000 Resamples)\n")
    key_contrasts = [
        ("H2_early_vs_RT", "H2: A+B1 vs. A"),
        ("H1_late_vs_RT", "H1: A+B2 vs. A"),
        ("H3_BplusCraw_vs_B", "H3a: B+C vs. B"),
        ("H3_BplusCfull_vs_B", "H3b: B+C+rel vs. B"),
        ("CritOnly_vs_B", "C only vs. B"),
    ]
    lines.append("| Contrast | Model | ΔAUROC [95% CI] | *p* (boot) | ΔBalAcc [95% CI] |")
    lines.append("| :--- | :--- | :---: | :---: | :---: |")
    for c_key, c_lbl in key_contrasts:
        for m in ["LogisticRegression", "RandomForest", "GradientBoosting"]:
            r = boot_df[(boot_df["contrast"] == c_key) & (boot_df["model"] == m)].iloc[0]
            star = "*" if r["auroc_p"] < 0.05 else ""
            lines.append(
                f"| {c_lbl} | {m} | {r['delta_auroc']:+.3f} [{r['auroc_ci_low']:+.3f}, {r['auroc_ci_high']:+.3f}]{star} "
                f"| {r['auroc_p']:.3f} | {r['delta_bacc']:+.3f} [{r['bacc_ci_low']:+.3f}, {r['bacc_ci_high']:+.3f}] |"
            )
    lines.append("")

    lines.append("## Table 4: Secondary Generalization Check — 5-Fold Article-Grouped CV (Unseen Texts)\n")
    art = cv_df[cv_df["cv_split"] == "article_5fold"].copy()
    lines.append("| Feature Group | LR AUROC | RF AUROC | GB AUROC | Best BalAcc |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for fg_key in ["A_reading_time", "B_all_paragraph", "C_critical_only", "B_plus_C_raw", "B_plus_C_full"]:
        sub = art[art["feature_group"] == fg_key]
        vals = {r["model"]: f"{r['auroc_mean']:.3f} ± {r['auroc_sd']:.3f}" for _, r in sub.iterrows()}
        best_ba = sub["bacc_mean"].max()
        lines.append(
            f"| {fg_key} | {vals['LogisticRegression']} | {vals['RandomForest']} | {vals['GradientBoosting']} | {best_ba:.3f} |"
        )
    lines.append("")

    out_md = RES_DIR / "tables_for_paper.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {out_md}")


def main() -> None:
    val = json.loads(VAL_JSON.read_text(encoding="utf-8"))
    cv_df = pd.read_csv(CV_CSV)
    boot_df = pd.read_csv(BOOT_CSV)
    shap_df = pd.read_csv(SHAP_CSV)
    shap_grp = pd.read_csv(SHAP_GRP_CSV)
    logo_df = pd.read_csv(LOGO_CSV)

    make_fig1(cv_df)
    make_fig2(shap_df, shap_grp)
    make_tables_md(val, cv_df, boot_df, shap_df, logo_df)


if __name__ == "__main__":
    main()
