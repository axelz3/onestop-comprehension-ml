# Predicting Reading Comprehension from Eye Movements (OneStop Ordinary Reading)

MSc in IT & Cognition (University of Copenhagen) — Computational Cognitive Science 3 (Type 2 Exam Project).

## Quickstart on a New Machine (NVIDIA GPU)

1. Clone this repository and enter the folder:
   ```powershell
   git clone https://github.com/axelz3/onestop-comprehension-ml.git
   cd onestop-comprehension-ml
   ```
2. Create and activate a Python virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   ```
3. Download the OneStop Ordinary Reading dataset and build all features (word-level + fixation-level):
   ```powershell
   python src/00_download_data.py
   python src/02_features.py
   python src/02b_extra_features.py
   ```
4. Run the GPU experiments (XGBoost, LightGBM, crossed unseen-reader × unseen-article splits, and PyTorch 1D-CNN / BiGRU sequence models):
   ```powershell
   python src/06_gpu_experiments.py
   ```

## Project Structure
- `src/00_download_data.py` — Downloads `ia_Paragraph_ordinary.csv.zip` and `fixations_Paragraph_ordinary.csv.zip` from OSF (`https://osf.io/zn9sq/`).
- `src/01_validate.py` & `src/01b_verify_spans.py` — Validates 180 participants, 9,718 initial-reading trials, and 0-based `critical_span_indices` alignment.
- `src/02_features.py` — Builds `data/processed/trial_features.parquet` (36 cognitively grounded features).
- `src/02b_extra_features.py` — Adds distractor-span, pupil, spillover, saccade, and early-vs-late temporal features (`trial_features_full.parquet`, 62 features).
- `src/03_train_eval.py` — 5-fold participant-grouped CV (Logistic Regression, Random Forest, Gradient Boosting) + bootstrap tests + article-grouped CV.
- `src/04_interpret.py` — Out-of-fold TreeSHAP, standardized LR coefficients, and leave-one-group-out ablations.
- `src/05_figures.py` — Generates publication figures and `results/tables_for_paper.md`.
- `src/06_gpu_experiments.py` — GPU XGBoost, multi-core LightGBM, crossed double-unseen evaluation, and PyTorch 1D-CNN / BiGRU sequence models.
- `report/` — Paper draft (`paper_draft.md`), revised abstract, AI usage log, and AI declaration.
- `results/` — Saved CV metrics, bootstrap contrasts, SHAP results, and figures.
