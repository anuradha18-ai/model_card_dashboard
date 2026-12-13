[README.md](https://github.com/user-attachments/files/36272851/README.md)
# Evaluation Dashboard for Model Cards

Trains two classifiers on a real, highly imbalanced medical dataset and produces an interactive
HTML dashboard (confusion matrices, ROC/PR curves, metric comparison table, cost-vs-threshold
chart) plus an auto-generated model card.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                  # trains, evaluates, writes ./outputs
python -m pytest -q             # optional tests
```
Open `outputs/dashboard.html` in any browser (self-contained, works offline).

## Dataset choice
**Mammography** (OpenML / Woods et al.): 11,183 mammogram segments, 6 numeric features,
**260 positives (2.32%)** - roughly 1 : 42. Predicting "benign" for everything gives ~97.7% accuracy,
so accuracy is meaningless. It mirrors fraud/medical screening, where a missed positive (FN) is much
costlier than a false alarm (FP). The CSV is bundled in `data/` (auto-downloaded if missing).

## Method
| Step | Detail |
|---|---|
| Split | Stratified 75/25, seed 42 |
| Imbalance handling | `class_weight="balanced"` (LR) and `"balanced_subsample"` (RF) - no resampling, so the test set keeps the real distribution |
| Models | Logistic Regression (scaled) and Random Forest (300 trees) |
| Metrics | Precision, Recall, F1, ROC-AUC (+ PR-AUC and an illustrative business cost) |
| Threshold | Default 0.5 **and** an F1-optimal threshold chosen from 5-fold out-of-fold *training* predictions (no test leakage) |

## Results (test set, 65 positives)
| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | Cost* |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.50 | 0.178 | 0.862 | 0.296 | 0.942 | 0.531 | 2,190 |
| Logistic Regression | 0.90 (tuned) | 0.493 | 0.569 | 0.529 | 0.942 | 0.531 | 2,990 |
| Random Forest | 0.50 | 0.759 | 0.631 | 0.689 | 0.971 | 0.740 | 2,465 |
| Random Forest | 0.40 (tuned) | 0.676 | 0.738 | 0.706 | 0.971 | 0.740 | **1,815** |

\*FN x 100 + FP x 5 (illustrative; edit in `src/config.py`).

## Analysis: why Random Forest is preferred
* **Better ranking quality:** ROC-AUC 0.971 vs 0.942 and, more tellingly, PR-AUC 0.740 vs 0.531. The PR
  curve shows the Random Forest keeps high precision as recall rises; Logistic Regression does not.
* **Far fewer false alarms:** at the tuned operating points, RF raises 23 false positives vs 38 for LR while
  catching more positives (48 vs 37). At LR's default 0.5 threshold it flags 258 benign cases to find 56 positives
  (precision 18%) - unworkable if each flag triggers a costly review.
* **Lowest business cost** (1,815 vs 2,190 best for LR) under the assumed 20:1 FN:FP cost ratio.
* **When LR could win:** if misses are almost intolerable (cost ratio far beyond 20:1) and reviewing ~300 flags is
  acceptable, LR at 0.5 gives the highest recall (86%) and the cost chart shows that crossover. LR is also more
  interpretable.
* **Caveats:** only 65 test positives, so differences of a few cases are noisy; confirm with repeated CV and
  real cost figures before deployment.

## Structure
```
main.py              entry point
src/config.py        paths, seeds, cost assumptions
src/data_loader.py   loading + stratified split
src/models.py        classifier definitions
src/evaluation.py    metrics, threshold tuning
src/dashboard.py     Plotly figures + HTML dashboard + analysis text
src/model_card.py    metrics.csv and model_card.md
tests/               pytest checks
outputs/             generated dashboard, metrics, model card
```
## Dashboard screenshots

### Dataset and metrics
![Dataset overview](model_card_dashboard/Screenshots/01_dataset_overview.png)
![Metrics tables](model_card_dashboard/Screenshots/02_metrics_tables.png)

### Curves
![ROC and PR curves](model_card_dashboard/Screenshots/03_roc_pr_curves.png)

### Confusion matrices
![Default threshold](model_card_dashboard/Screenshots/04_confusion_default.png)
![Tuned threshold](model_card_dashboard/Screenshots/05_confusion_tuned.png)

### Comparison and analysis
![Metric bar and cost charts](model_card_dashboard/Screenshots/06_metrics_bar_cost_chart.png)
![Analysis](model_card_dashboard/Screenshots/07_analysis.png)
