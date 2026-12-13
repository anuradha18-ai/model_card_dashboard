# Model Card: Mammography Calcification Classifier

## Data
Mammography dataset (11,183 rows, 6 numeric features). Positive class: 260 cases (2.32%).
Stratified 75%/25% train/test split, seed 42.

## Models
- Logistic Regression (standardised features, `class_weight="balanced"`)
- Random Forest (300 trees, `class_weight="balanced_subsample"`)

## Results (test set)
| model | operating_point | threshold | Precision | Recall | F1-score | ROC-AUC | PR-AUC | Business cost |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | default | 0.5 | 0.178 | 0.862 | 0.296 | 0.942 | 0.531 | 2190.0 |
| Logistic Regression | tuned | 0.899 | 0.493 | 0.569 | 0.529 | 0.942 | 0.531 | 2990.0 |
| Random Forest | default | 0.5 | 0.759 | 0.631 | 0.689 | 0.971 | 0.74 | 2465.0 |
| Random Forest | tuned | 0.403 | 0.676 | 0.738 | 0.706 | 0.971 | 0.74 | 1815.0 |

## Analysis
**Recommended model: Random Forest.** At its tuned threshold (0.40) it reaches F1 0.706 vs 0.529, ROC-AUC 0.971 vs 0.942 and PR-AUC 0.740 vs 0.531, and has the lowest expected cost (1,815 vs 2,190 for the better of Logistic Regression's two operating points).

**Why not rely on ROC-AUC alone?** With only 65 positives among thousands of negatives, ROC-AUC looks flattering for both models because the huge negative class keeps the false-positive *rate* tiny. Precision-recall exposes the real gap: 49% precision for Logistic Regression vs 68% for Random Forest at the tuned thresholds.

**Trade-off to be aware of.** At the default 0.5 threshold Logistic Regression catches 86% of positives (highest recall) but raises 258 false alarms (precision 18%). If a missed positive is far more costly than a false alarm - as assumed here (100:5) - a recall-oriented operating point can be defensible; the cost-vs-threshold chart shows exactly where each model's sweet spot lies.

**Caveats.** The test set contains few positives, so metrics carry sizeable uncertainty; the cost ratio is illustrative and should be replaced with real business figures before deployment.

## Intended use & limitations
Research/teaching demo, not a clinical tool. Few positive test cases -> wide confidence intervals.
Cost ratio (100:5) is illustrative.
