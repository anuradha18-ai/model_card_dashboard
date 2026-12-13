"""Writes metrics.csv and a Markdown model card summarising the evaluation."""
import re

import pandas as pd

from .config import Config
from .dashboard import build_analysis


def save_metrics(results, out_dir) -> pd.DataFrame:
    rows = []
    for r in results:
        for label, m, thr in (("default", r.metrics_default, 0.5), ("tuned", r.metrics_tuned, r.threshold)):
            rows.append({"model": r.name, "operating_point": label, "threshold": round(thr, 4), **m})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "metrics.csv", index=False)
    return table


def save_model_card(df, results, table: pd.DataFrame, config: Config, path) -> None:
    n_pos = int(df.iloc[:, -1].sum())
    analysis = "\n\n".join(re.sub(r"<b>(.*?)</b>", r"**\1**", re.sub(r"</?i>", "*", p))
                           for p in build_analysis(results, config))
    shown = table[["model", "operating_point", "threshold", "Precision", "Recall", "F1-score",
                   "ROC-AUC", "PR-AUC", "Business cost"]].round(3)
    cols = list(shown.columns)
    md_table = "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                         ["| " + " | ".join(str(v) for v in row) + " |" for row in shown.values])
    path.write_text(f"""# Model Card: Mammography Calcification Classifier

## Data
Mammography dataset ({len(df):,} rows, 6 numeric features). Positive class: {n_pos} cases ({n_pos / len(df):.2%}).
Stratified {1 - config.test_size:.0%}/{config.test_size:.0%} train/test split, seed {config.random_state}.

## Models
- Logistic Regression (standardised features, `class_weight="balanced"`)
- Random Forest (300 trees, `class_weight="balanced_subsample"`)

## Results (test set)
{md_table}

## Analysis
{analysis}

## Intended use & limitations
Research/teaching demo, not a clinical tool. Few positive test cases -> wide confidence intervals.
Cost ratio ({config.cost_false_negative:g}:{config.cost_false_positive:g}) is illustrative.
""", encoding="utf-8")
