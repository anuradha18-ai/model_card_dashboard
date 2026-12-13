"""Builds a single self-contained HTML dashboard (Plotly) from model results."""
import html
from datetime import date

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import Config
from .evaluation import ModelResult

COLORS = ["#2a6fdb", "#e8743b", "#2e9e6b", "#8a5cd0"]
METRIC_COLS = ["Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC", "Business cost"]
LOWER_IS_BETTER = {"Business cost"}


def _style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=50, r=20, t=80, b=50),
                      template="plotly_white", font=dict(family="Inter, Arial, sans-serif"),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def roc_figure(results, y_test) -> go.Figure:
    fig = go.Figure()
    for r, c in zip(results, COLORS):
        fig.add_scatter(x=r.fpr, y=r.tpr, mode="lines", line=dict(color=c, width=3),
                        name=f"{r.name} (AUC={r.metrics_default['ROC-AUC']:.3f})")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"),
                    name="Chance")
    fig.update_layout(title="ROC curves", xaxis_title="False positive rate",
                      yaxis_title="True positive rate")
    return _style(fig, 420)


def pr_figure(results, y_test) -> go.Figure:
    fig = go.Figure()
    for r, c in zip(results, COLORS):
        fig.add_scatter(x=r.rec_curve, y=r.prec_curve, mode="lines", line=dict(color=c, width=3),
                        name=f"{r.name} (AP={r.metrics_default['PR-AUC']:.3f})")
    base = float(np.mean(y_test))
    fig.add_hline(y=base, line_dash="dash", line_color="grey",
                  annotation_text=f"No-skill baseline = {base:.3f}")
    fig.update_layout(title="Precision-Recall curves (more informative under imbalance)",
                      xaxis_title="Recall", yaxis_title="Precision")
    return _style(fig, 420)


def confusion_figure(results, which: str) -> go.Figure:
    """Row-normalised heatmaps annotated with raw counts, one panel per model."""
    titles = [f"{r.name} (threshold={r.threshold if which == 'tuned' else 0.5:.2f})"
              for r in results]
    fig = make_subplots(rows=1, cols=len(results), subplot_titles=titles, horizontal_spacing=0.12)
    labels = ["Benign (0)", "Positive (1)"]
    for i, r in enumerate(results, start=1):
        cm = r.cm_tuned if which == "tuned" else r.cm_default
        norm = cm / cm.sum(axis=1, keepdims=True)
        text = [[f"{cm[a][b]:,}<br>({norm[a][b]:.1%})" for b in range(2)] for a in range(2)]
        fig.add_trace(go.Heatmap(z=norm, x=labels, y=labels, text=text, texttemplate="%{text}",
                                 colorscale="Blues", zmin=0, zmax=1, showscale=False,
                                 hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{text}<extra></extra>"),
                      row=1, col=i)
        fig.update_xaxes(title_text="Predicted", row=1, col=i)
        fig.update_yaxes(title_text="Actual" if i == 1 else "", autorange="reversed", row=1, col=i)
    fig.update_layout(title=f"Confusion matrices - {'tuned' if which == 'tuned' else 'default 0.5'} threshold "
                            "(colour = share of each actual class)")
    return _style(fig, 420)


def threshold_figure(results, y_test, config: Config) -> go.Figure:
    """Expected business cost across all thresholds - lets a stakeholder see the trade-off."""
    y = np.asarray(y_test)
    grid = np.linspace(0.01, 0.99, 99)
    fig = go.Figure()
    for r, c in zip(results, COLORS):
        pred = r.y_proba[None, :] >= grid[:, None]
        fn = ((~pred) & (y == 1)).sum(axis=1)
        fp = (pred & (y == 0)).sum(axis=1)
        cost = fn * config.cost_false_negative + fp * config.cost_false_positive
        fig.add_scatter(x=grid, y=cost, mode="lines", name=r.name, line=dict(color=c, width=3))
    fig.update_layout(title=f"Business cost vs. decision threshold "
                            f"(FN = {config.cost_false_negative:g}, FP = {config.cost_false_positive:g})",
                      xaxis_title="Decision threshold", yaxis_title="Total cost on test set")
    return _style(fig, 420)


def metrics_bar_figure(results) -> go.Figure:
    names = ["Precision", "Recall", "F1-score", "ROC-AUC"]
    fig = go.Figure()
    for r, c in zip(results, COLORS):
        fig.add_bar(x=names, y=[r.metrics_tuned[m] for m in names], name=r.name,
                    marker_color=c, text=[f"{r.metrics_tuned[m]:.2f}" for m in names])
    fig.update_layout(title="Metric comparison (tuned threshold)", barmode="group",
                      yaxis=dict(range=[0, 1.05]))
    return _style(fig, 420)


def metrics_table_html(results, key: str, caption: str) -> str:
    """HTML table; the best value in each column is highlighted."""
    rows = [{**getattr(r, key), "Model": r.name} for r in results]
    best = {}
    for col in METRIC_COLS:
        vals = [row[col] for row in rows]
        best[col] = min(vals) if col in LOWER_IS_BETTER else max(vals)
    head = "".join(f"<th>{c}</th>" for c in ["Model"] + METRIC_COLS + ["TP", "FP", "FN", "TN"])
    body = ""
    for row in rows:
        cells = f"<td class='model'>{html.escape(row['Model'])}</td>"
        for col in METRIC_COLS:
            v = row[col]
            txt = f"{v:,.0f}" if col == "Business cost" else f"{v:.3f}"
            cls = " class='best'" if v == best[col] else ""
            cells += f"<td{cls}>{txt}</td>"
        cells += "".join(f"<td>{row[k]:,}</td>" for k in ["TP", "FP", "FN", "TN"])
        body += f"<tr>{cells}</tr>"
    return (f"<table><caption>{caption}</caption><thead><tr>{head}</tr></thead>"
            f"<tbody>{body}</tbody></table>")


def build_analysis(results, config: Config) -> list[str]:
    """Data-driven narrative so the text always matches the numbers shown."""
    by_cost = min(results, key=lambda r: min(r.metrics_default["Business cost"], r.metrics_tuned["Business cost"]))
    other = next(r for r in results if r is not by_cost)
    w, o = by_cost.metrics_tuned, other.metrics_tuned
    best_cost = lambda r: min(r.metrics_default["Business cost"], r.metrics_tuned["Business cost"])
    lr_default = next((r for r in results if r.name == "Logistic Regression"), None)
    paras = [
        f"<b>Recommended model: {html.escape(by_cost.name)}.</b> At its tuned threshold "
        f"({by_cost.threshold:.2f}) it reaches F1 {w['F1-score']:.3f} vs {o['F1-score']:.3f}, "
        f"ROC-AUC {w['ROC-AUC']:.3f} vs {o['ROC-AUC']:.3f} and PR-AUC {w['PR-AUC']:.3f} vs "
        f"{o['PR-AUC']:.3f}, and has the lowest expected cost ({best_cost(by_cost):,.0f} vs "
        f"{best_cost(other):,.0f} for the better of {html.escape(other.name)}'s two operating points).",
        f"<b>Why not rely on ROC-AUC alone?</b> With only {w['TP'] + w['FN']} positives among "
        f"thousands of negatives, ROC-AUC looks flattering for both models because the huge "
        f"negative class keeps the false-positive <i>rate</i> tiny. Precision-recall exposes the real "
        f"gap: {o['Precision']:.0%} precision for {html.escape(other.name)} vs {w['Precision']:.0%} for "
        f"{html.escape(by_cost.name)} at the tuned thresholds.",
    ]
    if lr_default is not None:
        d = lr_default.metrics_default
        paras.append(
            f"<b>Trade-off to be aware of.</b> At the default 0.5 threshold Logistic Regression "
            f"catches {d['Recall']:.0%} of positives (highest recall) but raises {d['FP']:,} false "
            f"alarms (precision {d['Precision']:.0%}). If a missed positive is far more costly "
            f"than a false alarm - as assumed here ({config.cost_false_negative:g}:{config.cost_false_positive:g}) "
            f"- a recall-oriented operating point can be defensible; the cost-vs-threshold chart "
            f"shows exactly where each model's sweet spot lies.")
    paras.append("<b>Caveats.</b> The test set contains few positives, so metrics carry sizeable "
                 "uncertainty; the cost ratio is illustrative and should be replaced with real "
                 "business figures before deployment.")
    return paras


def build_dashboard(df, y_train, y_test, results, config: Config, path) -> None:
    n_pos = int(df.iloc[:, -1].sum())
    cards = [("Samples", f"{len(df):,}"), ("Positive class", f"{n_pos:,} ({n_pos / len(df):.2%})"),
             ("Imbalance ratio", f"1 : {(len(df) - n_pos) / n_pos:.0f}"),
             ("Train / test", f"{len(y_train):,} / {len(y_test):,}")]
    cards_html = "".join(f"<div class='card'><span>{k}</span><b>{v}</b></div>" for k, v in cards)

    figs = [roc_figure(results, y_test), pr_figure(results, y_test),
            confusion_figure(results, "default"), confusion_figure(results, "tuned"),
            metrics_bar_figure(results), threshold_figure(results, y_test, config)]
    divs = [f.to_html(full_html=False, include_plotlyjs=(i == 0), config={"displaylogo": False, "responsive": True})
            for i, f in enumerate(figs)]
    analysis = "".join(f"<p>{p}</p>" for p in build_analysis(results, config))

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model Evaluation Dashboard</title>
<style>
:root{{--bg:#f5f7fa;--fg:#1c2430;--card:#fff;--line:#dfe5ec;--accent:#2a6fdb;--best:#dff5e8}}
@media (prefers-color-scheme:dark){{:root{{--bg:#12161c;--fg:#e6ebf2;--card:#1b222b;--line:#2b3542;--best:#1f4a35}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font-family:Inter,Arial,sans-serif;line-height:1.55}}
header{{padding:28px 5vw 8px}}h1{{margin:0 0 4px;font-size:1.7rem}}header p{{margin:0;opacity:.75}}
main{{padding:12px 5vw 40px;display:grid;gap:20px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;overflow-x:auto}}
h2{{margin:0 0 10px;font-size:1.1rem}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}}
.card{{border:1px solid var(--line);border-radius:10px;padding:12px 14px}}.card span{{display:block;font-size:.8rem;opacity:.7}}.card b{{font-size:1.25rem}}
.grid2>section{{min-width:0;overflow:hidden}}.js-plotly-plot,.plotly-graph-div{{width:100%!important}}
.grid2{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}}@media (max-width:900px){{.grid2{{grid-template-columns:minmax(0,1fr)}}}}
table{{border-collapse:collapse;width:100%;margin-bottom:18px;font-size:.92rem}}caption{{text-align:left;font-weight:600;padding:6px 0}}
th,td{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}th:first-child,td.model{{text-align:left;font-weight:600}}
td.best{{background:var(--best);font-weight:700}}
.note{{font-size:.82rem;opacity:.7}}
</style></head><body>
<header><h1>Model Evaluation Dashboard</h1>
<p>Mammography micro-calcification detection &middot; generated {date.today():%d %b %Y}</p></header>
<main>
<section><h2>Dataset</h2><div class="cards">{cards_html}</div>
<p class="note">Why this dataset: only ~2.3% of cases are positive, so a model that always predicts "benign" scores ~97.7% accuracy while detecting nothing - accuracy is useless here, which is exactly why precision, recall, F1 and ROC/PR-AUC are reported instead.</p></section>
<section><h2>Metrics comparison</h2>
{metrics_table_html(results, 'metrics_default', 'Default threshold = 0.50')}
{metrics_table_html(results, 'metrics_tuned', 'Tuned threshold (F1-optimal on out-of-fold training predictions)')}
<p class="note">Green = best in column. ROC-AUC / PR-AUC do not depend on the threshold. Business cost = FN&times;{config.cost_false_negative:g} + FP&times;{config.cost_false_positive:g} (lower is better).</p></section>
<div class="grid2"><section>{divs[0]}</section><section>{divs[1]}</section></div>
<section>{divs[2]}</section>
<section>{divs[3]}</section>
<div class="grid2"><section>{divs[4]}</section><section>{divs[5]}</section></div>
<section><h2>Analysis: which model should we prefer?</h2>{analysis}</section>
</main>
<script>window.addEventListener('load',()=>setTimeout(()=>document.querySelectorAll('.plotly-graph-div').forEach(d=>Plotly.Plots.resize(d)),100));</script></body></html>"""
    path.write_text(page, encoding="utf-8")
