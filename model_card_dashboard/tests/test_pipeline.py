import numpy as np
import pytest

from src.config import Config
from src.data_loader import load_dataset
from src.evaluation import compute_metrics
from src.pipeline import run_pipeline


@pytest.fixture(scope="module")
def outputs():
    return run_pipeline(Config())


def test_dataset_is_imbalanced():
    df = load_dataset()
    assert df.shape == (11183, 7)
    assert df.iloc[:, -1].mean() < 0.05


def test_compute_metrics_known_values():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    m = compute_metrics(y, p, 0.5, Config())
    assert (m["TP"], m["FP"], m["FN"], m["TN"]) == (1, 1, 1, 1)
    assert m["Precision"] == m["Recall"] == 0.5


def test_pipeline_trains_two_models_with_sane_metrics(outputs):
    _, _, y_test, results = outputs
    assert len(results) >= 2
    for r in results:
        assert r.metrics_default["ROC-AUC"] > 0.8
        assert r.cm_tuned.sum() == len(y_test)
        assert 0 < r.threshold < 1
