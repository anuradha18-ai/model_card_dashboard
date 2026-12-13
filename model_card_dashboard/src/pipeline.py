"""End-to-end orchestration: load data -> train -> evaluate."""
from .config import Config
from .data_loader import load_dataset, split_features_target, stratified_split
from .evaluation import evaluate_model
from .models import build_models


def run_pipeline(config: Config = Config()):
    df = load_dataset()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = stratified_split(X, y, config)
    results = [evaluate_model(name, model, X_train, X_test, y_train, y_test, config)
               for name, model in build_models(config).items()]
    return df, y_train, y_test, results
