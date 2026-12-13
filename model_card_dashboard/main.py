"""Run the full pipeline and write the dashboard + model card to ./outputs."""
from src.config import OUTPUT_DIR, Config
from src.dashboard import build_dashboard
from src.model_card import save_metrics, save_model_card
from src.pipeline import run_pipeline


def main() -> None:
    config = Config()
    OUTPUT_DIR.mkdir(exist_ok=True)
    df, y_train, y_test, results = run_pipeline(config)
    table = save_metrics(results, OUTPUT_DIR)
    build_dashboard(df, y_train, y_test, results, config, OUTPUT_DIR / "dashboard.html")
    save_model_card(df, results, table, config, OUTPUT_DIR / "model_card.md")
    print(table.drop(columns=["TP", "FP", "FN", "TN"]).round(3).to_string(index=False))
    print(f"\nDashboard: {OUTPUT_DIR / 'dashboard.html'}")


if __name__ == "__main__":
    main()
