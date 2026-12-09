from pathlib import Path

from experiments.forecasting.train_forecast import run


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[2] / "configs" / "etth1_dlinear.json"
    run(config)
