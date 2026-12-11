"""Synthetic housing-price regressor for the Flask demo."""

from pathlib import Path

import yaml
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURE_COUNT = 6


def train_model(environment: str = "dev"):
    with (ROOT / "config" / "environments" / f"{environment}.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    x, y = make_regression(
        n_samples=config["samples"],
        n_features=FEATURE_COUNT,
        noise=config["noise"],
        random_state=config["random_seed"],
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=config["test_size"], random_state=config["random_seed"]
    )
    model = make_pipeline(StandardScaler(), Ridge(alpha=config["alpha"]))
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
    }
    return model, metrics
