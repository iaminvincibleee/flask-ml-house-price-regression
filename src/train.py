"""Train the demo regressor and print holdout metrics."""

import json

from .model import train_model


if __name__ == "__main__":
    _, metrics = train_model()
    print(json.dumps(metrics, indent=2))
