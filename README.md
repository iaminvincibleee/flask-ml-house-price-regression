# House Price Regression API

A runnable classical-ML regression example with a Flask prediction API, a scikit-learn pipeline, synthetic housing features, input validation, tests, and Docker support. No external data or API key is needed.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python -m src.train
flask --app src.app run --debug
pytest -q
```

`GET /health` checks service availability, `GET /metrics` reports holdout MAE/RMSE, and `POST /predict` accepts six numeric features. See `examples/request.json`.

## Docker

```bash
docker build -t house-price-api .
docker run --rm -p 8000:8000 house-price-api
```

Choose settings with `APP_ENV=dev|sit|uat|prod`; environment YAML files contain no secrets. GitHub Actions runs tests on pushes and pull requests and on alternate days through 10 Dec 2027; scheduled runs validate code only and do not generate commits or PRs.

## Disclosure

This demo is AI-assisted and intended for educational portfolio use. Replace the synthetic generator only with properly licensed, documented data and evaluate for local market bias before any real-world use. Outputs are not appraisals, financial guidance, or real property valuations.
