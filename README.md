# MP151 Bakery Bread Sales (Patna)

SCSE3040 MLOps, Group G217. Forecast daily loaf sales for the Station Road,
Mall Road, and College Gate outlets. The dashboard combines a forecast form
with mean absolute error (MAE), per-outlet error, and feature drift.

## Run the dashboard

From this directory with Python 3.12:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
MP151_DEMO=1 PYTHONPATH=src python -m uvicorn app.main:app
```

Open http://127.0.0.1:8000. API documentation is available at `/docs`.
Demo mode fits a small regression model to simulated data at startup. When a
champion bundle is present, the app loads it and identifies its version. With
neither a bundle nor explicit demo mode, the forecast endpoint returns HTTP 503.
The dashboard still shows historical monitoring figures from
`reports/findings.yaml` until a fresh report is available.

`POST /predict` accepts eight feature fields with strict validation and returns
the estimated number of loaves, model version, and serving mode. `GET /health`
checks the HTTP service and `GET /api/model` reports forecast availability.

## Train and score

Restore the original `train.csv` and `later.csv` into `data/raw/`. Their DVC
pointers are included. A machine with the original DVC cache can restore them
with `dvc checkout`. This checkout has no configured DVC remote. The expected
training file SHA-256 is
`2523d8c4927b59e8fb95833289cdf7e0c5b9b8bdf0eb6bd0a304aa1812c3a52f`.

```sh
pip install -r requirements-dev.txt
export PYTHONPATH=src
python -m mp151.data_quality
python -m mp151.cleaning
python -m mp151.train
```

Training applies the cleaning rules in `params.yaml`, compares four candidates
on a chronological validation split, and tracks the candidate runs in SQLite
at `mlflow.db`. It measures drift using 10 quantile bins and calculates
baseline MAE by outlet. It then fits a candidate on the original training
set plus the first 70% of the date-sorted later data. Both versions are
evaluated on the final 30%. The new model earns the `champion` alias when
its MAE is at most 92% of the baseline error.

A successful run writes `models/model.joblib`,
`reports/drift_report.json`, and `predictions/holdout_predictions.csv`.
Run `python -m mp151.predict_holdout` to rescore the holdout features with
the existing bundle. Restart the serving process with the bundle available
to load the latest champion.

```sh
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
python -m pytest -q
```

The tests run without the DVC files.

## Containers

```sh
docker build -t mp151-api:1.0 .
docker run --rm -p 8000:8000 -e MP151_DEMO=1 mp151-api:1.0
```

To serve the champion, mount the trusted model bundle at
`/service/models/model.joblib` using a read-only bind mount. Mount a generated
report at `/service/reports/drift_report.json` to serve the corresponding
monitoring results.

The Kubernetes manifests launch a two-replica demo. Load the image into the
local cluster before applying them.

```sh
kubectl apply -f k8s/
kubectl rollout status deployment/mp151-api
kubectl port-forward service/mp151-svc 8080:80
```
