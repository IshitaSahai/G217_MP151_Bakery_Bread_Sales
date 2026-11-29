# MP151 Bakery Bread Sales (Patna)

SCSE3040 MLOps, Group G217. Forecast daily loaf sales for the Station Road,
Mall Road, and College Gate outlets. The dashboard combines a forecast form
with mean absolute error (MAE), per-outlet error, and feature drift.

| Group | Problem | Faculty |
| --- | --- | --- |
| `G217` | `MP151` | Dr. Upasna Joshi (Batch 12) |

| Member | Enrolment number |
| --- | --- |
| Avni Saini | `S24CSEU1037` |
| Daksh Kumar | `S24CSEU1048` |
| Ishita Sahai | `S24CSEU1050` |
| Parth Gaur | `S24CSEU1085` |

[Group G217 viva guide (PDF)](output/pdf/MP151-Breadline-Viva-Guide.pdf)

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
the estimated number of loaves, model version, and serving mode. Each forecast
writes one JSON log line to stdout with the inputs, estimate, model version,
and latency. `GET /health`
checks the HTTP service and `GET /api/model` reports forecast availability.

## What-if comparison

Run a forecast, open **Scenarios**, and change any of the eight inputs.
**Compare forecast** shows the baseline, the scenario, and their difference
in whole loaves. Both estimates use the same prediction API. The main
forecast stays available for translation and planning tips.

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

Training applies the cleaning rules in `params.yaml`, compares five candidates
on a chronological validation split, and tracks the candidate runs in SQLite
at `mlflow.db`. It measures drift using 10 quantile bins and calculates
baseline MAE by outlet. It then fits a candidate on the original training
set plus the first 70% of the date-sorted later data. Both versions are
evaluated on the final 30%. The new model earns the `champion` alias when
its MAE is at most 92% of the baseline error.

The drift and per-outlet error checks live in `src/mp151/monitoring.py`,
and the retrain-and-promote step lives in `src/mp151/retrain.py`, so each
can be tested without MLflow or the raw data.

A successful run writes `models/model.joblib`,
`reports/drift_report.json`, and `predictions/holdout_predictions.csv`.
The checked-in MLflow database records the five candidate runs and both
registered models. Repeating training adds new runs and registry versions.
To reproduce the submitted predictions,
run `python -m mp151.predict_holdout`. It resolves the database's `champion`
alias and writes one prediction per holdout ID in input order. Both registered
models are included under `models/registry/`. FastAPI uses `models/model.joblib`,
which also supports standalone scoring when the database is absent.
Restart the serving process with the bundle available
to load the latest champion.

```sh
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
python -m pytest -q
```

The tests run without the DVC files.

## Run the tests on Windows

Open PowerShell in the repository root. For a fresh checkout, create a Python
3.12 environment and install the development dependencies. If Python 3.12 is
on your PATH as `python`, you can use `python -m venv .venv` for the first
command. If `.venv` is already set up, start at `pip check`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

If pytest reports `WinError 5` while writing `.pytest_cache\v\cache\nodeids`,
the test summary still tells you whether the tests passed. This can happen
when another Windows account created the cache. To keep caching enabled, give
pytest a writable cache inside your virtual environment and rerun the suite.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -o cache_dir=.venv/pytest-cache
```

Before training on restored data, compare the `Hash` for each CSV with the
`md5` in its matching DVC pointer. PowerShell displays the hashes in uppercase.

```powershell
Get-FileHash -Algorithm MD5 -LiteralPath data/raw/train.csv, data/raw/later.csv | Format-List Path, Hash
Select-String -Pattern 'md5:' -LiteralPath data/raw/train.csv.dvc, data/raw/later.csv.dvc
```

## Containers

```sh
docker build -t mp151-api:1.0 .
docker run --rm -p 8000:8000 -e MP151_DEMO=1 mp151-api:1.0
```

Every push to `main` that passes the tests also publishes the image to the
GitHub Container Registry as `ghcr.io/ishitasahai/mp151-api` with the tags
`1.0`, `latest`, and `sha-<commit>`. It is listed under **Packages** on the
repository page.

```sh
docker pull ghcr.io/ishitasahai/mp151-api:1.0
```

To serve the champion, mount the trusted model bundle at
`/service/models/model.joblib` using a read-only bind mount. Mount a generated
report at `/service/reports/drift_report.json` to serve the corresponding
monitoring results.

The Kubernetes manifests launch a two-replica demo. Load the image into the
local cluster before applying them. A pod receives traffic only once `/ready`
confirms a forecast model is loaded; `/health` keeps the liveness check.

```sh
kubectl apply -f k8s/
kubectl rollout status deployment/mp151-api
kubectl port-forward service/mp151-svc 8080:80
```

## Indian-language forecasts

Set `SARVAM_API_KEY` in the app's environment using a key from your Sarvam
account. For Docker Compose, export the variable or put it in the local
`.env` file. Run a forecast, then choose Hindi, Bengali, Marathi, Tamil,
or Telugu for a translated summary or spoken audio. The model supplies
the sales estimate. Sarvam receives the generated summary on demand.

[Sarvam translation documentation](https://docs.sarvam.ai/api-reference/text/translate-text)
and [Sarvam speech documentation](https://docs.sarvam.ai/api-reference/text-to-speech/convert)

## Netdata server monitoring

```sh
docker compose up -d --build
```

Open Breadline at http://127.0.0.1:8000 and Netdata at
http://127.0.0.1:19999. The **Server monitoring** section in Breadline also
links to the local Netdata dashboard. The local agent needs no Cloud account. Open the **Metrics** view and search
for `breadline`, or open **Alerts** for current state and history.

| What to watch | Where it comes from |
| --- | --- |
| VM CPU, load, memory, disk and container resource usage | Netdata host and cgroup collectors |
| Breadline process CPU, RAM and file descriptors | Python process metrics inside the app container |
| Availability and response time | Netdata checks `/health` and validates its response body |
| Model readiness | Netdata checks `/ready`, which requires a loaded champion or demo model |
| HTTP volume, status classes, latency distributions and in-flight requests | Breadline application metrics |
| Completed forecasts, inference latency, active model, PSI and MAE | Forecast service and its loaded model report |
| AI configuration, requests, latency, rate limits and provider fallback | Sarvam, Groq and Gemini clients |

Compose enables the app's `/metrics` endpoint and Netdata scrapes it every
five seconds. For a direct single-process app run, set `MP151_METRICS=1`
to expose it. Both Compose ports bind to loopback. Set `APP_PORT` or
`NETDATA_PORT` to choose different ports. On Docker Desktop, host metrics
reflect the Docker Linux VM. The `netdata-lib` and `netdata-cache` volumes
keep chart and alert history across restarts. Netdata’s anomaly detection
learns from collected time-series history once enough samples accumulate.

Breadline has local warning and critical thresholds for API availability,
model readiness, health-check latency, HTTP 5xx rates, AI rate limits and
provider fallback. The feature-drift alert activates when a generated
training report is loaded. The bundled historical PSI and MAE appear with
the `supplied` source label. Thresholds are defined in
`monitoring/netdata/breadline-health.conf`.

[Netdata official website](https://www.netdata.cloud/) ·
[Netdata Docker documentation](https://learn.netdata.cloud/docs/netdata-agent/installation/docker)

## Production planning tips

Set `GROQ_API_KEY`, `GEMINI_API_KEY`, or both in the app environment or
local Compose `.env` file. After running a forecast, select **Get planning
tips** for suggestions on staging batches and reviewing orders. The app
sends the outlet, day type, and estimated loaf count on demand and
displays which provider returned the suggestions.

Groq's GPT-OSS 20B runs first when configured. Gemini 3.5 Flash-Lite is tried
if Groq is unavailable, reaches a limit, or returns an invalid note.
Both models have free-tier allowances subject to account quotas.

[Groq rate limits](https://console.groq.com/docs/rate-limits) ·
[Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing)
