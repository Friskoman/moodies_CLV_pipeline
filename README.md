# moodies_CLV_pipeline

Customer Lifetime Value (CLV) prediction & segmentation for Moodies Undies.
The repo is split into **two self-contained folders** so it is obvious what runs where.

```
moodies_CLV_pipeline/
├── cloud/     ← deploys to Google Cloud Run. Self-contained Docker build context.
│   ├── pipeline/    monthly ETL + CLV inference entry point (pipeline.py)
│   ├── channel/     per-channel CLV forecast
│   ├── dashboard/   BigQuery build step that feeds the dashboard tables
│   └── shared/      leaf library (copy)
└── local/     ← runs on your machine only.
    ├── research/    trains the models → exports .pkl bundles
    ├── dashboard/   full Streamlit UI + the build step
    ├── scripts/     export_inference_bundles.py → uploads bundles to GCS
    ├── tests/       pytest suite for the local modules
    ├── models/      trained .pkl model bundles
    └── shared/      leaf library (copy — identical to cloud/shared)
```

## How it works

**local trains, cloud infers.** `research/` fits BG/NBD + Random Forest + XGBoost on the
history and writes pickled bundles. `scripts/export_inference_bundles.py` uploads them to GCS.
The Cloud Run `pipeline/` downloads those bundles and scores fresh data every run, writing all
results to BigQuery (`moodies-475114.Moodies`). The Streamlit dashboard reads those tables.

`shared/` is a small leaf library (paths, BigQuery access, channel identity, RFM helpers) used
by both sides. It is **duplicated** into each folder so `cloud/` is a drop-in Docker build
context — the Dockerfile just copies the folders next to it.

## Run the cloud pipeline (container)

```powershell
cd cloud
docker build -f Dockerfile -t moodies-pipeline .
```

Deployed via Google Cloud Workflows (`workflow.yaml`) on a 1 CPU / 1 GB Cloud Run job.

## Work locally

```powershell
cd local
pip install -r requirements.txt
python -m pytest tests/ -q                            # run the suite
python -m streamlit run dashboard/streamlit_app.py    # view the dashboard
```

> **Data:** the cloud pipeline is BigQuery-native (it reads and writes
> `moodies-475114.Moodies` directly). Local research and the dashboard currently use a
> **parquet cache** under `data/temp_data/` (gitignored — never committed), built from
> BigQuery/Shopify. Credentials live under `data/API_keys/` (also gitignored).
