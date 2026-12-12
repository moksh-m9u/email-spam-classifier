# SMS Spam Classifier: Reproducible ML Pipeline with DVC

A spam/ham text classifier built as a **reproducible, versioned ML pipeline**. Data, features and the trained model are tracked with DVC and stored in an S3 remote, every stage is driven by `params.yaml`, and the final model is served through a FastAPI service.

The model is trained on the public SMS spam dataset, so it classifies short text messages. It has not been evaluated on long-form email.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-pipeline-9CF?logo=dataversioncontrol&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![AWS S3](https://img.shields.io/badge/DVC_remote-AWS_S3-FF9900?logo=amazons3&logoColor=white)

## Results

Evaluated on a held-out 20% test split (`random_state=42`), decision threshold 0.5. Source of truth: [`dvclive/metrics.json`](dvclive/metrics.json).

| Metric | Score |
| :--- | :--- |
| Accuracy | 97.25% |
| Precision | 98.35% |
| Recall | 80.95% |
| ROC AUC | 0.970 |

**How to read this:** when the model says spam it is almost always right (98% precision), but it misses roughly one spam message in five (81% recall). That is the trade-off of the default 0.5 threshold. Lowering the threshold would catch more spam at the cost of more false alarms. The API reports the threshold it used with every response so this stays visible.

## Pipeline

Five DVC stages. DVC hashes each stage's dependencies, parameters and outputs, so only stages affected by a change re-run.

```
params.yaml
   │
   ▼
data_ingestion → data_preprocessing → feature_engineering → model_building → model_evaluation
 (data/raw)       (data/interim)        (data/processed,      (models/model.pkl)  (reports/metrics.json,
                                         models/vectorizer.pkl)                    dvclive/)
```

| Stage | What it does |
| :--- | :--- |
| `data_ingestion` | Downloads the raw dataset and splits it into train and test (`test_size` from params, `random_state=42`). |
| `data_preprocessing` | Lowercases, tokenizes (NLTK), drops stopwords and punctuation, applies Snowball stemming, encodes labels. |
| `feature_engineering` | Fits a TF-IDF vectorizer on the training text only (`max_features` from params) and saves it for serving. |
| `model_building` | Trains a `RandomForestClassifier` (`n_estimators`, `random_state` from params). |
| `model_evaluation` | Scores the test split, writes `reports/metrics.json` and logs metrics and params with DVCLive. |

Current parameters (`params.yaml`):

```yaml
data_ingestion:
  test_size: 0.2
feature_engineering:
  max_features: 200
model_building:
  n_estimators: 950
  random_state: 42
```

## What DVC does here

- **Data and model versioning.** `data/`, `models/` and `reports/` are not in git. DVC stores their hashes in `dvc.lock` and the files in the S3 remote, so any git commit maps to an exact data and model version.
- **Reproducibility.** `dvc repro` rebuilds the whole pipeline from `dvc.yaml` and `params.yaml`.
- **Experiment tracking.** DVCLive records metrics and params per run, so changing a parameter and comparing runs is one command each.

## API

The trained model and vectorizer are served with FastAPI (`api/main.py`). Both are loaded once at startup.

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | GET | Welcome message |
| `/health` | GET | Status and model version |
| `/predict` | POST | Classify one message |
| `/predict/batch` | POST | Classify a list of messages |
| `/docs` | GET | Interactive Swagger UI |

Single prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "URGENT! You have won a free prize. Click here to claim."}'
```

```json
{
  "prediction": 1,
  "label": "spam",
  "confidence": 0.93,
  "threshold_used": 0.5
}
```

`confidence` is the probability of the predicted class. The value above is illustrative. Batch requests take a JSON list of `{"text": ...}` objects and return a `results` list in the same order.

## Run it

Requires Python 3.11 and access to the S3 remote (`s3://dvc-s3-project-bymoksh`). If you don't have access, run `dvc repro` instead of `dvc pull` to rebuild the model locally from the public dataset.

```bash
git clone https://github.com/moksh-m9u/email-spam-classifier.git
cd email-spam-classifier
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"

# Option A: fetch the trained model from the S3 remote (needs AWS credentials)
dvc pull

# Option B: rebuild everything from scratch
dvc repro

# Start the API
uvicorn api.main:app --reload
```

Then open http://localhost:8000/docs.

Experiments: edit `params.yaml`, then run `dvc exp run` and `dvc exp show` to compare.

## Project structure

```
├── api/
│   ├── main.py              # FastAPI app: /predict, /predict/batch, /health
│   └── schema/user_input.py # Request schema
├── src/                     # One script per pipeline stage
├── dvc.yaml                 # Pipeline definition
├── dvc.lock                 # Locked hashes of the last run
├── params.yaml              # Hyperparameters
├── dvclive/                 # Tracked metrics, params and plots
├── experiments/             # Exploration notebooks
├── render.yaml              # Render deployment config
└── requirements.txt
```

## Limitations

- **Short messages only.** Trained on SMS text. Email, with headers, HTML and long bodies, is out of distribution.
- **Recall is about 81%** at the default threshold. Spam that uses wording unlike the training data can slip through.
- **One fixed threshold.** The 0.5 cutoff is not tuned to a target recall or precision.
- **Small TF-IDF vocabulary.** `max_features=200` keeps the model small but limits what it can learn.
- **No drift monitoring or retraining trigger.** Retraining is a manual `dvc repro`.
- **Single split, no cross-validation.** Reported metrics come from one 20% test split.

## Data and attribution

The dataset is the public SMS spam collection, downloaded by `data_ingestion.py` from a public GitHub copy. The pipeline layout follows a common DVC tutorial structure. The S3 remote, the FastAPI service with batch endpoint, and the deployment configuration are this project's additions.
