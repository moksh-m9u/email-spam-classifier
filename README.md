# Spam Classifier — Reproducible ML Pipeline with DVC

[![Python Version](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DVC](https://img.shields.io/badge/DVC-Data_Version_Control-9CF?logo=dataversioncontrol&logoColor=white)](https://dvc.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![AWS S3](https://img.shields.io/badge/AWS_S3-Remote_Storage-FF9900?logo=amazons3&logoColor=white)](https://aws.amazon.com/s3/)

An end-to-end, fully version-controlled, and reproducible machine learning pipeline designed to classify SMS messages as **spam** or **ham** (legitimate). This project integrates **DVC (Data Version Control)** for data versioning, pipeline orchestration, and S3-based remote storage, along with **DVCLive** for experiment tracking and metric visualization.

---

## Pipeline Architecture (DAG)

The pipeline has five stages. DVC tracks dependencies between them so only stages affected by a change are re-executed.

```
params.yaml
    |
    v
Data Ingestion --> Data Preprocessing --> Feature Engineering --> Model Building --> Model Evaluation
 (data/raw)          (data/interim)         (data/processed)     (models/model.pkl)  (reports/metrics.json)
```

### Pipeline Stages
1. **Data Ingestion** (`src/data_ingestion.py`): Fetches the raw spam dataset from a remote URL, performs a stratified train/test split, and outputs raw CSV files to `data/raw/`.
2. **Data Preprocessing** (`src/data_preprocessing.py`): Cleans the text (lowercasing, tokenization, removing non-alphanumeric tokens, stripping stopwords & punctuation, and applying Snowball Stemming) and encodes labels. Outputs clean text to `data/interim/`.
3. **Feature Engineering** (`src/feature_engineering.py`): Applies TF-IDF vectorization based on configured max features. Outputs numeric vectors to `data/processed/`.
4. **Model Building** (`src/model_building.py`): Trains a Random Forest Classifier using configuration parameters (estimators, random state). Saves the serialized model to `models/model.pkl`.
5. **Model Evaluation** (`src/model_evaluation.py`): Evaluates model performance on the test split, saves evaluation metrics to `reports/metrics.json`, and records experiments via `dvclive`.

---

## Machine Learning & NLP Stack

This pipeline utilizes classical Natural Language Processing (NLP) techniques and ensemble machine learning algorithms:

### 1. Natural Language Processing (NLP) via `NLTK`
Text cleaning and normalization are handled in the preprocessing stage using the **Natural Language Toolkit (NLTK)**:
*   **Tokenization**: Input messages are converted to lowercase and broken down into individual word tokens using `nltk.word_tokenize`.
*   **Stopwords & Punctuation Filtering**: Common English words (e.g., "is", "the", "and") are removed using `nltk.corpus.stopwords` along with standard punctuation characters (`string.punctuation`) to reduce feature noise.
*   **Stemming**: Words are reduced to their root forms (e.g., "running", "runs", "ran" $\rightarrow$ "run") using the `nltk.stem.SnowballStemmer` to normalize language variations.

### 2. Feature Extraction (TF-IDF)
*   **TF-IDF Vectorization**: Cleaned text documents are converted to a numerical representation using Scikit-Learn's `TfidfVectorizer` (Term Frequency-Inverse Document Frequency). This down-weights commonly occurring words across all documents and highlights terms that are highly informative for distinguishing between ham and spam. The maximum vocabulary size is controlled dynamically via `params.yaml` (`max_features`).

### 3. Classification via Random Forest
*   **Random Forest Classifier**: We train a Scikit-Learn `RandomForestClassifier` ensemble model. It fits multiple decision tree classifiers on various sub-samples of the dataset and uses averaging to improve predictive accuracy and control over-fitting.
*   **Hyperparameter Tuning**: Key hyperparameters like the number of trees (`n_estimators`) and seeding (`random_state`) are externalized in `params.yaml` for reproducible configuration and experiment tracking.

---

## Project Structure

```
├── .dvc/                  # DVC configuration files
├── data/
│   ├── raw/               # Staged raw train/test data (DVC-tracked)
│   ├── interim/           # Preprocessed clean text data (DVC-tracked)
│   └── processed/         # TF-IDF vectorized numeric data (DVC-tracked)
├── dvclive/               # DVCLive tracked metrics, parameters, and plots
├── logs/                  # Execution log files for each pipeline stage
├── models/                # Serialized model artifact (DVC-tracked)
├── reports/               # Evaluation metric outputs
├── src/                   # Python source code for pipeline stages
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_building.py
│   └── model_evaluation.py
├── dvc.yaml               # Pipeline definition (stages, deps, outs, params)
├── dvc.lock               # Current locked state of the pipeline
├── params.yaml            # Externalized hyperparameters configuration
└── README.md              # Project documentation
```

---

## Getting Started

### 1. Prerequisites & Setup
Clone this repository and create a Python virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure AWS S3 Remote Storage
The data and model artifacts are tracked by DVC and stored in a secure AWS S3 bucket. Ensure your AWS CLI is configured:
```bash
aws configure
# Provide your AWS Access Key, Secret Key, and Region (ap-southeast-2)
```

Configure your DVC remote storage (if not already initialized):
```bash
dvc remote add -d dvcstore s3://your-bucket-name
```

---

## Managing the ML Lifecycle

### Running the Pipeline
To reproduce the pipeline, execute:
```bash
dvc repro
```
DVC will analyze the pipeline defined in `dvc.yaml`, check the cached hashes in `dvc.lock`, and only run stages whose dependencies or parameters have changed.

### Parameter Customization
All pipeline hyperparameters are centralized in `params.yaml`. Modifying these parameters automatically invalidates the corresponding stages, causing DVC to rerun them on the next execution.

```yaml
data_ingestion:
  test_size: 0.25
feature_engineering:
  max_features: 200
model_building:
  n_estimators: 900
  random_state: 2
```

### Experiment Tracking with DVCLive
To run hyperparameter tuning experiments and track them systematically:
```bash
dvc exp run
```
You can compare different runs and evaluate their metrics using:
```bash
dvc exp show
```

### Push/Pull Artifacts to Remote S3 Storage
To upload your current cached data and models to AWS S3:
```bash
dvc push
```
To pull the versioned artifacts from S3 on a fresh environment:
```bash
dvc pull
```

---

## Current Model Performance

The evaluation results of the Random Forest model on the test dataset are stored in `reports/metrics.json` and logged to `dvclive/metrics.json`:

| Metric | Score |
| :--- | :--- |
| **Accuracy** | `96.80%` |
| **Precision** | `96.00%` |
| **Recall** | `79.56%` |
| **AUC** | `0.9654` |
