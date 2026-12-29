# Multilingual NLP Text Classifier

An end-to-end Python project that classifies short English and Hindi statements for relevance to data science and machine learning. The workflow covers data validation, model selection, evaluation, saved-model inference and a local HTTP API.

**Scope** — This is an educational demo using 256 synthetic texts in 128 paired scenarios. It has not been validated on real applications and should not be used to rank or reject applicants.

## Results

![Evaluation report showing accuracy, macro F1, confusion matrix and example predictions](images/Small_Model_Output.png)

| Held-out metric | Majority baseline | TF-IDF + logistic regression |
|---|---:|---:|
| Accuracy | 50.0% | 84.6% |
| Macro F1 | 33.3% | 84.6% |

The test split contains 52 texts from 26 paired scenarios. English and Hindi translations stay together during splitting. The small, synthetic sample limits conclusions about real-world performance.

Explore the [executed notebook](Small_Model_Walkthrough.ipynb), [full metrics](artifacts/metrics.json), [test errors](artifacts/test_errors.csv) and [model card](MODEL_CARD.md).

## Run locally

Use Python 3.11–3.13. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m small_model.train
python -m small_model.audit
python -m unittest discover -s tests -v
```

Training prints JSON and writes the model, metrics and split manifest to `artifacts/`. The audit exports incorrectly classified test texts. The included model was trained with scikit-learn 1.6.1. Retrain if loading fails in your environment. Only load trusted joblib files because they can execute code.

## Try a prediction

Start the local API in one terminal.

```bash
python -m small_model.api
```

The terminal displays `Listening on http://127.0.0.1:8000`.

In a second terminal, send a request using PowerShell.

```powershell
$body = @{ text = "I trained a classifier to detect spam." } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $body
```

An example response is shown below.

```json
{
  "label": "relevant",
  "score": 0.683
}
```

The score is an uncalibrated model probability. Send a GET request to `/health` to check the service. The API accepts nonempty text up to 4,000 characters and is intended for local demos.

## Approach

1. Validate labels and text, and group translations and related examples by scenario.
2. Split scenarios into training, validation and test partitions using stratification.
3. Compare word, character and combined TF-IDF features with logistic regression.
4. Select the configuration using validation macro F1 and refit on the development data.
5. Evaluate on the held-out test split, compare with a majority baseline and inspect errors.
6. Save the pipeline and serve predictions through the local API.

The selected configuration uses combined word and character features with C = 0.5. Errors include difficulty with negation and some less common statistical phrases.

## Project files

| Path | Purpose |
|---|---|
| `data/applications.csv` | Synthetic English/Hindi examples and labels |
| `small_model/data.py` | Data validation and grouped splitting |
| `small_model/train.py` | Training, model selection and evaluation |
| `small_model/inference.py` | Load the saved model and predict |
| `small_model/api.py` | Local HTTP endpoints |
| `small_model/audit.py` | Export test errors |
| `artifacts/` | Saved model, metrics, split manifest and errors |
| `tests/test_project.py` | Automated data and API tests |
| `Small_Model_Walkthrough.ipynb` | Executed notebook with results |
| `MODEL_CARD.md` | Intended use and limitations |
| `Dockerfile` | Optional container setup |

## Notebook and Docker

To open the notebook locally, install the notebook dependencies and launch Jupyter from the repository root.

```bash
python -m pip install -r requirements-notebook.txt
python -m notebook
```

To run the API in a container, build the image and start it locally.

```bash
docker build -t small-model .
docker run --rm -p 127.0.0.1:8000:8000 small-model
```

## Limitations and next steps

The examples were authored for this demo and often share sentence patterns. Hindi examples frequently include English technical terms. The data has no independent annotation, and paired language scores are not independent. A useful next step is collecting consented, independently labeled examples and testing on separate sources and time periods.

The local server has no authentication, TLS or rate limiting. A public deployment would require additional security and monitoring.
