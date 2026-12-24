# E-commerce purchase intent model

Predicts whether a browsing session will end in a purchase. It has a scikit-learn training pipeline and a FastAPI service that answers one session at a time.

On the held-out test set (1,850 sessions) the model finds **199 of 286 buyers**, with 109 false alarms.

| Metric | Test set |
| :--- | ---: |
| ROC AUC | 0.929 |
| F1 | 0.670 |
| Recall | 0.696 |
| Precision | 0.646 |
| Accuracy | 0.894 |

Accuracy says little here. Only 15.5% of the sessions end in a purchase, so a model that always answers "no purchase" already scores 84.5%. That is why the search optimizes F1.

> **Known issue:** the trained model in this repository is the one measured above, but `artifacts/model_config.json` holds a wrong threshold (0.10) that a test run wrote. With that value the API raises 374 false alarms on the same test set. Until the [open fix](https://github.com/odjaramillo/ecommerce-ai-model/pulls) is merged, set `"threshold": 0.36` in that file.

## Decisions

- **The threshold is 0.36, not 0.5.** It was chosen on the validation set to get the best F1. With it, the model finds 199 buyers in the test set. With 0.5 it finds 150.
- **No synthetic data.** SMOTE raised precision by 2.6 points and lowered recall by 2.4, with almost the same ROC AUC. `class_weight='balanced'` handles the imbalance with less machinery.
- **One pipeline for training and serving.** Imputation, scaling and encoding live inside a single `sklearn.Pipeline`, fitted on training data only. The API loads that same object.
- **The test set is used once.** The split is 70/15/15 and stratified. The 20 configurations are compared on validation, and the winner is refitted on training plus validation before the final measurement.

[`EXPERIMENTOS.md`](EXPERIMENTOS.md) compares the final model with Optuna, SMOTE and XGBoost (in Spanish).

## Data

12,330 sessions with 17 features: pages visited and time spent by page type, bounce and exit rates, page value, month, visitor type and similar. The target is `Revenue`, true when the session ended in a purchase.

## Run it

Tested with Python 3.12 and scikit-learn 1.8. The trained model is stored with [Git LFS](https://git-lfs.com), so install Git LFS before you clone, or train the model yourself with the third command.

```bash
git clone https://github.com/odjaramillo/ecommerce-ai-model.git
cd ecommerce-ai-model && pip install -r requirements.txt
python src/train.py                               # optional: writes artifacts/
uvicorn src.api:app --port 7860                   # docs at http://localhost:7860/docs
```

| Endpoint | What it does |
| :--- | :--- |
| `GET /health` | Service status |
| `POST /api/predict_intent` | Probability, class (`compra` or `no_compra`) and a short message in Spanish for one session |

`postman_collection.json` has example requests. `pytest tests/` runs the tests, and the `Dockerfile` serves the API on port 7860.

## Layout

```text
src/pipeline.py             load, preprocess, split
src/train.py                search, threshold, final model
src/api.py                  FastAPI service
src/train_*.py              the other experiments
artifacts/                  trained model and its threshold
```

University project, 2026. The Spanish documentation, [`README.es.md`](README.es.md), has more detail on each step (*Pipeline de Data Science*) and on the results (*Métricas Finales*).
