from pathlib import Path
import json
import time

import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder, StandardScaler
)
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss
)

ROOT = Path.cwd()
OUTPUT = ROOT / "outputs/lab04"
MODELS = ROOT / "models"

OUTPUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

schema = json.loads(
    (ROOT / "outputs/lab03/feature_schema.json").read_text()
)

df = pd.read_parquet(
    ROOT / "data/gold/credit_model_dataset.parquet"
)

SEED = schema["random_state"]
features = schema["features"]
target = schema["primary_target"]

train = df.loc[df["split"].eq("train")]
val = df.loc[df["split"].eq("validation")]

X_train = train[features]
y_train = train[target]

X_val = val[features]
y_val = val[target]

print("\n=== LAB 04 - BASELINE MODELS ===")
print("Train:", len(train))
print("Validation:", len(val))
print("Train positives:", y_train.sum())
print("Validation positives:", y_val.sum())
print("TEST: RESERVED")

# 1. Preprocesamiento

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, schema["numeric"]),
    (
        "categorical",
        categorical_pipeline,
        schema["categorical"]
    )
])

# 2. Modelos

models = {
    "dummy": DummyClassifier(strategy="prior"),

    "logistic": LogisticRegression(
        max_iter=2000,
        random_state=SEED
    ),

    "logistic_balanced": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=SEED
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=6,
        n_jobs=-1,
        random_state=SEED
    ),

    "random_forest_balanced": RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=6,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED
    )
}

results = []

predictions = val[["ID", target]].copy()

# 3. Entrenamiento y evaluación

for name, estimator in models.items():

    print(f"\nEntrenando: {name}", flush=True)

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", estimator)
    ])

    start = time.perf_counter()

    pipeline.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    prob = pipeline.predict_proba(X_val)[:, 1]

    result = {
        "model": name,
        "average_precision": average_precision_score(
            y_val, prob
        ),
        "roc_auc": roc_auc_score(y_val, prob),
        "brier": brier_score_loss(y_val, prob),
        "training_seconds": elapsed
    }

    results.append(result)

    predictions[name] = prob

    joblib.dump(
        pipeline,
        MODELS / f"{name}.joblib",
        compress=3
    )

    print(result, flush=True)

summary = pd.DataFrame(results).sort_values(
    "average_precision",
    ascending=False
)

summary.to_csv(
    OUTPUT / "baseline_metrics.csv",
    index=False
)

predictions.to_csv(
    OUTPUT / "validation_predictions.csv",
    index=False
)

print("\n=== BASELINE COMPARISON ===")
print(summary.to_string(index=False))

print("\nLAB_04_BASELINE: OK")
