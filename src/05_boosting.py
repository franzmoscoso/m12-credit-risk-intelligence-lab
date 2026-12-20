from pathlib import Path
import json
import time

import pandas as pd
import joblib

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss
)

ROOT = Path.cwd()
OUTPUT = ROOT / "outputs/lab05"

OUTPUT.mkdir(parents=True, exist_ok=True)

schema = json.loads(
    (ROOT / "outputs/lab03/feature_schema.json").read_text()
)

df = pd.read_parquet(
    ROOT / "data/gold/credit_model_dataset.parquet"
)

features = schema["features"]
target = schema["primary_target"]
seed = schema["random_state"]

train = df.loc[df["split"].eq("train")]
val = df.loc[df["split"].eq("validation")]

X_train, y_train = train[features], train[target]
X_val, y_val = val[features], val[target]

ratio = float((y_train == 0).sum() / (y_train == 1).sum())

print("\n=== LAB 05 - GRADIENT BOOSTING ===")
print("Class imbalance ratio:", ratio)
print("TEST: RESERVED")

results = []
predictions = val[["ID", target]].copy()

for weighted in [False, True]:

    suffix = "_balanced" if weighted else ""

    preprocessor = ColumnTransformer([
        (
            "num",
            SimpleImputer(strategy="median"),
            schema["numeric"]
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            schema["categorical"]
        )
    ])

    xgb = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=5,
            reg_lambda=5,
            scale_pos_weight=ratio if weighted else 1,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=4,
            random_state=seed
        ))
    ])

    cat = CatBoostClassifier(
        iterations=350,
        depth=5,
        learning_rate=0.04,
        loss_function="Logloss",
        class_weights=[1, ratio if weighted else 1],
        cat_features=schema["categorical"],
        random_seed=seed,
        thread_count=4,
        verbose=False,
        allow_writing_files=False
    )

    models = {
        f"xgboost{suffix}": xgb,
        f"catboost{suffix}": cat
    }

    for name, model in models.items():

        print("\nEntrenando:", name, flush=True)

        start = time.perf_counter()

        model.fit(X_train, y_train)

        elapsed = time.perf_counter() - start

        prob = model.predict_proba(X_val)[:, 1]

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
            model,
            ROOT / "models" / f"{name}.joblib",
            compress=3
        )

        print(result, flush=True)

boosting = pd.DataFrame(results)

boosting.to_csv(
    OUTPUT / "boosting_metrics.csv",
    index=False
)

predictions.to_csv(
    OUTPUT / "validation_predictions.csv",
    index=False
)

baseline = pd.read_csv(
    ROOT / "outputs/lab04/baseline_metrics.csv"
)

comparison = pd.concat(
    [baseline, boosting],
    ignore_index=True
).sort_values(
    "average_precision",
    ascending=False
)

comparison.to_csv(
    OUTPUT / "model_comparison.csv",
    index=False
)

print("\n=== GLOBAL MODEL COMPARISON ===")
print(comparison.to_string(index=False))

print("\nLAB_05_BOOSTING: OK")
