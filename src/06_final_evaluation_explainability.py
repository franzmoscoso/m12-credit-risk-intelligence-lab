from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from catboost import Pool
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.calibration import calibration_curve

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    precision_recall_curve,
    roc_curve,
    precision_score,
    recall_score,
    fbeta_score,
    confusion_matrix,
    accuracy_score
)

ROOT = Path.cwd()
OUT = ROOT / "outputs/lab06_07"

OUT.mkdir(parents=True, exist_ok=True)

schema = json.loads(
    (ROOT / "outputs/lab03/feature_schema.json").read_text()
)

df = pd.read_parquet(
    ROOT / "data/gold/credit_model_dataset.parquet"
)

comparison = pd.read_csv(
    ROOT / "outputs/lab05/model_comparison.csv"
)

features = schema["features"]
target = schema["primary_target"]
seed = schema["random_state"]

# 1. Selección exclusivamente en validación

winner = (
    comparison.loc[comparison["model"].ne("dummy")]
    .sort_values("average_precision", ascending=False)
    .iloc[0]["model"]
)

model = joblib.load(
    ROOT / "models" / f"{winner}.joblib"
)

train = df.loc[df["split"].eq("train")]
val = df.loc[df["split"].eq("validation")]
test = df.loc[df["split"].eq("test")].copy()

X_val = val[features]
y_val = val[target].to_numpy()

X_test = test[features]
y_test = test[target].to_numpy()

print("\n=== LAB 06 - FINAL EVALUATION ===")
print("Selected model:", winner)
print("Validation customers:", len(val))
print("Test customers:", len(test))

raw_val = model.predict_proba(X_val)[:, 1]

def logit(p):
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return np.log(p / (1-p)).reshape(-1, 1)

# 2. Calibración cruzada para seleccionar el umbral

cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=seed
)

z = logit(raw_val)

oof = np.full(len(val), np.nan)

for tr, va in cv.split(
    z, y_val, groups=val["PROFILE_GROUP"]
):
    cal = LogisticRegression(C=1000)

    cal.fit(z[tr], y_val[tr])

    oof[va] = cal.predict_proba(z[va])[:, 1]

assert np.isfinite(oof).all()

precision, recall, thresholds = precision_recall_curve(
    y_val, oof
)

f2 = (
    5 * precision[:-1] * recall[:-1] /
    (4 * precision[:-1] + recall[:-1] + 1e-12)
)

threshold = float(thresholds[np.argmax(f2)])

print("Selected threshold:", threshold)

# Calibración definitiva usando toda la validación

calibrator = LogisticRegression(C=1000)
calibrator.fit(z, y_val)

joblib.dump(
    calibrator,
    ROOT / "models/calibrator.joblib"
)

# 3. Evaluación independiente

raw_test = model.predict_proba(X_test)[:, 1]

prob = calibrator.predict_proba(
    logit(raw_test)
)[:, 1]

pred = (prob >= threshold).astype(int)

cm = confusion_matrix(y_test, pred, labels=[0, 1])

tn, fp, fn, tp = cm.ravel()

baseline_prob = np.repeat(
    train[target].mean(),
    len(test)
)

result = {
    "selected_model": winner,
    "customers": int(len(test)),
    "positives": int(y_test.sum()),
    "prevalence": float(y_test.mean()),
    "average_precision_raw": float(
        average_precision_score(y_test, raw_test)
    ),
    "average_precision": float(
        average_precision_score(y_test, prob)
    ),
    "roc_auc": float(roc_auc_score(y_test, prob)),
    "brier_raw": float(
        brier_score_loss(y_test, raw_test)
    ),
    "brier_calibrated": float(
        brier_score_loss(y_test, prob)
    ),
    "brier_dummy": float(
        brier_score_loss(y_test, baseline_prob)
    ),
    "threshold": threshold,
    "accuracy": float(accuracy_score(y_test, pred)),
    "precision": float(
        precision_score(y_test, pred, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, pred, zero_division=0)
    ),
    "f2": float(
        fbeta_score(y_test, pred, beta=2, zero_division=0)
    ),
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp)
}

print("\n=== FINAL TEST RESULTS ===")
print(json.dumps(result, indent=2))

(OUT / "final_metrics.json").write_text(
    json.dumps(result, indent=2)
)

test["raw_probability"] = raw_test
test["calibrated_probability"] = prob
test["prediction"] = pred

test[[
    "ID", target, "raw_probability",
    "calibrated_probability", "prediction"
]].to_csv(
    OUT / "test_predictions.csv",
    index=False
)

# 4. Visualización final

fig, ax = plt.subplots(2, 2, figsize=(13, 10))

p, r, _ = precision_recall_curve(y_test, prob)

ax[0,0].plot(
    r, p,
    label=f"AP={result['average_precision']:.4f}"
)

ax[0,0].axhline(
    y_test.mean(),
    linestyle="--",
    color="gray",
    label="Prevalence"
)

ax[0,0].set(
    title="Precision-Recall Curve",
    xlabel="Recall",
    ylabel="Precision"
)
ax[0,0].legend()

fpr, tpr, _ = roc_curve(y_test, prob)

ax[0,1].plot(
    fpr, tpr,
    label=f"AUC={result['roc_auc']:.4f}"
)
ax[0,1].plot([0,1], [0,1], "--", color="gray")
ax[0,1].set(
    title="ROC Curve",
    xlabel="False Positive Rate",
    ylabel="True Positive Rate"
)
ax[0,1].legend()

for name, scores in [
    ("Original", raw_test),
    ("Calibrated", prob)
]:
    observed, estimated = calibration_curve(
        y_test, scores,
        n_bins=5,
        strategy="quantile"
    )
    ax[1,0].plot(
        estimated, observed,
        marker="o",
        label=name
    )

ax[1,0].plot([0,1], [0,1], "--", color="gray")
ax[1,0].set(
    title="Probability Calibration",
    xlabel="Predicted probability",
    ylabel="Observed event rate"
)
ax[1,0].legend()

sns.heatmap(
    cm, annot=True, fmt="d",
    cmap="Blues", ax=ax[1,1],
    xticklabels=["No event", "High risk"],
    yticklabels=["No event", "High risk"]
)

ax[1,1].set(
    title="Confusion Matrix",
    xlabel="Predicted",
    ylabel="Observed"
)

plt.tight_layout()

plt.savefig(
    OUT / "final_evaluation_dashboard.png",
    dpi=200
)
plt.close()

# 5. SHAP nativo de CatBoost

print("\n=== LAB 07 - EXPLAINABLE AI ===")

if winner.startswith("catboost"):

    sample = X_test.sample(
        n=min(1000, len(X_test)),
        random_state=seed
    )

    pool = Pool(
        sample,
        cat_features=schema["categorical"]
    )

    values = model.get_feature_importance(
        pool,
        type="ShapValues",
        thread_count=4
    )

    importance = pd.DataFrame({
        "feature": features,
        "mean_abs_shap": np.abs(values[:, :-1]).mean(axis=0)
    }).sort_values(
        "mean_abs_shap",
        ascending=False
    )

    importance.to_csv(
        OUT / "shap_importance.csv",
        index=False
    )

    print("\n=== GLOBAL SHAP IMPORTANCE ===")
    print(importance.to_string(index=False))

    importance.head(12).sort_values(
        "mean_abs_shap"
    ).plot.barh(
        x="feature",
        y="mean_abs_shap",
        figsize=(10, 7),
        color="#087B96",
        legend=False
    )

    plt.title("Global SHAP Feature Importance")
    plt.xlabel("Mean absolute SHAP value")
    plt.tight_layout()
    plt.savefig(OUT / "shap_global.png", dpi=200)
    plt.close()

    case = X_test.iloc[[np.argmax(raw_test)]]

    case_values = model.get_feature_importance(
        Pool(case, cat_features=schema["categorical"]),
        type="ShapValues",
        thread_count=4
    )[0]

    local = pd.DataFrame({
        "feature": features,
        "shap_value": case_values[:-1]
    })

    local.to_csv(
        OUT / "shap_local.csv",
        index=False
    )

    local = local.loc[
        local["shap_value"].abs()
        .nlargest(12).index
    ].sort_values("shap_value")

    colors = [
        "#C94C4C" if v > 0 else "#26956B"
        for v in local["shap_value"]
    ]

    plt.figure(figsize=(10, 7))
    plt.barh(
        local["feature"],
        local["shap_value"],
        color=colors
    )
    plt.axvline(0, color="gray")
    plt.title("Local SHAP Explanation")
    plt.xlabel("Contribution to raw log-odds")
    plt.tight_layout()

    plt.savefig(
        OUT / "shap_local.png",
        dpi=200
    )
    plt.close()

else:
    print("Native CatBoost SHAP not applicable")

# 6. Auditoría exploratoria de subgrupos

test["AGE_GROUP"] = pd.cut(
    test["AUDIT_AGE"],
    bins=[0, 30, 45, 60, np.inf],
    labels=["18-29", "30-44", "45-59", "60+"],
    right=False
)

audit = []

for variable in ["AUDIT_GENDER", "AGE_GROUP"]:

    for group, part in test.groupby(
        variable,
        observed=True,
        dropna=False
    ):
        actual = part[target]
        prediction = part["prediction"]

        audit.append({
            "variable": variable,
            "group": str(group),
            "customers": len(part),
            "positives": int(actual.sum()),
            "event_rate": float(actual.mean()),
            "flagged_rate": float(prediction.mean()),
            "recall": (
                float(recall_score(actual, prediction))
                if actual.sum() > 0 else None
            )
        })

audit = pd.DataFrame(audit)

audit.to_csv(
    OUT / "subgroup_audit.csv",
    index=False
)

print("\n=== SUBGROUP AUDIT ===")
print(audit.to_string(index=False))

print("\nLAB_06_07_EVALUATION: OK")
