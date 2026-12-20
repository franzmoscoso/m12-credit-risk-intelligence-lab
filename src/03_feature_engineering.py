from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path.cwd()
GOLD = ROOT / "data/gold"
OUTPUT = ROOT / "outputs/lab03"

GOLD.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42

app = pd.read_csv(
    ROOT / "data/bronze/application_record.csv"
)

targets = pd.read_csv(
    ROOT / "data/silver/targets_12m.csv"
)

app = app.loc[app["ID"].isin(targets["ID"])]

df = app.merge(
    targets[["ID", "target_30", "target_60"]],
    on="ID",
    validate="one_to_one"
)

assert len(df) == len(targets)
assert df["ID"].is_unique

print("\n=== LAB 03 - FEATURE ENGINEERING ===")

# 1. Variables derivadas

df["AUDIT_AGE"] = -df["DAYS_BIRTH"] / 365.25
df["AUDIT_GENDER"] = df["CODE_GENDER"]

df["EMPLOYMENT_SPECIAL"] = (
    df["DAYS_EMPLOYED"].gt(0)
).astype(int)

df["EMPLOYMENT_YEARS"] = (
    -df["DAYS_EMPLOYED"].where(
        df["DAYS_EMPLOYED"].le(0),
        np.nan
    ) / 365.25
)

df["INCOME_PER_MEMBER"] = (
    df["AMT_INCOME_TOTAL"] /
    df["CNT_FAM_MEMBERS"].where(
        df["CNT_FAM_MEMBERS"].gt(0)
    )
)

# 2. Lista explícita de predictores permitidos

numeric = [
    "CNT_CHILDREN",
    "AMT_INCOME_TOTAL",
    "CNT_FAM_MEMBERS",
    "EMPLOYMENT_YEARS",
    "EMPLOYMENT_SPECIAL",
    "INCOME_PER_MEMBER",
    "FLAG_WORK_PHONE",
    "FLAG_PHONE",
    "FLAG_EMAIL"
]

categorical = [
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE"
]

features = numeric + categorical

for col in categorical:
    df[col] = df[col].fillna("UNKNOWN").astype(str)

print("Clientes:", len(df))
print("Predictores numéricos:", len(numeric))
print("Predictores categóricos:", len(categorical))
print("Total predictores:", len(features))

print(
    "Empleo con valor especial:",
    df["EMPLOYMENT_SPECIAL"].sum()
)

# 3. Grupos de perfiles idénticos

df["PROFILE_GROUP"] = pd.util.hash_pandas_object(
    df[features],
    index=False
)

sizes = df.groupby("PROFILE_GROUP").size()

print("\n=== PROFILE DUPLICATION ===")
print("Perfiles únicos:", len(sizes))
print("Perfiles repetidos:", sizes.gt(1).sum())
print("Clientes en perfiles repetidos:", sizes[sizes.gt(1)].sum())
print("Mayor grupo:", sizes.max())

# 4. Partición estratificada por grupo

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

folds = np.full(len(df), -1)

for fold, (_, idx) in enumerate(
    cv.split(
        df[features],
        df["target_60"],
        groups=df["PROFILE_GROUP"]
    )
):
    folds[idx] = fold

assert (folds >= 0).all()

df["fold"] = folds

df["split"] = np.select(
    [folds == 0, folds == 1],
    ["test", "validation"],
    default="train"
)

# 5. Auditoría de Data Leakage

assert (
    df.groupby("PROFILE_GROUP")["split"]
    .nunique().max() == 1
)

assert (
    df.groupby("ID")["split"]
    .nunique().max() == 1
)

summary = df.groupby("split").agg(
    customers=("ID", "size"),
    positive_60=("target_60", "sum"),
    prevalence_60=("target_60", "mean"),
    positive_30=("target_30", "sum"),
    prevalence_30=("target_30", "mean")
)

summary["prevalence_60"] *= 100
summary["prevalence_30"] *= 100

print("\n=== SPLIT SUMMARY ===")
print(summary.to_string())

assert summary["positive_60"].gt(0).all()
assert (
    summary["customers"] - summary["positive_60"]
).gt(0).all()

print("\nID_LEAKAGE: 0")
print("PROFILE_LEAKAGE: 0")

# 6. Persistencia Gold

columns = [
    "ID", "target_30", "target_60",
    "split", "fold", "PROFILE_GROUP",
    "AUDIT_GENDER", "AUDIT_AGE"
] + features

df[columns].to_parquet(
    GOLD / "credit_model_dataset.parquet",
    index=False
)

schema = {
    "numeric": numeric,
    "categorical": categorical,
    "features": features,
    "primary_target": "target_60",
    "secondary_target": "target_30",
    "random_state": SEED
}

(OUTPUT / "feature_schema.json").write_text(
    json.dumps(schema, indent=2)
)

summary.to_csv(OUTPUT / "split_summary.csv")

print("\nLAB_03_FEATURE_ENGINEERING: OK")
