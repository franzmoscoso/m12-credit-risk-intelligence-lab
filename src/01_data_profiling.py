from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
BRONZE = ROOT / "data" / "bronze"
OUTPUT = ROOT / "outputs" / "lab01"

OUTPUT.mkdir(parents=True, exist_ok=True)

app = pd.read_csv(BRONZE / "application_record.csv")
credit = pd.read_csv(
    BRONZE / "credit_record.csv",
    dtype={"STATUS": "string"}
)

print("\n=== LAB 01.3 - DATA PROFILING ===")

# 1. Dimensiones y calidad general
for name, df in [
    ("APPLICATION", app),
    ("CREDIT", credit)
]:
    print(f"\n=== {name} ===")
    print("Filas:", len(df))
    print("Columnas:", len(df.columns))
    print("IDs únicos:", df["ID"].nunique())
    print("Duplicados exactos:", df.duplicated().sum())
    print(
        "Memoria MB:",
        round(df.memory_usage(deep=True).sum() / 1024**2, 2)
    )

    profile = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_pct": df.isna().mean() * 100,
        "unique": df.nunique()
    })

    print(profile.to_string())
    profile.to_csv(OUTPUT / f"profile_{name.lower()}.csv")

# 2. Integridad referencial
app_ids = set(app["ID"].dropna())
credit_ids = set(credit["ID"].dropna())
common_ids = app_ids & credit_ids

print("\n=== REFERENTIAL INTEGRITY ===")
print("IDs Application:", len(app_ids))
print("IDs Credit:", len(credit_ids))
print("IDs coincidentes:", len(common_ids))
print("Solo Application:", len(app_ids - credit_ids))
print("Solo Credit:", len(credit_ids - app_ids))

print(
    "Cobertura Application (%):",
    round(100 * len(common_ids) / len(app_ids), 4)
)

# 3. Duplicidad de clientes
app_distinct = app.drop_duplicates()

print("\n=== ID DUPLICATES ===")
print(
    "IDs Application con múltiples perfiles:",
    app_distinct.groupby("ID").size().gt(1).sum()
)

print(
    "Registros Credit duplicados por ID y mes:",
    credit.duplicated(["ID", "MONTHS_BALANCE"]).sum()
)

# 4. Distribución de estados
print("\n=== CREDIT STATUS ===")

status = credit["STATUS"].value_counts(
    normalize=False,
    dropna=False
).rename("count").to_frame()

status["percentage"] = (
    100 * status["count"] / len(credit)
)

print(status.to_string())
status.to_csv(OUTPUT / "credit_status.csv")

# 5. Duración del historial observado
history = credit.groupby("ID").agg(
    months_observed=("MONTHS_BALANCE", "nunique"),
    first_month=("MONTHS_BALANCE", "min"),
    last_month=("MONTHS_BALANCE", "max")
)

history["expected_months"] = (
    history["last_month"] - history["first_month"] + 1
)

history["missing_months"] = (
    history["expected_months"] - history["months_observed"]
)

matched_history = history.loc[
    history.index.isin(common_ids)
]

print("\n=== CREDIT HISTORY LENGTH ===")
print(matched_history["months_observed"].describe())
print(
    "Clientes con al menos 6 meses:",
    matched_history["months_observed"].ge(6).sum()
)
print(
    "Clientes con al menos 12 meses:",
    matched_history["months_observed"].ge(12).sum()
)
print(
    "Clientes con meses faltantes:",
    matched_history["missing_months"].gt(0).sum()
)

history.to_csv(OUTPUT / "credit_history_profile.csv")

# 6. Valores especiales
print("\n=== SPECIAL VALUES ===")
print(
    "DAYS_EMPLOYED positivos:",
    app["DAYS_EMPLOYED"].gt(0).sum()
)
print(
    "DAYS_BIRTH positivos o cero:",
    app["DAYS_BIRTH"].ge(0).sum()
)

print("\nLAB_01_PROFILING: OK")
