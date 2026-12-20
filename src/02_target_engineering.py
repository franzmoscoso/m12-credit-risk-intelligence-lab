from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd()
BRONZE = ROOT / "data" / "bronze"
SILVER = ROOT / "data" / "silver"
OUTPUT = ROOT / "outputs" / "lab02"

SILVER.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

app = pd.read_csv(BRONZE / "application_record.csv")
credit = pd.read_csv(
    BRONZE / "credit_record.csv",
    dtype={"STATUS": "string"}
)

print("\n=== LAB 02 - TARGET ENGINEERING ===")

# 1. Validaciones de calidad
assert not credit.duplicated(
    ["ID", "MONTHS_BALANCE"]
).any()

assert credit["STATUS"].isin(
    ["X", "C", "0", "1", "2", "3", "4", "5"]
).all()

app = app.drop_duplicates()

ambiguous_ids = set(
    app.loc[app["ID"].duplicated(keep=False), "ID"]
)

common_ids = set(app["ID"]) & set(credit["ID"])

valid_ids = common_ids - ambiguous_ids

print("IDs coincidentes:", len(common_ids))
print(
    "IDs ambiguos vinculados:",
    len(common_ids & ambiguous_ids)
)
print("IDs válidos:", len(valid_ids))

credit = credit.loc[
    credit["ID"].isin(valid_ids)
].copy()

# 2. Primer mes con actividad crediticia
active = credit.loc[
    credit["STATUS"].ne("X")
].sort_values(["ID", "MONTHS_BALANCE"])

baseline = active.drop_duplicates("ID").copy()

baseline = baseline.rename(columns={
    "MONTHS_BALANCE": "baseline_month",
    "STATUS": "baseline_status"
})

print("\n=== BASELINE STATUS ===")
print(baseline["baseline_status"].value_counts())
print(
    "Clientes sin actividad crediticia:",
    len(valid_ids) - len(baseline)
)

baseline = baseline.loc[
    baseline["baseline_status"].isin(["C", "0"]),
    ["ID", "baseline_month", "baseline_status"]
].copy()

print("Clientes baseline elegibles:", len(baseline))

# 3. Tiempo relativo
follow = credit.merge(
    baseline,
    on="ID",
    how="inner",
    validate="many_to_one"
)

follow["relative_month"] = (
    follow["MONTHS_BALANCE"]
    - follow["baseline_month"]
)

severity_map = {
    "X": -1,
    "C": 0,
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5
}

follow["severity"] = (
    follow["STATUS"].map(severity_map).astype(int)
)

follow["active"] = follow["STATUS"].ne("X")

follow = follow.loc[
    follow["relative_month"].between(1, 12)
].copy()

# 4. Construcción de targets
results = []
eligible_datasets = {}

for horizon in [6, 12]:

    window = follow.loc[
        follow["relative_month"].le(horizon)
    ]

    target = window.groupby("ID").agg(
        observed_months=("relative_month", "nunique"),
        active_months=("active", "sum"),
        max_severity=("severity", "max")
    )

    # Solo seguimiento completo
    target = target.loc[
        target["observed_months"].eq(horizon)
    ].copy()

    target = target.reset_index().merge(
        baseline,
        on="ID",
        validate="one_to_one"
    )

    for threshold, days in [
        (1, 30), (2, 60), (3, 90)
    ]:
        col = f"target_{days}"

        target[col] = (
            target["max_severity"].ge(threshold)
        ).astype(int)

        positive = int(target[col].sum())
        total = len(target)

        results.append({
            "horizon_months": horizon,
            "threshold_days": days,
            "customers": total,
            "positive": positive,
            "negative": total - positive,
            "positive_pct": (
                100 * positive / total
                if total else 0
            ),
            "clients_without_active_followup": int(
                target["active_months"].eq(0).sum()
            )
        })

    target.to_csv(
        SILVER / f"targets_{horizon}m.csv",
        index=False
    )

    eligible_datasets[horizon] = target

summary = pd.DataFrame(results)

print("\n=== TARGET SENSITIVITY ANALYSIS ===")
print(summary.to_string(index=False))

summary.to_csv(
    OUTPUT / "target_sensitivity.csv",
    index=False
)

# 5. Comparación visual de targets
plot_data = summary.pivot(
    index="threshold_days",
    columns="horizon_months",
    values="positive_pct"
)

ax = plot_data.plot(
    kind="bar",
    figsize=(10, 6),
    color=["#087B96", "#26956b"],
    rot=0
)

ax.set_title("Target Engineering - Sensitivity Analysis")
ax.set_xlabel("Delinquency threshold (days)")
ax.set_ylabel("High-risk customers (%)")
ax.legend(title="Horizon (months)")

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f%%",
        padding=3
    )

plt.tight_layout()
plt.savefig(
    OUTPUT / "target_sensitivity.png",
    dpi=180
)
plt.close()

# 6. Vintage Analysis
eligible = eligible_datasets[12][
    ["ID", "baseline_month"]
]

vintage = follow.loc[
    follow["ID"].isin(eligible["ID"])
].copy()

vintage = vintage.sort_values(
    ["ID", "relative_month"]
)

# Cohortes de seis meses de inicio observado
vintage["cohort"] = (
    (-vintage["baseline_month"] // 6) * 6
)

# Incidencia acumulada de mora >=60 días
vintage["event_60"] = vintage["severity"].ge(2)

vintage["cumulative_event_60"] = (
    vintage.groupby("ID")["event_60"].cummax()
)

matrix = vintage.pivot_table(
    index="cohort",
    columns="relative_month",
    values="cumulative_event_60",
    aggfunc="mean"
) * 100

cohort_sizes = vintage.groupby("cohort")["ID"].nunique()

matrix = matrix.loc[cohort_sizes.ge(30)]
matrix = matrix.sort_index(ascending=False)

matrix.to_csv(OUTPUT / "vintage_matrix_60dpd.csv")

cohort_sizes.to_csv(
    OUTPUT / "vintage_cohort_sizes.csv",
    header=["customers"]
)

if not matrix.empty:
    labels = [
        f"{i}-{i+5} (n={cohort_sizes.loc[i]})"
        for i in matrix.index
    ]

    plt.figure(figsize=(13, 7))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.4,
        yticklabels=labels,
        cbar_kws={"label": "Cumulative risk (%)"}
    )

    plt.title("Vintage Analysis - 60+ DPD")
    plt.xlabel("Months after observed baseline")
    plt.ylabel("Baseline cohort: months before snapshot")

    plt.tight_layout()
    plt.savefig(
        OUTPUT / "vintage_heatmap_60dpd.png",
        dpi=180
    )
    plt.close()

print("\n=== VINTAGE COHORTS ===")
print(cohort_sizes.to_string())

print("\nLAB_02_TARGET_ENGINEERING: OK")
