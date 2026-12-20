# Credit Risk Intelligence Lab

**Universidad Amazónica de Pando** · Maestría en Big Data y Analítica de Datos · Módulo 12 · Actividad 1 · Gestión 2026

**Integrantes:** Ala Peggy y Moscoso Franz

[![Validación del repositorio](https://github.com/franzmoscoso/m12-credit-risk-intelligence-lab/actions/workflows/validate.yml/badge.svg)](https://github.com/franzmoscoso/m12-credit-risk-intelligence-lab/actions/workflows/validate.yml)

## Resumen

Laboratorio académico de aprendizaje automático supervisado para evaluar el riesgo de morosidad en el conjunto de datos de Kaggle *Credit Card Approval Prediction*. Dado que los registros no contienen una decisión real de aprobación/rechazo, la variable objetivo se define como un evento observado de **60 o más días de atraso (60+ DPD) en los 12 meses posteriores al primer registro activo elegible**. No es un sistema de decisión crediticia.

> **English abstract:** A reproducible academic credit-risk experiment using a 12-month, 60+ days-past-due proxy target. Nine fixed model configurations are compared using grouped splits, Average Precision, an untouched test set, calibration and SHAP. CatBoost ranks first in validation, but test discrimination and recall remain limited; the model is not suitable for production lending decisions.

## Resultados principales

| Indicador | Resultado |
|---|---:|
| Clientes elegibles | 20.370 |
| Eventos de morosidad ≥60 DPD | 389 (1,91 %) |
| Predictores | 16 |
| Configuraciones comparadas | 9 |
| Modelo seleccionado | CatBoost |
| Average Precision — validación | 0,123292 |
| Average Precision — prueba | 0,074154 |
| ROC-AUC — prueba | 0,584097 |
| Precisión / recall — prueba | 28,57 % / 5,13 % |
| F2 — prueba | 0,06135 |
| VP / FP / VN / FN — prueba | 4 / 10 / 3.986 / 74 |

CatBoost logró 6,44 veces la AP del Dummy en validación; en la prueba la AP alcanzó 3,87 veces la prevalencia. Se detectaron solo 4 de 78 eventos del test. El Brier calibrado (0,018461) no mejoró el original (0,018404). La exactitud del modelo (97,94 %) es inferior a una clasificación siempre negativa (98,09 %).

![Evaluación final del conjunto de prueba](outputs/lab06_07/final_evaluation_dashboard.png)

## Metodología

```mermaid
flowchart LR
  A[CSV Kaggle / Bronze] --> B[Perfilado y SHA-256]
  B --> C[Target y cohortes / Silver]
  C --> D[Features y separación agrupada / Gold]
  D --> E[Train 60%]
  D --> F[Validation 20%]
  D --> G[Test 20% reservado]
  E --> H[9 configuraciones]
  H --> F
  F --> I[Selección, calibración y umbral]
  I --> G
  G --> J[Evaluación, SHAP y auditoría]
```

1. Integridad referencial, perfiles ambiguos, ausencias y estados mensuales.
2. Ingeniería del target con sensibilidad 30/60/90 DPD y 6/12 meses; vintage analysis.
3. Ingeniería de 16 variables y partición estratificada por perfiles idénticos con 12.222/4.074/4.074 clientes; sin IDs ni perfiles idénticos compartidos.
4. Dummy, regresión logística, Random Forest, XGBoost y CatBoost, con variantes ponderadas.
5. Selección por AP; calibración y elección de umbral en validación; evaluación en prueba.
6. Interpretabilidad SHAP y auditoría descriptiva de género y edad excluidos de los predictores.

![Análisis vintage de 60+ DPD](outputs/lab02/vintage_heatmap_60dpd.png)

## Reproducibilidad

Entorno de la ejecución original: WSL2, Python 3.12.3, Pandas 3.1.2, NumPy 2.5.5, Scikit-learn 1.10.0, CatBoost 1.2.10, XGBoost 3.4.1 y PyArrow 26.0.1. Las versiones del entorno se preservan; disponibilidad frente a otros sistemas/fechas no ha sido comprobada.

### 1. Preparar entorno

En Linux/WSL2, desde la raíz del repositorio:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` contiene las dependencias directas fijadas; `requirements-lock.txt` es el inventario completo `pip freeze` de WSL2. Este último puede incluir paquetes específicos de plataforma; no es necesario instalarlo para la reproducción normal.

### 2. Descargar y verificar datos

Configura la autenticación de Kaggle fuera del repositorio. No subas tokens ni archivos de credenciales.

```bash
bash scripts/prepare_data.sh
```

El script descarga los CSV desde la fuente, verifica las sumas SHA-256 originales y rechaza archivos modificados. Se excluyen datos brutos, tablas derivadas y resultados individuales.

### 3. Ejecutar

```bash
bash scripts/run_notebook.sh
```

Se ejecuta el cuaderno completo en la raíz y se genera una copia en `runs/Credit_Risk_Intelligence_Reproduced.ipynb`, sin sobrescribir el cuaderno académico entregado. Las salidas agregadas del directorio `outputs/` se regeneran; sus tiempos y resultados pueden variar según versiones, hardware y ejecución. Para conservar el snapshot original, ejecutar en un clon limpio y no comprometer cambios de resultados sin revisión.

### 4. Validar artefactos sin datos

```bash
python -m unittest discover -s tests -v
```

GitHub Actions ejecuta las mismas pruebas offline. Comprueban coherencia de métricas, particiones, targets, código exportado, integridad y ausencia de rutas sensibles versionadas. **No descargan datos, no entrenan modelos ni prueban desempeño prospectivo.**

## Estructura

```text
├── Credit_Risk_Intelligence_Final.ipynb   # Entregable con resultados guardados
├── src/                                 # Laboratorios exportados del notebook
├── scripts/                             # Descarga y ejecución controladas
├── data/                                # Documentación y hashes; CSV ignorados
├── outputs/                             # Snapshot agregado publicado
├── docs/                                # Informe académico y documentación
├── tests/                               # Validación de consistencia offline
├── .github/workflows/validate.yml
├── requirements.txt
├── requirements-lock.txt
├── CITATION.cff
└── CHANGELOG.md
```

- [Informe científico-técnico](docs/M12_Informe_Credit_Risk_Intelligence_Lab.pdf)
- [Cuaderno ejecutado](Credit_Risk_Intelligence_Final.ipynb)
- [Comparación de modelos](outputs/lab05/model_comparison.csv)
- [Métricas finales](outputs/lab06_07/final_metrics.json)
- [Importancia global SHAP](outputs/lab06_07/shap_global.png)

## Limitaciones y uso responsable

- Solo 8,31 % de los IDs únicos de aplicación se vinculan al historial. El conjunto elegible no representa necesariamente a todos los solicitantes.
- Falta la etiqueta real de aprobación, fecha contractual de apertura y fecha de captura de variables; el target es una aproximación retrospectiva.
- Los 203 casos sin actividad posterior se consideraron ausencia de evento observado, no solvencia probada.
- La separación elimina solapamiento explícito de ID/perfil exacto, pero no asegura ausencia de todas las fugas ni valida temporalmente.
- Los eventos son pocos; no se estimaron intervalos de confianza. El recall de prueba es bajo.
- SHAP es descriptivo y no prueba causalidad. La auditoría por subgrupos tiene escasos verdaderos positivos.
- **No usar para decisiones de aprobación, rechazo o exclusión crediticia.** Requiere validación futura, externa y temporal.

## Datos, autoría y referencias

La fuente del dataset es Rikdifos, [Credit Card Approval Prediction en Kaggle](https://www.kaggle.com/datasets/rikdifos/credit-card-approval-prediction), licencia CC0-1.0 según la descarga original. Los autores mantienen el código del proyecto académico; la licencia CC0 de los datos no concede automáticamente una licencia al código ni a la documentación. No se añade una licencia de software sin decisión de los integrantes.

- Saito & Rehmsmeier (2015): [Precision–recall en clases desbalanceadas](https://doi.org/10.1371/journal.pone.0118432).
- Chen & Guestrin (2016): [XGBoost](https://doi.org/10.1145/2939672.2939785).
- Prokhorenkova et al. (2018): *CatBoost: Unbiased boosting with categorical features*.
- Lundberg & Lee (2017): *A Unified Approach to Interpreting Model Predictions*.
- Guo et al. (2017): [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html).

Para citar el proyecto, consulta [CITATION.cff](CITATION.cff).
