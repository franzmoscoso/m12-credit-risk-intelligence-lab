# Datos
Origen: [Credit Card Approval Prediction — Rikdifos, Kaggle](https://www.kaggle.com/datasets/rikdifos/credit-card-approval-prediction). Licencia del dataset reportada por Kaggle CLI: CC0-1.0. No se redistribuyen archivos de datos individuales en este repositorio.

Estructura local no versionada:

- `bronze/application_record.csv` y `bronze/credit_record.csv`: originales, sin modificar.
- `silver/`: objetivos supervisados derivados.
- `gold/`: dataset consolidado de modelación.
- `SHA256SUMS`: huellas de los originales recibidos en el laboratorio.

Desde la raíz: `bash scripts/prepare_data.sh`. La descarga requiere una cuenta Kaggle y autenticación configurada localmente. No almacenar credenciales en Git. Una diferencia de SHA-256 detiene la reproducción: revisar si el dataset de origen cambió. Los hashes de los originales se mantienen en el repositorio como prueba de integridad.
