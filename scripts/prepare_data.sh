#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p data/bronze
a=data/bronze/application_record.csv
b=data/bronze/credit_record.csv
if [[ -f "$a" && -f "$b" ]]; then
  echo "CSV presentes; verificando sin modificar."
elif [[ -e "$a" || -e "$b" ]]; then
  echo "Descarga parcial: revisar data/bronze manualmente. No se sobrescribe." >&2
  exit 2
else
  command -v kaggle >/dev/null || { echo "Instala requirements.txt y activa el entorno." >&2; exit 3; }
  kaggle datasets download -d rikdifos/credit-card-approval-prediction -p data/bronze --unzip
fi
sha256sum -c data/SHA256SUMS
echo "DATOS_VERIFICADOS: OK"
