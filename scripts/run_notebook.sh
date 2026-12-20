#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
sha256sum -c data/SHA256SUMS
python -m ipykernel install --user --name credit-risk-lab --display-name "Credit Risk Lab"
mkdir -p runs
python -m jupyter nbconvert --to notebook --execute   --output Credit_Risk_Intelligence_Reproduced.ipynb --output-dir runs   --ExecutePreprocessor.timeout=900 --ExecutePreprocessor.kernel_name=credit-risk-lab   Credit_Risk_Intelligence_Final.ipynb
echo "NOTEBOOK_REPRODUCIDO: runs/Credit_Risk_Intelligence_Reproduced.ipynb"
