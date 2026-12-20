# Publicación inicial (GitHub público)

Este paquete contiene una copia publicable independiente del laboratorio WSL2. No extraer sobre el proyecto original. La publicación pública puede exponer nombres de autores y resultados académicos; comprobar autorización de los integrantes si corresponde. El informe y el notebook del paquete son los documentos preparados para esta publicación.

Desde el directorio extraído `m12-credit-risk-intelligence-lab`:

```bash
git init -b main
git add .
git status --short
python3 -m unittest discover -s tests -v
git diff --cached --stat
git diff --cached --name-only
git commit -m "feat: publish M12 credit risk intelligence lab"
gh auth status
gh repo create franzmoscoso/m12-credit-risk-intelligence-lab --public --source=. --remote=origin --push
git tag -a v1.0.0 -m "M12 Academic Release"
git push origin v1.0.0
gh repo edit --description "Academic credit risk ML lab | Grouped validation, CatBoost, SHAP and reproducibility" --add-topic machine-learning,credit-risk,catboost,explainable-ai,python
gh repo view --web
```

Si `gh auth status` indica que no estás autenticado, ejecuta `gh auth login` y confirma que la cuenta sea `franzmoscoso`. Si ya existe un repositorio con ese nombre, no fuerces un push: comprueba el remoto y su contenido antes de integrarlo. No subas directamente la carpeta completa de WSL2. Las pruebas de GitHub Actions verifican consistencia; el entrenamiento se reproduce de forma local.
