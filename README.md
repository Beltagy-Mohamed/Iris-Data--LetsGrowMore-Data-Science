# Iris classification — LetsGrowMore learning exercise

An introductory notebook comparing Logistic Regression, KNN, Decision Tree, SVM and Random Forest on Iris measurements. It demonstrates EDA and a small fixed holdout, not advanced model-selection research or production performance.

## Files and input

- **`Iris Notebook`** is the actual, extensionless nbformat JSON notebook. It is intentionally kept at its historical path; use a notebook-capable editor or the noninteractive command below.
- `iris_data.py` reads the headerless CSV without losing the first observation and validates its schema.
- `tests/test_iris_data.py` proves the first-row regression with 150 explicitly synthetic records and checks invalid schemas. It does not use or redistribute the missing original dataset.
- The unrelated stock notebook was removed as requested cleanup: its original Git blob was identical to the stock project's notebook (`d9d80abdf99061e065631fc43053ee503656d8fb`). The separate stock repository was not modified. Git history retains the original file.

**`iris.data` is not included.** The original notebook links to a Kaggle analysis, retained as a historical pointer rather than proof of dataset provenance or redistribution rights. Obtain a permitted headerless Iris CSV, record its actual source/version and terms, and verify it is the intended 150-observation version. No dataset license or new data source is asserted here. Put the file at `data/iris.data` or set `IRIS_DATA_PATH` to its path.

The contract is **150 data rows, no header, five comma-separated fields** in this order:

```text
Sepal_Length, Sepal_Width, Petal_Length, Petal_Width, Species
```

Those are schema names, **not a header to insert in the file**. The four measurements must be finite, positive numbers; species must be `Iris-setosa`, `Iris-versicolor` or `Iris-virginica`. Blank trailing lines are ignored by pandas. The helper's default row-count check rejects a truncated input; small tests explicitly disable it where appropriate. The literal first flower's values are never used as column names.

## Setup and checks

Python **3.11**, PowerShell, repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m ruff check iris_data.py tests
```

On POSIX, use `source .venv/bin/activate`. After obtaining a permitted dataset, select this environment in your notebook editor or run:

```powershell
python -m ipykernel install --sys-prefix --name python3
python -c "import nbformat; from nbclient import NotebookClient; nb=nbformat.read('Iris Notebook', as_version=4); NotebookClient(nb, timeout=180, kernel_name='python3').execute(); nbformat.write(nb, 'iris.executed.ipynb')"
```

Run from the repository root so local imports and default relative input resolve. The split is stratified with a fixed seed; stochastic classifiers have fixed seeds. The confusion matrix now correctly labels its Random Forest predictions. Comparing five models on the same small holdout is an educational comparison, not an unbiased final model-selection estimate.

## Evidence boundary

The full notebook has **not** been rerun against the missing original data. The header fix changes the evaluated sample, so all dependent displays and metrics were cleared, not replaced with fabricated results. Historical outputs remain in Git. No classifier accuracy claim is made here.
