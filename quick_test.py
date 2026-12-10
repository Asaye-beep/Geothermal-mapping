#!/usr/bin/env python
"""Repository smoke test for the EARS geothermal prospectivity notebook.

This test checks the notebook file, principal dependencies, and a small
synthetic Random Forest / grouped cross-validation example. It does not
reproduce the study's maps, metrics, or scientific results.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "Revised_Geothermal.ipynb"

REQUIRED_MODULES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "rasterio": "rasterio",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "shap": "shap",
    "PIL": "Pillow",
}


def check_notebook() -> int:
    if not NOTEBOOK.is_file():
        raise FileNotFoundError(
            f"Notebook not found: {NOTEBOOK}. "
            "Place Revised_Geothermal.ipynb beside quick_test.py."
        )

    with NOTEBOOK.open("r", encoding="utf-8") as stream:
        notebook = json.load(stream)

    code_cells = [
        cell
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
        and "".join(cell.get("source", [])).strip()
    ]
    if not code_cells:
        raise RuntimeError("The notebook contains no non-empty code cells.")

    print(f"PASS: notebook is readable ({len(code_cells)} non-empty code cells).")
    return len(code_cells)


def check_dependencies() -> None:
    missing = [
        package
        for module, package in REQUIRED_MODULES.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        raise RuntimeError(
            "Missing dependencies: "
            + ", ".join(missing)
            + ". Install them with: python -m pip install -r requirements.txt"
        )
    print("PASS: principal notebook dependencies are available.")


def check_random_forest_smoke_test() -> None:
    import numpy as np
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    features, labels = make_classification(
        n_samples=300,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        random_state=42,
    )
    # Six synthetic groups; this is only a grouped-CV software smoke test.
    groups = np.repeat(np.arange(6), 50)
    scores = []

    splitter = GroupKFold(n_splits=3)
    for train_idx, test_idx in splitter.split(features, labels, groups):
        model = RandomForestClassifier(
            n_estimators=30,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(features[train_idx], labels[train_idx])
        probabilities = model.predict_proba(features[test_idx])[:, 1]
        scores.append(roc_auc_score(labels[test_idx], probabilities))

    if len(scores) != 3 or not np.isfinite(scores).all():
        raise RuntimeError("Synthetic Random Forest smoke test did not complete.")

    print(
        "PASS: synthetic Random Forest / grouped-CV smoke test completed "
        f"(mean AUC = {float(np.mean(scores)):.3f})."
    )


def main() -> int:
    try:
        check_notebook()
        check_dependencies()
        check_random_forest_smoke_test()
    except Exception as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1

    print("All repository smoke tests passed.")
    print("Note: this does not execute the full geothermal research workflow.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
