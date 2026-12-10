# Leakage-Controlled, Uncertainty-Aware and Explainable Machine Learning for Geothermal Prospectivity Mapping in the East African Rift System

## Overview

This repository contains the research Jupyter Notebook associated with the geothermal prospectivity mapping study in the East African Rift System (EARS).

The notebook contains analysis and figure-generation code relating to:

- presence–background label design and sample preparation;
- Random Forest modelling and model diagnostics;
- spatial-fold and performance diagnostics;
- predictor correlation and variance inflation factor (VIF) analysis;
- SHAP-based model explainability and interaction analysis;
- uncertainty, sensitivity and ablation analyses; and
- geothermal prospectivity and uncertainty map generation.

The notebook is the primary research-code file in this repository. Its code cells are preserved; saved notebook outputs have been cleared in this repository copy so that results are not mistaken for freshly reproduced outputs.

## Repository contents

- `Revised_Geothermal.ipynb` — research notebook containing the analysis and figure-generation code.
- `requirements.txt` — Python packages imported by the notebook.
- `quick_test.py` — a small environment and Random Forest smoke test using synthetic data.

## Software requirements

The notebook metadata records Python 3.9.12. The exact package versions used in the original computational environment were not recorded in the notebook. The `requirements.txt` file therefore lists the principal direct dependencies, rather than claiming an exact locked environment.

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Quick test

Run:

```bash
python quick_test.py
```

The test checks that:

1. the research notebook is present and can be read as a Jupyter Notebook file;
2. the notebook contains non-empty code cells;
3. the principal Python dependencies are available; and
4. a small synthetic Random Forest and grouped cross-validation example executes.

**Important:** This is a software smoke test only. It does not reproduce the study's geothermal prospectivity maps, reported metrics, or scientific results.

## Running the research notebook

The notebook refers to project data and intermediate products stored in folders named `ML_Data`, `Data_sources`, and `Final_Lineament_Products`.

Set `EARS_BASE` to the local project directory that contains those folders before launching Jupyter.

### Windows PowerShell

```powershell
$env:EARS_BASE = "D:\EARS\central(southern)MER_geothermal"
jupyter notebook Revised_Geothermal.ipynb
```

### Linux or macOS

```bash
export EARS_BASE="/path/to/central(southern)MER_geothermal"
jupyter notebook Revised_Geothermal.ipynb
```

Some notebook cells use intermediate rasters, arrays, CSV files, or products created by other analysis steps. The full analysis therefore requires the corresponding input data and intermediate products to be available in the expected project folders. Review the relevant cell's input-file checks before running it.

## Input data

The geospatial input datasets and intermediate research products are not included in this repository. Depending on the analysis cell, the notebook searches for files such as:

- `EARS_geothermal_sites.csv` and/or `EARS_geothermal_sites_ALL.csv`;
- `EARS_RF_Predictors_14band.tif` and `EARS_RF_Predictors_manifest.csv`;
- `ocean_mask.npy` or `land_mask.npy`;
- `EARS_holocene_volcanoes.csv` and `EARS_quakes_shallow.csv`;
- predictor rasters and derived prospectivity/uncertainty rasters.

Users must obtain the required datasets from their original sources and ensure that they have permission to use them. The smoke test does not require these research datasets.

## Reproducibility and interpretation

The notebook contains figure-specific analysis cells and alternative/revised figure implementations. Not every cell should be interpreted as a single, fully automated end-to-end pipeline. For scientific reproduction, use the cell corresponding to the required analysis or figure and ensure that its input files, model settings, and intermediate products match the study's documented workflow.

The smoke test is not a substitute for rerunning the complete analysis with the original input data.

## Citation

Please cite the associated manuscript using its final bibliographic information when it becomes available. The repository should be updated with the published citation and persistent identifier (such as a DOI) after publication.
