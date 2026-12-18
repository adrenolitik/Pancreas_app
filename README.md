# Pancreas_app

Interactive program for the **pancreas**, built on the
[mAIstro](https://github.com/eltzanis/mAIstro) multi-agent framework
(radiomics extraction, exploratory data analysis) and the
[Radiomics Atlas (RADAPT)](https://github.com/adrenolitik/Radiomics-Atlas)
pancreas data (healthy controls).

Русская версия: [README_RU.md](README_RU.md)

## Features

- **Atlas EDA** — load pancreas radiomics (`pancreas.xlsx`, NC/PVP), summary
  statistics, histograms, PCA, KMeans clustering.
- **Radiomics extraction** — upload a CT image + pancreas mask (NIfTI),
  extract radiomic features with PyRadiomics and download as CSV.
- **NC vs PVP comparison** — compare feature distributions between
  non-contrast and contrast-enhanced scans.
- **ML model** — train a Random Forest (classification of sex or regression
  of age) on atlas features joined with patient metadata; shows metrics and
  feature importance.
- **i18n** — UI in Russian or English via `PANCREAS_LANG` (ru/en).
- **Caching** — atlas Excel files are cached in memory after first load.

## Requirements

- Python 3.10+
- See `requirements.txt`

## Configuration

Environment variables (all optional):

- `PANCREAS_DATA_DIR` — directory containing the atlas data files
  (`contrast-enhanced/.../pancreas.xlsx` and
  `non-contrast-enhanced/.../pancreas.xlsx`). Defaults to the program
  directory.
- `PANCREAS_LANG` — UI language: `ru` (default) or `en`.
- `PANCREAS_PORT` (or `PORT`) — server port. Defaults to `7860`.

If the data files are missing, the program prints a clear error listing
the expected paths.

## Setup

```bash
git clone https://github.com/adrenolitik/Pancreas_app.git
cd Pancreas_app
pip install -r requirements.txt
```

Place the pancreas data files from Radiomics-Atlas into the expected paths:

```
contrast-enhanced/parenchymal-organs/pancreas.xlsx
non-contrast-enhanced/parenchymal-organs/pancreas.xlsx
Patient level data.xlsx
```

(Or download them from the Radiomics-Atlas repository.)

## Run

```bash
python pancreas_app.py
```

Then open the printed URL in a browser.

## License

Apache 2.0 (program). Radiomics Atlas data is CC-BY-NC-ND 4.0.
