# SC2ST Spatial Mapping Database

![SC2ST database mark](docs/images/sc2st_db_mark.png)

SC2ST Spatial Mapping Database is a web platform for storing single-cell RNA sequencing and spatial transcriptomics datasets, running single-cell-to-spatial mapping models, and exploring mapped tumor microenvironment results.

The repository contains the database backend, browser frontend, model runtime entry points, documentation, and selected visual examples. Large `.h5ad` datasets and generated mapping runs are intentionally excluded from GitHub.

## Workflow Overview

![Workflow overview](docs/images/home_workflow_overview.svg)

## Main Features

- Curated dataset registry for paired scRNA-seq and spatial transcriptomics data.
- Dataset metadata display, including species, tissue, platform, and download information.
- Online spatial mapping with SC2ST and SC2ST-plus model entry points.
- Interactive result pages with mapped coordinates, CSV previews, downloads, gene pattern visualization, and cell-cell communication views.
- Documentation for database usage and SC2ST-plus model design.
- Example figures for benchmark evaluation and CRC/BRCA tumor microenvironment case studies.

## Repository Layout

```text
backend/                 FastAPI backend, static frontend, API routes, database models
model/scRNA/             SC2ST and SC2ST-plus runtime scripts
docs/images/             README and interface figures
docs/reports/            Word documentation files
examples/benchmark/      Benchmark summary figures
examples/case_study/     CRC/BRCA case-study example figures
data/                    Placeholder for local h5ad datasets, not tracked
storage/                 Runtime uploads/results, not tracked
instance/                Local SQLite database, not tracked
```

## Example Results

### SC2ST-plus Mapping Preview

![SC2ST-plus mapping](docs/images/dataset20_sc2st_plus_mapping.png)

### Gene Pattern Visualization

![Gene expression pattern](docs/images/dataset20_gene_b2m.png)

### Communication Analysis

![Communication heatmap](docs/images/dataset20_communication_heatmap.png)

### Benchmark Examples

![MERFISH benchmark](examples/benchmark/merfish_groundtruth_boxplots.png)

![Simulated ST benchmark](examples/benchmark/cellmap_figure3_pcc_rmse_only.png)

### Tumor Microenvironment Case Studies

![BRCA spatial niches](examples/case_study/fig5_11_brca_spatial_ifn_caf_tcell.png)

## Quick Start

Install dependencies:

```powershell
pip install -r requirements.txt
```

Prepare local data folders:

```powershell
New-Item -ItemType Directory -Force data, storage, instance
```

Place datasets under `data/` with this structure:

```text
data/
  dataset_name/
    scRNA.h5ad
    Spatial.h5ad
    info.txt
```

Initialize the database:

```powershell
python -m backend.scripts.init_db
```

Start the service:

```powershell
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

## Runtime Requirements

The local development environment used:

- Python 3.13
- FastAPI
- Uvicorn
- SQLAlchemy
- Scanpy
- AnnData
- PyTorch
- scikit-learn
- pandas
- matplotlib

See `requirements.txt` for installable Python dependencies.

## Data Policy

Large biological data files are not stored in this GitHub repository. Keep `.h5ad`, `.h5`, `.loom`, `.rds`, `.RData`, generated run outputs, uploads, and SQLite databases outside version control.

Recommended options for large files:

- Institutional server
- GitHub Releases
- Zenodo/Figshare
- Cloud object storage
- Local `data/` directory ignored by Git

## Documentation

- `docs/reports/Database_Usage_Guide.docx`
- `docs/reports/SC2ST_plus_Model_Description.docx`
- `docs/reports/Graph_Transformer_Model_Description.docx`

## Current Status

This release package is prepared for GitHub source-code hosting. It includes code, frontend assets, documentation, selected figures, and model entry points, but excludes large datasets and runtime artifacts.
