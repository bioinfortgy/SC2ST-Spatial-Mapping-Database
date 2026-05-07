# Deployment Guide

This project can be deployed locally, on a lab workstation, or on a server with Python and sufficient memory for `.h5ad` processing.

## 1. Create Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

If GPU mapping is required, install a PyTorch build compatible with the CUDA version on the target machine.

## 2. Prepare Data

Create local runtime folders:

```powershell
New-Item -ItemType Directory -Force data, storage, instance
```

Dataset folders should contain:

```text
data/
  example_dataset/
    scRNA.h5ad
    Spatial.h5ad
    info.txt
```

Suggested `info.txt` fields:

```text
species: Human
tissue: Breast cancer
platform: 10x Visium
description: Example paired scRNA-seq and spatial transcriptomics dataset
```

## 3. Initialize Database

```powershell
python -m backend.scripts.init_db
```

This creates or refreshes the local SQLite database under `instance/`.

## 4. Start Web Service

Local access:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

LAN/server access:

```powershell
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Then open:

```text
http://127.0.0.1:8000
```

or:

```text
http://<server-ip>:8000
```

## 5. Environment Variables

Optional variables:

```powershell
$env:SPATIAL_DB_URL = "sqlite:///E:/data/instance/spatial_mapping.sqlite3"
$env:SPATIAL_DATA_ROOT = "E:\data\data"
$env:SPATIAL_MODEL_ROOT = "E:\data\model"
$env:SPATIAL_STORAGE_ROOT = "E:\data\storage"
```

## 6. Health Check

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

Expected fields:

- `status: ok`
- `runtime_ready: true`
- available versions for `scanpy`, `anndata`, `torch`, `sklearn`, and `matplotlib`

## 7. GitHub Upload Notes

Do not upload:

- `.h5ad`, `.h5`, `.loom`
- `storage/runs`
- uploaded user data
- SQLite databases in `instance/`
- benchmark cache files
- Python cache folders

The included `.gitignore` already excludes these files.
