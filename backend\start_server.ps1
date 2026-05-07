$projectRoot = Split-Path -Parent $PSScriptRoot

if (-not $env:SPATIAL_DB_URL) {
  $env:SPATIAL_DB_URL = "sqlite:///$($projectRoot -replace '\\','/')/instance/spatial_mapping.sqlite3"
}

if (-not $env:SPATIAL_DATA_ROOT) {
  $env:SPATIAL_DATA_ROOT = Join-Path $projectRoot "data"
}

if (-not $env:SPATIAL_MODEL_ROOT) {
  $env:SPATIAL_MODEL_ROOT = Join-Path $projectRoot "model"
}

python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
