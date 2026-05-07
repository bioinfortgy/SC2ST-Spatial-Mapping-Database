$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not $env:SPATIAL_DB_URL) {
  $env:SPATIAL_DB_URL = "sqlite:///$($projectRoot -replace '\\','/')/instance/spatial_mapping.sqlite3"
}

if (-not $env:SPATIAL_DATA_ROOT) {
  $env:SPATIAL_DATA_ROOT = Join-Path $projectRoot "data"
}

if (-not $env:SPATIAL_MODEL_ROOT) {
  $env:SPATIAL_MODEL_ROOT = Join-Path $projectRoot "model"
}

if (-not $env:SPATIAL_STORAGE_ROOT) {
  $env:SPATIAL_STORAGE_ROOT = Join-Path $projectRoot "storage"
}

Set-Location $projectRoot
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
