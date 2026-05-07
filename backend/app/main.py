from __future__ import annotations

import json
import shutil
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, selectinload

from .config import Settings
from .database import Base, make_engine, make_session_factory
from .models import Dataset, DatasetFile, EvaluationStudy, ModelArtifact, ModelRegistry, RunJob
from .services.h5ad_utils import loads_json
from .services.ingest import (
    ingest_all,
    ingest_dataset_directory,
    slugify,
    sync_model_registry,
    sync_existing_dataset_metadata,
)
from .services.model_runner import launch_run, runtime_dependencies, runtime_ready

VISIBLE_EVALUATION_TYPES: set[str] = set()
CASE_STUDY_ROOTS = {
    "crc": Path(__file__).resolve().parents[2] / "case_study" / "crc",
}


def _parse_json(raw: str | None, fallback):
    try:
        return loads_json(raw, fallback)
    except Exception:
        return fallback


def _file_url(file_id: int) -> str:
    return f"/api/files/{file_id}/download"


def _artifact_url(artifact_id: int) -> str:
    return f"/api/artifacts/{artifact_id}/download"


def _case_study_file_url(slug: str, relative_path: str) -> str:
    return f"/api/case-studies/{slug}/files/{relative_path}"


def _resolve_case_study_file(slug: str, relative_path: str) -> Path:
    root = CASE_STUDY_ROOTS.get(slug)
    if root is None:
        raise HTTPException(status_code=404, detail="Case study not found.")
    target = (root / relative_path).resolve()
    if not str(target).startswith(str(root.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Case study file not found.")
    return target


def _attach_case_file_urls(slug: str, payload):
    if isinstance(payload, dict):
        result = {}
        for key, value in payload.items():
            if key == "relative_path" and isinstance(value, str):
                result[key] = value
                result["url"] = _case_study_file_url(slug, value)
            else:
                result[key] = _attach_case_file_urls(slug, value)
        return result
    if isinstance(payload, list):
        return [_attach_case_file_urls(slug, item) for item in payload]
    return payload


def _ensure_schema(engine) -> None:
    Base.metadata.create_all(bind=engine)
    with engine.begin() as connection:
        table_info = connection.exec_driver_sql("PRAGMA table_info(datasets)").all()
        if not table_info:
            return
        existing = {row[1] for row in table_info}
        required = {
            "species": "ALTER TABLE datasets ADD COLUMN species VARCHAR(128)",
            "tissue": "ALTER TABLE datasets ADD COLUMN tissue VARCHAR(256)",
            "platform": "ALTER TABLE datasets ADD COLUMN platform VARCHAR(128)",
        }
        for name, statement in required.items():
            if name not in existing:
                connection.execute(text(statement))


def _purge_run_history(session: Session, settings: Settings) -> None:
    db_runs = session.scalars(
        select(RunJob).options(selectinload(RunJob.artifacts))
    ).all()
    for run in db_runs:
        session.delete(run)
    session.commit()

    runs_root = settings.runs_root.resolve()
    if runs_root.exists():
        shutil.rmtree(runs_root, ignore_errors=True)
    runs_root.mkdir(parents=True, exist_ok=True)


def serialize_dataset(dataset: Dataset) -> dict:
    file_payloads = []
    summary_by_role: dict[str, dict] = {}
    for item in sorted(dataset.files, key=lambda file: file.role):
        summary = item.summary
        summary_payload = _parse_json(summary.summary_json if summary else None, {})
        payload = {
            "id": item.id,
            "role": item.role,
            "filename": item.filename,
            "relative_path": item.relative_path,
            "size_bytes": item.size_bytes,
            "download_url": _file_url(item.id),
            "summary": summary_payload,
        }
        file_payloads.append(payload)
        summary_by_role[item.role] = payload

    return {
        "id": dataset.id,
        "slug": dataset.slug,
        "name": dataset.name,
        "description": dataset.description,
        "species": dataset.species,
        "tissue": dataset.tissue,
        "platform": dataset.platform,
        "source_type": dataset.source_type,
        "source_dir": dataset.source_dir,
        "is_user_upload": dataset.is_user_upload,
        "created_at": dataset.created_at.isoformat(),
        "updated_at": dataset.updated_at.isoformat(),
        "files": file_payloads,
        "scrna_summary": summary_by_role.get("scrna", {}).get("summary"),
        "spatial_summary": summary_by_role.get("spatial", {}).get("summary"),
    }


def serialize_artifact(artifact: ModelArtifact) -> dict:
    return {
        "id": artifact.id,
        "artifact_type": artifact.artifact_type,
        "label": artifact.label,
        "relative_path": artifact.relative_path,
        "size_bytes": artifact.size_bytes,
        "download_url": _artifact_url(artifact.id),
    }


def serialize_evaluation(evaluation: EvaluationStudy) -> dict:
    return {
        "id": evaluation.id,
        "slug": evaluation.slug,
        "evaluation_type": evaluation.evaluation_type,
        "name": evaluation.name,
        "dataset_label": evaluation.dataset_label,
        "relative_path": evaluation.relative_path,
        "summary": _parse_json(evaluation.summary_json, {}),
        "metrics": [
            {
                "metric_name": metric.metric_name,
                "metric_value": metric.metric_value,
                "label": metric.label,
                "gene": metric.gene,
                "context": _parse_json(metric.context_json, None),
            }
            for metric in sorted(
                evaluation.metrics,
                key=lambda item: (item.metric_name, item.label or "", item.gene or ""),
            )
        ],
        "artifacts": [serialize_artifact(artifact) for artifact in evaluation.artifacts],
    }


def serialize_model(model: ModelRegistry) -> dict:
    return {
        "id": model.id,
        "slug": model.slug,
        "name": model.name,
        "version": model.version,
        "description": model.description,
        "entrypoint_path": model.entrypoint_path,
        "run_command_template": model.run_command_template,
        "source_dir": model.source_dir,
        "status": model.status,
        "artifacts": [
            serialize_artifact(artifact)
            for artifact in sorted(model.artifacts, key=lambda item: (item.artifact_type, item.label))
        ],
        "evaluations": [],
    }


def serialize_run(run: RunJob) -> dict:
    return {
        "id": run.id,
        "status": run.status,
        "dataset_id": run.dataset_id,
        "dataset_name": run.dataset.name if run.dataset else None,
        "model_id": run.model_id,
        "model_name": run.model.name if run.model else None,
        "work_dir": run.work_dir,
        "command": run.command,
        "parameters": _parse_json(run.parameters_json, {}),
        "error_message": run.error_message,
        "stdout_path": run.stdout_path,
        "stderr_path": run.stderr_path,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "created_at": run.created_at.isoformat(),
        "updated_at": run.updated_at.isoformat(),
        "artifacts": [
            serialize_artifact(artifact)
            for artifact in sorted(run.artifacts, key=lambda item: (item.artifact_type, item.label))
        ],
    }


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    settings = custom_settings or Settings.from_env()
    settings.ensure_directories()
    engine = make_engine(settings.database_url)
    _ensure_schema(engine)
    session_factory = make_session_factory(engine)
    static_dir = Path(__file__).resolve().parent / "static"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _ensure_schema(engine)
        with session_factory() as session:
            _purge_run_history(session, settings)
            fivefold_evaluations = session.scalars(
                select(EvaluationStudy)
                .options(
                    selectinload(EvaluationStudy.metrics),
                    selectinload(EvaluationStudy.artifacts),
                )
                .where(EvaluationStudy.evaluation_type == "five_fold")
            ).all()
            for evaluation in fivefold_evaluations:
                session.delete(evaluation)
            session.commit()
            dataset_count = session.scalar(select(func.count(Dataset.id))) or 0
            if dataset_count == 0:
                ingest_all(session, settings)
            else:
                sync_existing_dataset_metadata(session, settings)
                sync_model_registry(session, settings)
        app.state.run_sessions = {}
        yield

    app = FastAPI(
        title="Single-Cell Spatial Mapping Database",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.SessionLocal = session_factory
    app.state.run_sessions = {}
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    def session_run_ids(ui_session_id: str | None) -> list[int]:
        if not ui_session_id:
            return []
        return sorted(
            run_id
            for run_id, session_id in app.state.run_sessions.items()
            if session_id == ui_session_id
        )

    def get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(static_dir / "index.html")

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "database_url": settings.database_url,
            "runtime_ready": runtime_ready(),
            "dependencies": runtime_dependencies(),
        }

    @app.post("/api/admin/reindex")
    def reindex(db: Session = Depends(get_db)):
        return ingest_all(db, settings)

    @app.get("/api/overview")
    def overview(
        ui_session_id: str | None = Header(default=None, alias="X-UI-Session-ID"),
        db: Session = Depends(get_db),
    ):
        datasets = db.scalars(
            select(Dataset)
            .options(
                selectinload(Dataset.files).selectinload(DatasetFile.summary),
            )
            .order_by(Dataset.name)
        ).all()
        models = db.scalars(
            select(ModelRegistry).options(
                selectinload(ModelRegistry.artifacts),
            )
        ).all()
        session_ids = session_run_ids(ui_session_id)
        session_runs = []
        if session_ids:
            session_runs = db.scalars(
                select(RunJob).where(RunJob.id.in_(session_ids))
            ).all()

        total_scrna_cells = 0
        total_spatial_spots = 0
        user_upload_count = 0
        for dataset in datasets:
            if dataset.is_user_upload:
                user_upload_count += 1
            for file in dataset.files:
                if not file.summary:
                    continue
                if file.role == "scrna" and file.summary.n_obs:
                    total_scrna_cells += file.summary.n_obs
                if file.role == "spatial" and file.summary.n_obs:
                    total_spatial_spots += file.summary.n_obs

        return {
            "dataset_count": len(datasets),
            "curated_dataset_count": len(datasets) - user_upload_count,
            "user_upload_count": user_upload_count,
            "model_count": len(models),
            "evaluation_count": 0,
            "run_count": len(session_runs),
            "total_scrna_cells": total_scrna_cells,
            "total_spatial_spots": total_spatial_spots,
            "runtime_ready": runtime_ready(),
            "dependencies": runtime_dependencies(),
        }

    @app.get("/api/datasets")
    def list_datasets(db: Session = Depends(get_db)):
        datasets = db.scalars(
            select(Dataset)
            .options(
                selectinload(Dataset.files).selectinload(DatasetFile.summary),
            )
            .order_by(Dataset.name)
        ).all()
        return [serialize_dataset(item) for item in datasets]

    @app.get("/api/datasets/{dataset_id}")
    def dataset_detail(dataset_id: int, db: Session = Depends(get_db)):
        dataset = db.scalar(
            select(Dataset)
            .options(
                selectinload(Dataset.files).selectinload(DatasetFile.summary),
            )
            .where(Dataset.id == dataset_id)
        )
        if dataset is None:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        return serialize_dataset(dataset)

    @app.get("/api/models")
    def list_models(db: Session = Depends(get_db)):
        models = db.scalars(
            select(ModelRegistry)
            .options(
                selectinload(ModelRegistry.artifacts),
            )
            .order_by(ModelRegistry.name)
        ).all()
        return [serialize_model(item) for item in models]

    @app.get("/api/models/{model_id}")
    def model_detail(model_id: int, db: Session = Depends(get_db)):
        model = db.scalar(
            select(ModelRegistry)
            .options(
                selectinload(ModelRegistry.artifacts),
            )
            .where(ModelRegistry.id == model_id)
        )
        if model is None:
            raise HTTPException(status_code=404, detail="Model not found.")
        return serialize_model(model)

    @app.get("/api/evaluations")
    def list_evaluations(db: Session = Depends(get_db)):
        return []

    @app.get("/api/case-studies/{slug}")
    def case_study_payload(slug: str):
        root = CASE_STUDY_ROOTS.get(slug)
        if root is None:
            raise HTTPException(status_code=404, detail="Case study not found.")
        summary_path = root / "results" / "reports" / f"{slug}_case_study_frontend.json"
        if not summary_path.exists():
            raise HTTPException(status_code=404, detail="Case study summary is not available.")
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        payload["available_files"] = sorted(
            str(path.relative_to(root)).replace("\\", "/")
            for path in (root / "results").rglob("*")
            if path.is_file()
        )
        return _attach_case_file_urls(slug, payload)

    @app.get("/api/case-studies/{slug}/files/{relative_path:path}")
    def case_study_file(slug: str, relative_path: str):
        file_path = _resolve_case_study_file(slug, relative_path)
        return FileResponse(file_path, filename=file_path.name)

    @app.get("/api/runs")
    def list_runs(
        ui_session_id: str | None = Header(default=None, alias="X-UI-Session-ID"),
        db: Session = Depends(get_db),
    ):
        ids = session_run_ids(ui_session_id)
        if not ids:
            return []
        runs = db.scalars(
            select(RunJob)
            .options(
                selectinload(RunJob.dataset),
                selectinload(RunJob.model),
                selectinload(RunJob.artifacts),
            )
            .where(RunJob.id.in_(ids))
            .order_by(RunJob.created_at.desc())
        ).all()
        return [serialize_run(item) for item in runs]

    @app.get("/api/runs/{run_id}")
    def run_detail(
        run_id: int,
        ui_session_id: str | None = Header(default=None, alias="X-UI-Session-ID"),
        db: Session = Depends(get_db),
    ):
        if run_id not in session_run_ids(ui_session_id):
            raise HTTPException(status_code=404, detail="Run not found.")
        run = db.scalar(
            select(RunJob)
            .options(
                selectinload(RunJob.dataset),
                selectinload(RunJob.model),
                selectinload(RunJob.artifacts),
            )
            .where(RunJob.id == run_id)
        )
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        return serialize_run(run)

    @app.post("/api/uploads/datasets")
    def upload_dataset(
        name: str = Form(...),
        description: str = Form(""),
        scrna_file: UploadFile = File(...),
        spatial_file: UploadFile = File(...),
        db: Session = Depends(get_db),
    ):
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dataset_dir = settings.uploads_root / f"{timestamp}-{slugify(name)}"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        sc_path = dataset_dir / "scRNA.h5ad"
        spatial_path = dataset_dir / "Spatial.h5ad"
        with sc_path.open("wb") as handle:
            shutil.copyfileobj(scrna_file.file, handle)
        with spatial_path.open("wb") as handle:
            shutil.copyfileobj(spatial_file.file, handle)

        dataset = ingest_dataset_directory(
            db,
            settings,
            dataset_dir,
            name_override=name,
            description=description or f"User uploaded dataset {name}.",
            source_type="user_upload",
            is_user_upload=True,
        )
        db.commit()
        db.refresh(dataset)
        dataset = db.scalar(
            select(Dataset)
            .options(
                selectinload(Dataset.files).selectinload(DatasetFile.summary),
                selectinload(Dataset.runs),
            )
            .where(Dataset.id == dataset.id)
        )
        return serialize_dataset(dataset)

    @app.post("/api/runs")
    def create_run(
        dataset_id: int = Form(...),
        model_id: int | None = Form(None),
        epochs: int = Form(400),
        batch_size: int = Form(512),
        lr: float = Form(2e-4),
        ui_session_id: str | None = Header(default=None, alias="X-UI-Session-ID"),
        db: Session = Depends(get_db),
    ):
        dataset = db.get(Dataset, dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail="Dataset not found.")

        if model_id is None:
            model = db.scalar(select(ModelRegistry).order_by(ModelRegistry.id))
        else:
            model = db.get(ModelRegistry, model_id)
        if model is None:
            raise HTTPException(status_code=404, detail="Model not found.")

        work_dir = settings.runs_root / f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{dataset.slug}"
        run = RunJob(
            dataset_id=dataset.id,
            model_id=model.id,
            status="queued",
            work_dir=str(work_dir.resolve()),
            parameters_json=json.dumps(
                {"epochs": epochs, "batch_size": batch_size, "lr": lr},
                ensure_ascii=False,
                sort_keys=True,
            ),
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        app.state.run_sessions[run.id] = ui_session_id or f"anonymous-session-{run.id}"
        launch_run(session_factory, settings, run.id)

        run = db.scalar(
            select(RunJob)
            .options(
                selectinload(RunJob.dataset),
                selectinload(RunJob.model),
                selectinload(RunJob.artifacts),
            )
            .where(RunJob.id == run.id)
        )
        return serialize_run(run)

    @app.get("/api/files/{file_id}/download")
    def download_file(file_id: int, db: Session = Depends(get_db)):
        file_record = db.get(DatasetFile, file_id)
        if file_record is None or not Path(file_record.absolute_path).exists():
            raise HTTPException(status_code=404, detail="File not found.")
        return FileResponse(file_record.absolute_path, filename=file_record.filename)

    @app.get("/api/artifacts/{artifact_id}/download")
    def download_artifact(artifact_id: int, db: Session = Depends(get_db)):
        artifact = db.get(ModelArtifact, artifact_id)
        if artifact is None or not Path(artifact.absolute_path).exists():
            raise HTTPException(status_code=404, detail="Artifact not found.")
        return FileResponse(artifact.absolute_path, filename=Path(artifact.absolute_path).name)

    return app


app = create_app()
