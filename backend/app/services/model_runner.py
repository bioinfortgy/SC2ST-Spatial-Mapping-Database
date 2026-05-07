from __future__ import annotations

import importlib
import importlib.metadata
import json
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from ..config import Settings
from ..models import DatasetFile, ModelArtifact, ModelRegistry, RunJob
from .result_analysis import generate_result_analyses


REQUIRED_RUNTIME_MODULES = ("scanpy", "anndata", "torch", "sklearn", "matplotlib")
RUNTIME_DISTRIBUTIONS = {
    "scanpy": "scanpy",
    "anndata": "anndata",
    "torch": "torch",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
}
ACTIVE_THREADS: dict[int, threading.Thread] = {}


def runtime_dependencies() -> dict[str, dict[str, str | bool]]:
    result: dict[str, dict[str, str | bool]] = {}
    for module_name in REQUIRED_RUNTIME_MODULES:
        try:
            importlib.import_module(module_name)
            result[module_name] = {
                "available": True,
                "version": importlib.metadata.version(
                    RUNTIME_DISTRIBUTIONS.get(module_name, module_name)
                ),
            }
        except Exception as exc:
            result[module_name] = {"available": False, "error": str(exc)}
    return result


def runtime_ready() -> bool:
    deps = runtime_dependencies()
    return all(item["available"] for item in deps.values())


def launch_run(session_factory: sessionmaker, settings: Settings, run_id: int) -> None:
    worker = threading.Thread(
        target=_execute_run,
        args=(session_factory, settings, run_id),
        daemon=True,
        name=f"run-job-{run_id}",
    )
    ACTIVE_THREADS[run_id] = worker
    worker.start()


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _append_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(content)


def _register_run_artifact(
    session: Session,
    settings: Settings,
    run: RunJob,
    artifact_path: Path,
    artifact_type: str,
    artifact_label: str | None = None,
) -> None:
    if not artifact_path.exists():
        return
    artifact = session.scalar(
        select(ModelArtifact).where(
            ModelArtifact.absolute_path == str(artifact_path.resolve())
        )
    )
    if artifact is None:
        artifact = ModelArtifact(
            absolute_path=str(artifact_path.resolve()),
            run=run,
            model_id=run.model_id,
            artifact_type=artifact_type,
            label=artifact_path.name,
        )
        session.add(artifact)
    artifact.run = run
    artifact.model_id = run.model_id
    artifact.artifact_type = artifact_type
    artifact.label = artifact_label or artifact_path.name
    try:
        artifact.relative_path = str(artifact_path.resolve().relative_to(settings.project_root))
    except ValueError:
        artifact.relative_path = str(artifact_path.resolve())
    artifact.size_bytes = artifact_path.stat().st_size


def _execute_run(session_factory: sessionmaker, settings: Settings, run_id: int) -> None:
    session: Session = session_factory()
    try:
        run = session.get(RunJob, run_id)
        if run is None:
            return

        model = session.get(ModelRegistry, run.model_id)
        if model is None or not model.entrypoint_path:
            run.status = "failed"
            run.error_message = "Model entrypoint is not registered."
            session.commit()
            return

        dataset_files = session.scalars(
            select(DatasetFile).where(DatasetFile.dataset_id == run.dataset_id)
        ).all()
        file_map = {item.role: item for item in dataset_files}
        spatial_file = file_map.get("spatial")
        scrna_file = file_map.get("scrna")
        if spatial_file is None or scrna_file is None:
            run.status = "failed"
            run.error_message = "Dataset is missing scRNA or Spatial h5ad files."
            session.commit()
            return

        work_dir = Path(run.work_dir or settings.runs_root / f"run-{run.id:04d}")
        work_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = work_dir / "stdout.log"
        stderr_path = work_dir / "stderr.log"
        params = json.loads(run.parameters_json or "{}")

        run.work_dir = str(work_dir.resolve())
        run.stdout_path = str(stdout_path.resolve())
        run.stderr_path = str(stderr_path.resolve())
        run.started_at = datetime.now(timezone.utc)
        run.status = "running"
        session.commit()

        dependencies = runtime_dependencies()
        if not all(item["available"] for item in dependencies.values()):
            run.status = "failed"
            run.finished_at = datetime.now(timezone.utc)
            run.error_message = "Model runtime dependencies are missing."
            _write_text(stdout_path, "")
            _write_text(stderr_path, json.dumps(dependencies, ensure_ascii=False, indent=2))
            _register_run_artifact(session, settings, run, stdout_path, "log")
            _register_run_artifact(session, settings, run, stderr_path, "log")
            session.commit()
            return

        command = [
            sys.executable,
            model.entrypoint_path,
            "--source",
            spatial_file.absolute_path,
            "--target",
            scrna_file.absolute_path,
            "--epochs",
            str(params.get("epochs", 400)),
            "--batch_size",
            str(params.get("batch_size", 512)),
            "--lr",
            str(params.get("lr", 2e-4)),
        ]
        if model.slug == "graph-transformer-spatial-mapper":
            command.append("--skip_ablation")
        run.command = " ".join(command)
        session.commit()

        completed = subprocess.run(
            command,
            cwd=work_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        _write_text(stdout_path, completed.stdout or "")
        _write_text(stderr_path, completed.stderr or "")

        run.finished_at = datetime.now(timezone.utc)
        if completed.returncode == 0:
            run.status = "completed"
            run.error_message = None
            for artifact_name, artifact_type, artifact_label in (
                ("visium_with_predicted_spatial.h5ad", "result_h5ad", "Mapped result h5ad"),
                ("sc_celltype_spatial.png", "image", "Mapped cell type distribution"),
                ("sc_spatial.png", "image", "Mapped cell scatter"),
                (
                    "interpretability_gene_importance.csv",
                    "interpretability_table",
                    "Interpretability gene importance",
                ),
                (
                    "interpretability_top_genes.png",
                    "interpretability_plot",
                    "Interpretability top genes",
                ),
                (
                    "interpretability_spatial_attention.png",
                    "interpretability_plot",
                    "Interpretability spatial attention",
                ),
                ("stdout.log", "log", "Run stdout log"),
                ("stderr.log", "log", "Run stderr log"),
            ):
                _register_run_artifact(
                    session,
                    settings,
                    run,
                    work_dir / artifact_name,
                    artifact_type,
                    artifact_label,
                )

            try:
                analysis_artifacts = generate_result_analyses(
                    session,
                    run.model_id,
                    work_dir / "visium_with_predicted_spatial.h5ad",
                    work_dir / "analysis",
                )
                for artifact_path, artifact_type, artifact_label in analysis_artifacts:
                    _register_run_artifact(
                        session,
                        settings,
                        run,
                        artifact_path,
                        artifact_type,
                        artifact_label,
                    )
            except Exception as exc:
                _append_text(
                    stderr_path,
                    f"\n[analysis-warning] Post-run analysis generation failed: {exc}\n",
                )
        else:
            run.status = "failed"
            run.error_message = (
                completed.stderr.strip() or "Spatial mapping subprocess exited with errors."
            )
            _register_run_artifact(session, settings, run, stdout_path, "log", "Run stdout log")
            _register_run_artifact(session, settings, run, stderr_path, "log", "Run stderr log")
        session.commit()
    finally:
        ACTIVE_THREADS.pop(run_id, None)
        session.close()
