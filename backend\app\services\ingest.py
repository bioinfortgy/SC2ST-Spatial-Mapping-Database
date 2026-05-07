from __future__ import annotations

import csv
import re
import statistics
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ..config import Settings
from ..models import (
    Dataset,
    DatasetFile,
    EvaluationMetric,
    EvaluationStudy,
    H5adSummary,
    ModelArtifact,
    ModelRegistry,
)
from .h5ad_utils import dumps_json, summarize_h5ad


SPECIES_HINTS = {"human", "mouse", "zebrafish", "rat", "pig", "monkey", "macaque"}


def slugify(value: str) -> str:
    cleaned = []
    for char in value.lower():
        if char.isalnum():
            cleaned.append(char)
        elif cleaned and cleaned[-1] != "-":
            cleaned.append("-")
    slug = "".join(cleaned).strip("-")
    return slug or "item"


def _unique_slug(session: Session, base_slug: str) -> str:
    slug = base_slug
    index = 1
    while session.scalar(select(Dataset.id).where(Dataset.slug == slug)) is not None:
        slug = f"{base_slug}-{index}"
        index += 1
    return slug


def _relative_path(settings: Settings, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(settings.project_root))
    except ValueError:
        return str(path.resolve())


def _upsert_dataset(
    session: Session,
    settings: Settings,
    dataset_dir: Path,
    *,
    name: str,
    description: str,
    species: str | None,
    tissue: str | None,
    platform: str | None,
    source_type: str,
    is_user_upload: bool,
) -> Dataset:
    source_dir = _relative_path(settings, dataset_dir)
    dataset = session.scalar(select(Dataset).where(Dataset.source_dir == source_dir))
    if dataset is None:
        dataset = Dataset(slug=_unique_slug(session, slugify(name)), name=name)
        session.add(dataset)
    dataset.description = description
    dataset.species = species
    dataset.tissue = tissue
    dataset.platform = platform
    dataset.source_type = source_type
    dataset.source_dir = source_dir
    dataset.is_user_upload = is_user_upload
    session.flush()
    return dataset


def _read_text(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def _normalize_platform(value: str | None) -> str | None:
    if not value:
        return None
    compact = re.sub(r"\s+", " ", value.strip())
    lower = compact.lower()
    if "vsium" in lower:
        return "10X Visium"
    if "10x visium" in lower:
        return "10X Visium"
    if "slide-seq" in lower:
        return "Slide-seq"
    if "seqfish+" in lower:
        return "seqFISH+"
    if lower == "st":
        return "ST"
    return compact


def _split_species_and_tissue(value: str | None) -> tuple[str | None, str | None]:
    if not value:
        return None, None
    compact = re.sub(r"\s+", " ", value.strip())
    if not compact:
        return None, None
    tokens = compact.split(" ")
    head = tokens[0].lower()
    if head in SPECIES_HINTS:
        species = tokens[0]
        tissue = " ".join(tokens[1:]).strip() or None
        return species, tissue
    return compact, None


def read_dataset_info(dataset_dir: Path) -> dict[str, str | None]:
    info_path = dataset_dir / "info.txt"
    result = {"species": None, "tissue": None, "platform": None}
    if not info_path.exists():
        return result

    text = _read_text(info_path)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        normalized = line.replace("：", ":")
        if ":" not in normalized:
            continue
        key, value = normalized.split(":", 1)
        key = key.strip().lower()
        value = re.sub(r"\s+", " ", value.strip())
        if not value:
            continue
        if key == "species":
            species, tissue = _split_species_and_tissue(value)
            result["species"] = species
            result["tissue"] = tissue
        elif key == "tissue":
            result["tissue"] = value
        elif key == "platform":
            result["platform"] = _normalize_platform(value)

    return result


def sync_existing_dataset_metadata(session: Session, settings: Settings) -> int:
    datasets = session.scalars(select(Dataset).order_by(Dataset.id)).all()
    updated = 0
    for dataset in datasets:
        if not dataset.source_dir:
            continue
        dataset_dir = Path(dataset.source_dir)
        if not dataset_dir.is_absolute():
            dataset_dir = settings.project_root / dataset_dir
        metadata = read_dataset_info(dataset_dir)
        if (
            dataset.species != metadata["species"]
            or dataset.tissue != metadata["tissue"]
            or dataset.platform != metadata["platform"]
        ):
            dataset.species = metadata["species"]
            dataset.tissue = metadata["tissue"]
            dataset.platform = metadata["platform"]
            updated += 1
    if updated:
        session.commit()
    return updated


def _upsert_file_with_summary(
    session: Session,
    settings: Settings,
    dataset: Dataset,
    role: str,
    file_path: Path,
) -> DatasetFile:
    existing = session.scalar(
        select(DatasetFile)
        .options(selectinload(DatasetFile.summary))
        .where(DatasetFile.absolute_path == str(file_path.resolve()))
    )
    if existing is None:
        existing = DatasetFile(dataset_id=dataset.id, role=role, filename=file_path.name)
        session.add(existing)
    existing.dataset_id = dataset.id
    existing.role = role
    existing.file_type = file_path.suffix.lstrip(".") or "file"
    existing.filename = file_path.name
    existing.absolute_path = str(file_path.resolve())
    existing.relative_path = _relative_path(settings, file_path)
    existing.size_bytes = file_path.stat().st_size
    session.flush()

    summary_payload = summarize_h5ad(file_path)
    if existing.summary is None:
        existing.summary = H5adSummary(file_id=existing.id)
    existing.summary.n_obs = summary_payload["n_obs"]
    existing.summary.n_vars = summary_payload["n_vars"]
    existing.summary.matrix_storage = summary_payload["matrix_storage"]
    existing.summary.obs_columns_json = dumps_json(summary_payload["obs_columns"])
    existing.summary.var_columns_json = dumps_json(summary_payload["var_columns"])
    existing.summary.obsm_keys_json = dumps_json(summary_payload["obsm_keys"])
    existing.summary.uns_keys_json = dumps_json(summary_payload["uns_keys"])
    existing.summary.annotation_columns_json = dumps_json(
        summary_payload["annotation_columns"]
    )
    existing.summary.coordinate_columns_json = dumps_json(
        summary_payload["coordinate_columns"]
    )
    existing.summary.summary_json = dumps_json(summary_payload)
    return existing


def ingest_dataset_directory(
    session: Session,
    settings: Settings,
    dataset_dir: Path,
    *,
    name_override: str | None = None,
    description: str | None = None,
    source_type: str = "local_seed",
    is_user_upload: bool = False,
) -> Dataset:
    name = name_override or dataset_dir.name
    metadata = read_dataset_info(dataset_dir)
    dataset = _upsert_dataset(
        session,
        settings,
        dataset_dir,
        name=name,
        description=description or f"Imported from {dataset_dir.name}.",
        species=metadata["species"],
        tissue=metadata["tissue"],
        platform=metadata["platform"],
        source_type=source_type,
        is_user_upload=is_user_upload,
    )

    for role, filename in (("scrna", "scRNA.h5ad"), ("spatial", "Spatial.h5ad")):
        file_path = dataset_dir / filename
        if file_path.exists():
            _upsert_file_with_summary(session, settings, dataset, role, file_path)

    session.flush()
    return dataset


def _upsert_model_record(
    session: Session,
    settings: Settings,
    *,
    slug: str,
    slug_aliases: tuple[str, ...] = (),
    name: str,
    version: str,
    description: str,
    entrypoint: Path,
    run_command_template: str,
    source_dir: Path,
) -> ModelRegistry:
    slug_candidates = (slug, *slug_aliases)
    model = session.scalar(select(ModelRegistry).where(ModelRegistry.slug.in_(slug_candidates)))
    if model is None:
        model = ModelRegistry(slug=slug, name=name)
        session.add(model)
    else:
        model.slug = slug
    model.name = name
    model.version = version
    model.description = description
    model.entrypoint_path = str(entrypoint.resolve()) if entrypoint.exists() else None
    model.run_command_template = run_command_template
    model.source_dir = _relative_path(settings, source_dir)
    model.status = "ready" if entrypoint.exists() else "missing_entrypoint"
    session.flush()
    return model


def _upsert_baseline_model(session: Session, settings: Settings) -> ModelRegistry:
    entrypoint = settings.model_root / "scRNA" / "spatial_mapping.py"
    model = _upsert_model_record(
        session,
        settings,
        slug="spatial-mapping-model",
        name="Baseline Residual Mapper",
        version="v1",
        description=(
            "Residual MLP based single-cell spatial mapper used as the baseline model "
            "for the database."
        ),
        entrypoint=entrypoint,
        run_command_template=(
            "python model/scRNA/spatial_mapping.py --source <Spatial.h5ad> --target <scRNA.h5ad>"
        ),
        source_dir=settings.model_root / "scRNA",
    )
    _upsert_artifact(
        session,
        settings,
        artifact_type="script",
        label="Baseline spatial mapping entrypoint",
        path=entrypoint,
        model=model,
    )
    _upsert_artifact(
        session,
        settings,
        artifact_type="script",
        label="Baseline batch execution helper",
        path=settings.model_root / "scRNA" / "run_spatial_mapping.sh",
        model=model,
    )
    return model


def _upsert_graph_transformer_model(session: Session, settings: Settings) -> ModelRegistry:
    entrypoint = settings.model_root / "scRNA" / "graph_transformer_spatial_mapping.py"
    model = _upsert_model_record(
        session,
        settings,
        slug="graph-transformer-spatial-mapper",
        name="Graph Transformer Mapper",
        version="v2",
        description=(
            "Graph transformer based spatial mapper with graph context, adaptive fusion, "
            "cross-attention decoding, ablation outputs, and interpretability analysis."
        ),
        entrypoint=entrypoint,
        run_command_template=(
            "python model/scRNA/graph_transformer_spatial_mapping.py "
            "--source <Spatial.h5ad> --target <scRNA.h5ad>"
        ),
        source_dir=settings.model_root / "scRNA",
    )
    for label, path in (
        ("Graph transformer mapping entrypoint", entrypoint),
        (
            "Graph transformer ablation helper",
            settings.model_root / "scRNA" / "graph_transformer_ablation.py",
        ),
    ):
        _upsert_artifact(
            session,
            settings,
            artifact_type="script",
            label=label,
            path=path,
            model=model,
        )
    return model


def _upsert_sc2st_plus_model(session: Session, settings: Settings) -> ModelRegistry:
    entrypoint = settings.model_root / "scRNA" / "sc2st_plus_runtime.py"
    model = _upsert_model_record(
        session,
        settings,
        slug="sc2st-plus-spatial-mapper",
        slug_aliases=("hybrid-dual-head-spatial-mapper",),
        name="SC2ST-plus",
        version="v4",
        description=(
            "Current SC2ST-plus mapper with OMNI backbone, marker-aware refinement, "
            "cell-type prior adjustment, composition-aware spot decoding, and built-in "
            "interpretability outputs."
        ),
        entrypoint=entrypoint,
        run_command_template=(
            "python model/scRNA/sc2st_plus_runtime.py "
            "--source <Spatial.h5ad> --target <scRNA.h5ad>"
        ),
        source_dir=settings.model_root / "scRNA",
    )
    _upsert_artifact(
        session,
        settings,
        artifact_type="script",
        label="SC2ST-plus runtime entrypoint",
        path=entrypoint,
        model=model,
    )
    return model


def sync_model_registry(session: Session, settings: Settings) -> dict[str, int]:
    baseline_model = _upsert_baseline_model(session, settings)
    graph_model = _upsert_graph_transformer_model(session, settings)
    plus_model = _upsert_sc2st_plus_model(session, settings)
    _purge_evaluation_type(session, "five_fold")
    crossdata_count = _upsert_crossdata_evaluations(session, settings, baseline_model)
    session.commit()
    return {
        "models": 3 if baseline_model and graph_model and plus_model else 0,
        "crossdata_evaluations": crossdata_count,
    }


def _upsert_artifact(
    session: Session,
    settings: Settings,
    *,
    artifact_type: str,
    label: str,
    path: Path,
    model: ModelRegistry | None = None,
    evaluation: EvaluationStudy | None = None,
) -> None:
    if not path.exists():
        return
    absolute_path = str(path.resolve())
    artifact = session.scalar(
        select(ModelArtifact).where(ModelArtifact.absolute_path == absolute_path)
    )
    if artifact is None:
        artifact = ModelArtifact(absolute_path=absolute_path, label=label)
        session.add(artifact)
    artifact.model = model
    artifact.evaluation = evaluation
    artifact.artifact_type = artifact_type
    artifact.label = label
    artifact.relative_path = _relative_path(settings, path)
    artifact.size_bytes = path.stat().st_size


def _reset_evaluation_details(evaluation: EvaluationStudy, session: Session) -> None:
    for metric in list(evaluation.metrics):
        session.delete(metric)
    for artifact in list(evaluation.artifacts):
        session.delete(artifact)
    session.flush()


def _purge_evaluation_type(session: Session, evaluation_type: str) -> None:
    evaluations = session.scalars(
        select(EvaluationStudy)
        .options(
            selectinload(EvaluationStudy.metrics),
            selectinload(EvaluationStudy.artifacts),
        )
        .where(EvaluationStudy.evaluation_type == evaluation_type)
    ).all()
    for evaluation in evaluations:
        session.delete(evaluation)
    session.flush()


def _parse_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _upsert_fivefold_evaluations(
    session: Session, settings: Settings, model: ModelRegistry
) -> int:
    base_dir = settings.model_root / "cv" / "5fold"
    if not base_dir.exists():
        return 0

    imported = 0
    for study_dir in sorted(path for path in base_dir.iterdir() if path.is_dir()):
        csv_path = study_dir / "cv_results.csv"
        if not csv_path.exists():
            continue
        slug = f"fivefold-{slugify(study_dir.name)}"
        evaluation = session.scalar(
            select(EvaluationStudy)
            .options(
                selectinload(EvaluationStudy.metrics),
                selectinload(EvaluationStudy.artifacts),
            )
            .where(EvaluationStudy.slug == slug)
        )
        if evaluation is None:
            evaluation = EvaluationStudy(
                slug=slug,
                model=model,
                evaluation_type="five_fold",
                name=study_dir.name,
            )
            session.add(evaluation)
        else:
            _reset_evaluation_details(evaluation, session)

        rows = _parse_csv_rows(csv_path)
        rmse_norm_values = [float(row["RMSE_norm"]) for row in rows if row.get("RMSE_norm")]
        pearson_values = [float(row["PearsonR"]) for row in rows if row.get("PearsonR")]
        evaluation.evaluation_type = "five_fold"
        evaluation.name = study_dir.name
        evaluation.dataset_label = study_dir.name
        evaluation.relative_path = _relative_path(settings, study_dir)
        evaluation.summary_json = dumps_json(
            {
                "folds": len(rows),
                "avg_rmse_norm": round(statistics.mean(rmse_norm_values), 6),
                "avg_pearson_r": round(statistics.mean(pearson_values), 6),
            }
        )

        for row in rows:
            fold_label = f"fold_{row['Fold']}"
            for metric_name in ("RMSE_orig", "RMSE_norm", "PearsonR"):
                if row.get(metric_name):
                    session.add(
                        EvaluationMetric(
                            evaluation=evaluation,
                            metric_name=metric_name,
                            metric_value=float(row[metric_name]),
                            label=fold_label,
                            context_json=dumps_json(row),
                        )
                    )

        _upsert_artifact(
            session,
            settings,
            artifact_type="table",
            label=f"{study_dir.name} 5-fold metrics",
            path=csv_path,
            evaluation=evaluation,
        )
        _upsert_artifact(
            session,
            settings,
            artifact_type="image",
            label=f"{study_dir.name} spatial comparison figure",
            path=study_dir / "final_spatial_comparison.png",
            evaluation=evaluation,
        )
        imported += 1
    return imported


def _upsert_crossdata_evaluations(
    session: Session, settings: Settings, model: ModelRegistry
) -> int:
    base_dir = settings.model_root / "cv" / "crossdata"
    if not base_dir.exists():
        return 0

    imported = 0
    for study_dir in sorted(path for path in base_dir.iterdir() if path.is_dir()):
        metrics_path = study_dir / "auto_results" / "gene_spatial_metrics.csv"
        if not metrics_path.exists():
            continue
        slug = f"crossdata-{slugify(study_dir.name)}"
        evaluation = session.scalar(
            select(EvaluationStudy)
            .options(
                selectinload(EvaluationStudy.metrics),
                selectinload(EvaluationStudy.artifacts),
            )
            .where(EvaluationStudy.slug == slug)
        )
        if evaluation is None:
            evaluation = EvaluationStudy(
                slug=slug,
                model=model,
                evaluation_type="cross_dataset",
                name=study_dir.name,
            )
            session.add(evaluation)
        else:
            _reset_evaluation_details(evaluation, session)

        rows = _parse_csv_rows(metrics_path)
        bvmi_values = [float(row["BVMI"]) for row in rows if row.get("BVMI")]
        moran_true_values = [
            float(row["Moran_true"]) for row in rows if row.get("Moran_true")
        ]
        moran_pred_values = [
            float(row["Moran_pred"]) for row in rows if row.get("Moran_pred")
        ]
        top_rows = sorted(rows, key=lambda row: float(row["BVMI"]), reverse=True)[:10]

        evaluation.evaluation_type = "cross_dataset"
        evaluation.name = study_dir.name
        evaluation.dataset_label = study_dir.name
        evaluation.relative_path = _relative_path(settings, study_dir)
        evaluation.summary_json = dumps_json(
            {
                "gene_count": len(rows),
                "avg_bvmi": round(statistics.mean(bvmi_values), 6),
                "avg_moran_true": round(statistics.mean(moran_true_values), 6),
                "avg_moran_pred": round(statistics.mean(moran_pred_values), 6),
                "top_genes_by_bvmi": top_rows,
            }
        )

        for metric_name, values in (
            ("avg_BVMI", bvmi_values),
            ("avg_Moran_true", moran_true_values),
            ("avg_Moran_pred", moran_pred_values),
        ):
            session.add(
                EvaluationMetric(
                    evaluation=evaluation,
                    metric_name=metric_name,
                    metric_value=float(statistics.mean(values)),
                    label="summary",
                )
            )

        for row in top_rows[:5]:
            session.add(
                EvaluationMetric(
                    evaluation=evaluation,
                    metric_name="top_gene_BVMI",
                    metric_value=float(row["BVMI"]),
                    gene=row["Gene"],
                    label="top_gene",
                    context_json=dumps_json(row),
                )
            )

        _upsert_artifact(
            session,
            settings,
            artifact_type="table",
            label=f"{study_dir.name} gene spatial metrics",
            path=metrics_path,
            evaluation=evaluation,
        )
        for png_path in sorted(study_dir.glob("*.png")):
            _upsert_artifact(
                session,
                settings,
                artifact_type="image",
                label=png_path.name,
                path=png_path,
                evaluation=evaluation,
            )
        imported += 1
    return imported


def ingest_all(session: Session, settings: Settings) -> dict[str, int]:
    settings.ensure_directories()

    dataset_count = 0
    if settings.data_root.exists():
        for dataset_dir in sorted(path for path in settings.data_root.iterdir() if path.is_dir()):
            if (dataset_dir / "scRNA.h5ad").exists() and (dataset_dir / "Spatial.h5ad").exists():
                ingest_dataset_directory(session, settings, dataset_dir)
                dataset_count += 1

    registry_sync = sync_model_registry(session, settings)
    fivefold_count = 0

    return {
        "datasets": dataset_count,
        "fivefold_evaluations": fivefold_count,
        "crossdata_evaluations": registry_sync["crossdata_evaluations"],
    }
