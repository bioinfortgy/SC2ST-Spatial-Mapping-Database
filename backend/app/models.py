from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class Dataset(TimestampMixin, Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    slug: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(256))
    description: Mapped[Optional[str]] = mapped_column(Text)
    species: Mapped[Optional[str]] = mapped_column(String(128))
    tissue: Mapped[Optional[str]] = mapped_column(String(256))
    platform: Mapped[Optional[str]] = mapped_column(String(128))
    source_type: Mapped[str] = mapped_column(String(64), default="local_seed")
    source_dir: Mapped[Optional[str]] = mapped_column(Text)
    is_user_upload: Mapped[bool] = mapped_column(Boolean, default=False)

    files: Mapped[list["DatasetFile"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )
    runs: Mapped[list["RunJob"]] = relationship(back_populates="dataset")


class DatasetFile(TimestampMixin, Base):
    __tablename__ = "dataset_files"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"), index=True)
    role: Mapped[str] = mapped_column(String(32), index=True)
    file_type: Mapped[str] = mapped_column(String(32), default="h5ad")
    filename: Mapped[str] = mapped_column(String(256))
    absolute_path: Mapped[str] = mapped_column(Text, unique=True)
    relative_path: Mapped[Optional[str]] = mapped_column(Text)
    size_bytes: Mapped[Optional[int]] = mapped_column(Integer)

    dataset: Mapped["Dataset"] = relationship(back_populates="files")
    summary: Mapped[Optional["H5adSummary"]] = relationship(
        back_populates="file",
        cascade="all, delete-orphan",
        uselist=False,
    )


class H5adSummary(TimestampMixin, Base):
    __tablename__ = "h5ad_summaries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    file_id: Mapped[int] = mapped_column(ForeignKey("dataset_files.id"), unique=True)
    n_obs: Mapped[Optional[int]] = mapped_column(Integer)
    n_vars: Mapped[Optional[int]] = mapped_column(Integer)
    matrix_storage: Mapped[Optional[str]] = mapped_column(String(64))
    obs_columns_json: Mapped[Optional[str]] = mapped_column(Text)
    var_columns_json: Mapped[Optional[str]] = mapped_column(Text)
    obsm_keys_json: Mapped[Optional[str]] = mapped_column(Text)
    uns_keys_json: Mapped[Optional[str]] = mapped_column(Text)
    annotation_columns_json: Mapped[Optional[str]] = mapped_column(Text)
    coordinate_columns_json: Mapped[Optional[str]] = mapped_column(Text)
    summary_json: Mapped[Optional[str]] = mapped_column(Text)

    file: Mapped["DatasetFile"] = relationship(back_populates="summary")


class ModelRegistry(TimestampMixin, Base):
    __tablename__ = "models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    slug: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(256))
    version: Mapped[Optional[str]] = mapped_column(String(64))
    description: Mapped[Optional[str]] = mapped_column(Text)
    entrypoint_path: Mapped[Optional[str]] = mapped_column(Text)
    run_command_template: Mapped[Optional[str]] = mapped_column(Text)
    source_dir: Mapped[Optional[str]] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(64), default="registered")

    evaluations: Mapped[list["EvaluationStudy"]] = relationship(
        back_populates="model", cascade="all, delete-orphan"
    )
    artifacts: Mapped[list["ModelArtifact"]] = relationship(back_populates="model")
    runs: Mapped[list["RunJob"]] = relationship(back_populates="model")


class EvaluationStudy(TimestampMixin, Base):
    __tablename__ = "evaluation_studies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"), index=True)
    slug: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    evaluation_type: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(256))
    dataset_label: Mapped[Optional[str]] = mapped_column(String(256))
    relative_path: Mapped[Optional[str]] = mapped_column(Text)
    summary_json: Mapped[Optional[str]] = mapped_column(Text)

    model: Mapped["ModelRegistry"] = relationship(back_populates="evaluations")
    metrics: Mapped[list["EvaluationMetric"]] = relationship(
        back_populates="evaluation", cascade="all, delete-orphan"
    )
    artifacts: Mapped[list["ModelArtifact"]] = relationship(
        back_populates="evaluation", cascade="all, delete-orphan"
    )


class EvaluationMetric(TimestampMixin, Base):
    __tablename__ = "evaluation_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    evaluation_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_studies.id"), index=True
    )
    metric_name: Mapped[str] = mapped_column(String(128), index=True)
    metric_value: Mapped[float] = mapped_column(Float)
    label: Mapped[Optional[str]] = mapped_column(String(128))
    gene: Mapped[Optional[str]] = mapped_column(String(128))
    context_json: Mapped[Optional[str]] = mapped_column(Text)

    evaluation: Mapped["EvaluationStudy"] = relationship(back_populates="metrics")


class RunJob(TimestampMixin, Base):
    __tablename__ = "run_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"), index=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"), index=True)
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    work_dir: Mapped[Optional[str]] = mapped_column(Text)
    command: Mapped[Optional[str]] = mapped_column(Text)
    parameters_json: Mapped[Optional[str]] = mapped_column(Text)
    stdout_path: Mapped[Optional[str]] = mapped_column(Text)
    stderr_path: Mapped[Optional[str]] = mapped_column(Text)
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))

    dataset: Mapped["Dataset"] = relationship(back_populates="runs")
    model: Mapped["ModelRegistry"] = relationship(back_populates="runs")
    artifacts: Mapped[list["ModelArtifact"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class ModelArtifact(TimestampMixin, Base):
    __tablename__ = "model_artifacts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[Optional[int]] = mapped_column(ForeignKey("models.id"), index=True)
    evaluation_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("evaluation_studies.id"), index=True
    )
    run_id: Mapped[Optional[int]] = mapped_column(ForeignKey("run_jobs.id"), index=True)
    artifact_type: Mapped[str] = mapped_column(String(64), index=True)
    label: Mapped[str] = mapped_column(String(256))
    absolute_path: Mapped[str] = mapped_column(Text, unique=True)
    relative_path: Mapped[Optional[str]] = mapped_column(Text)
    size_bytes: Mapped[Optional[int]] = mapped_column(Integer)

    model: Mapped[Optional["ModelRegistry"]] = relationship(back_populates="artifacts")
    evaluation: Mapped[Optional["EvaluationStudy"]] = relationship(
        back_populates="artifacts"
    )
    run: Mapped[Optional["RunJob"]] = relationship(back_populates="artifacts")
