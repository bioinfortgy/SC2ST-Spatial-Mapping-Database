from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Settings:
    project_root: Path
    database_url: str
    data_root: Path
    model_root: Path
    storage_root: Path
    uploads_root: Path
    runs_root: Path

    @classmethod
    def from_env(cls) -> "Settings":
        project_root = Path(__file__).resolve().parents[2]
        storage_root = Path(
            os.environ.get("SPATIAL_STORAGE_ROOT", project_root / "storage")
        ).resolve()
        uploads_root = Path(
            os.environ.get("SPATIAL_UPLOADS_ROOT", storage_root / "uploads")
        ).resolve()
        runs_root = Path(
            os.environ.get("SPATIAL_RUNS_ROOT", storage_root / "runs")
        ).resolve()

        return cls(
            project_root=project_root,
            database_url=os.environ.get(
                "SPATIAL_DB_URL",
                f"sqlite:///{(project_root / 'instance' / 'spatial_mapping.sqlite3').as_posix()}",
            ),
            data_root=Path(
                os.environ.get("SPATIAL_DATA_ROOT", project_root / "data")
            ).resolve(),
            model_root=Path(
                os.environ.get("SPATIAL_MODEL_ROOT", project_root / "model")
            ).resolve(),
            storage_root=storage_root,
            uploads_root=uploads_root,
            runs_root=runs_root,
        )

    def ensure_directories(self) -> None:
        for path in (
            self.project_root / "instance",
            self.storage_root,
            self.uploads_root,
            self.runs_root,
        ):
            path.mkdir(parents=True, exist_ok=True)
