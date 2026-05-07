from __future__ import annotations

from pathlib import Path

import h5py
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app


def write_mock_h5ad(path: Path, obs_columns: dict[str, list], var_columns: dict[str, list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as handle:
        handle.create_dataset("X", data=[[1.0, 0.0], [0.0, 1.0]])
        obs = handle.create_group("obs")
        obs.create_dataset("_index", data=["obs1", "obs2"], dtype=string_dtype)
        for key, values in obs_columns.items():
            if isinstance(values[0], str):
                obs.create_dataset(key, data=values, dtype=string_dtype)
            else:
                obs.create_dataset(key, data=values)
        var = handle.create_group("var")
        var.create_dataset("_index", data=["gene1", "gene2"], dtype=string_dtype)
        for key, values in var_columns.items():
            var.create_dataset(key, data=values, dtype=string_dtype)
        handle.create_group("obsm")
        handle.create_group("uns")


def build_fixture_tree(root: Path) -> Settings:
    data_root = root / "data"
    model_root = root / "model"
    storage_root = root / "storage"
    uploads_root = storage_root / "uploads"
    runs_root = storage_root / "runs"
    db_path = root / "instance" / "test.db"
    (root / "instance").mkdir(parents=True, exist_ok=True)

    dataset_dir = data_root / "dataset100"
    write_mock_h5ad(
        dataset_dir / "scRNA.h5ad",
        {
            "celltype_final": ["A", "B"],
            "orig.ident": ["sample1", "sample1"],
        },
        {"features": ["gene1", "gene2"]},
    )
    write_mock_h5ad(
        dataset_dir / "Spatial.h5ad",
        {
            "location_x": [1, 2],
            "location_y": [3, 4],
            "orig.ident": ["spot1", "spot2"],
        },
        {"features": ["gene1", "gene2"]},
    )

    (model_root / "scRNA").mkdir(parents=True, exist_ok=True)
    (model_root / "scRNA" / "spatial_mapping.py").write_text(
        "print('mock model')\n",
        encoding="utf-8",
    )
    (model_root / "scRNA" / "run_spatial_mapping.sh").write_text(
        "#!/bin/bash\n",
        encoding="utf-8",
    )

    fivefold_dir = model_root / "cv" / "5fold" / "demo"
    fivefold_dir.mkdir(parents=True, exist_ok=True)
    (fivefold_dir / "cv_results.csv").write_text(
        "Fold,RMSE_orig,RMSE_norm,PearsonR\n1,1.0,0.2,0.8\n2,1.1,0.3,0.85\n",
        encoding="utf-8",
    )
    (fivefold_dir / "final_spatial_comparison.png").write_bytes(b"png")

    cross_dir = model_root / "cv" / "crossdata" / "demo_pair" / "auto_results"
    cross_dir.mkdir(parents=True, exist_ok=True)
    (cross_dir / "gene_spatial_metrics.csv").write_text(
        "Gene,Moran_true,Moran_pred,BVMI,Permutation_p\nGeneA,0.5,0.4,0.9,0.0\nGeneB,0.4,0.3,0.8,0.0\n",
        encoding="utf-8",
    )

    return Settings(
        project_root=root,
        database_url=f"sqlite:///{db_path.as_posix()}",
        data_root=data_root,
        model_root=model_root,
        storage_root=storage_root,
        uploads_root=uploads_root,
        runs_root=runs_root,
    )


def test_overview_and_upload(tmp_path: Path):
    settings = build_fixture_tree(tmp_path)
    app = create_app(settings)

    with TestClient(app) as client:
        overview = client.get("/api/overview")
        assert overview.status_code == 200
        payload = overview.json()
        assert payload["dataset_count"] == 1
        assert payload["evaluation_count"] == 2

        datasets = client.get("/api/datasets")
        assert datasets.status_code == 200
        dataset_payload = datasets.json()
        assert dataset_payload[0]["scrna_summary"]["annotation_columns"] == ["celltype_final"]

        upload_sc = tmp_path / "upload_sc.h5ad"
        upload_sp = tmp_path / "upload_spatial.h5ad"
        write_mock_h5ad(
            upload_sc,
            {"celltype_final": ["X", "Y"], "orig.ident": ["sample2", "sample2"]},
            {"features": ["gene1", "gene2"]},
        )
        write_mock_h5ad(
            upload_sp,
            {"location_x": [5, 6], "location_y": [7, 8], "orig.ident": ["spot3", "spot4"]},
            {"features": ["gene1", "gene2"]},
        )

        with upload_sc.open("rb") as sc_handle, upload_sp.open("rb") as spatial_handle:
            response = client.post(
                "/api/uploads/datasets",
                data={"name": "Uploaded Demo", "description": "demo upload"},
                files={
                    "scrna_file": ("scRNA.h5ad", sc_handle, "application/octet-stream"),
                    "spatial_file": ("Spatial.h5ad", spatial_handle, "application/octet-stream"),
                },
            )
        assert response.status_code == 200
        upload_payload = response.json()
        assert upload_payload["is_user_upload"] is True
        assert upload_payload["name"] == "Uploaded Demo"
