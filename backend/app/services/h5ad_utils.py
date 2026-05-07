from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py


ANNOTATION_HINTS = ("celltype", "cluster", "annotation", "label", "level", "class")
COORDINATE_PAIRS = (
    ("location_x", "location_y"),
    ("xcoord", "ycoord"),
    ("x", "y"),
)


def _py_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _list_keys(group: h5py.Group | None) -> list[str]:
    if group is None:
        return []
    return sorted(
        key for key in group.keys() if not key.startswith("_") and not key.startswith("__")
    )


def _matrix_shape(obj: h5py.Dataset | h5py.Group | None) -> tuple[int | None, int | None]:
    if obj is None:
        return (None, None)
    if isinstance(obj, h5py.Dataset):
        if len(obj.shape) >= 2:
            return (int(obj.shape[0]), int(obj.shape[1]))
        return (None, None)
    shape = obj.attrs.get("shape")
    if shape is not None and len(shape) >= 2:
        return (int(shape[0]), int(shape[1]))
    return (None, None)


def _matrix_storage(obj: h5py.Dataset | h5py.Group | None) -> str | None:
    if obj is None:
        return None
    if isinstance(obj, h5py.Dataset):
        return "dense"
    encoding = obj.attrs.get("encoding-type")
    if encoding is not None:
        return _py_value(encoding)
    if {"data", "indices", "indptr"} <= set(obj.keys()):
        return "sparse"
    return "group"


def _annotation_columns(obs_columns: list[str]) -> list[str]:
    detected = []
    for column in obs_columns:
        lowered = column.lower()
        if any(hint in lowered for hint in ANNOTATION_HINTS):
            detected.append(column)
    return detected


def _coordinate_columns(obs_columns: list[str], obsm_keys: list[str]) -> list[list[str]]:
    detected: list[list[str]] = []
    for left, right in COORDINATE_PAIRS:
        if left in obs_columns and right in obs_columns:
            detected.append([left, right])
    if "spatial" in obsm_keys:
        detected.append(["obsm:spatial"])
    return detected


def summarize_h5ad(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    with h5py.File(file_path, "r") as handle:
        obs_group = handle.get("obs")
        var_group = handle.get("var")
        obsm_group = handle.get("obsm")
        uns_group = handle.get("uns")
        x_obj = handle.get("X")
        raw_obj = handle.get("raw/X")

        n_obs, n_vars = _matrix_shape(x_obj)
        obs_columns = _list_keys(obs_group)
        var_columns = _list_keys(var_group)
        obsm_keys = sorted(obsm_group.keys()) if obsm_group is not None else []
        uns_keys = sorted(uns_group.keys()) if uns_group is not None else []

        return {
            "file_name": file_path.name,
            "file_size_bytes": file_path.stat().st_size,
            "root_keys": sorted(handle.keys()),
            "n_obs": n_obs,
            "n_vars": n_vars,
            "matrix_storage": _matrix_storage(x_obj),
            "obs_columns": obs_columns,
            "var_columns": var_columns,
            "obsm_keys": obsm_keys,
            "uns_keys": uns_keys,
            "annotation_columns": _annotation_columns(obs_columns),
            "coordinate_columns": _coordinate_columns(obs_columns, obsm_keys),
            "raw_present": "raw" in handle,
            "raw_shape": list(_matrix_shape(raw_obj)) if raw_obj is not None else None,
        }


def dumps_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def loads_json(payload: str | None, fallback: Any) -> Any:
    if not payload:
        return fallback
    return json.loads(payload)
