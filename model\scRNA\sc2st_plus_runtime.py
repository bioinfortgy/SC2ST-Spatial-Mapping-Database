#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy import sparse
from scipy.spatial import cKDTree


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import hybrid_dual_head_spatial_mapping as HYBRID
import sc2st_plus_spatial_mapping as PLUS


CELLTYPE_CANDIDATES = [
    "celltype_final",
    "celltype_fine",
    "celltype_major",
    "level3_celltype",
    "level2_celltype",
    "cell_type",
]
DEFAULT_MODEL_NAME = "sc2st_plus"
GLOBAL_SEED = 17


@dataclass
class MappingPrepared:
    source_adata: ad.AnnData
    target_adata: ad.AnnData
    target_raw: ad.AnnData
    source_gene_x: np.ndarray
    target_gene_x: np.ndarray
    source_scaled: np.ndarray
    target_scaled: np.ndarray
    source_x: np.ndarray
    target_x: np.ndarray
    coords: np.ndarray
    coords_norm: np.ndarray
    coord_min: np.ndarray
    coord_span: np.ndarray
    neighbor_idx: np.ndarray
    gene_names: list[str]
    pca_components_matrix: np.ndarray
    marker_branch: dict[str, np.ndarray] | None
    target_celltypes: np.ndarray | None
    aligned_target_celltypes: np.ndarray | None
    cluster_col: str | None


def seed_everything(seed: int = GLOBAL_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def release_torch_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def to_dense(x) -> np.ndarray:
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def select_hvg(adata1: ad.AnnData, adata2: ad.AnnData, n_top: int) -> tuple[ad.AnnData, ad.AnnData]:
    adata1 = adata1.copy()
    adata2 = adata2.copy()
    n_top = max(64, min(int(n_top), adata1.n_vars, adata2.n_vars))
    try:
        sc.pp.highly_variable_genes(adata1, n_top_genes=n_top, flavor="seurat")
        sc.pp.highly_variable_genes(adata2, n_top_genes=n_top, flavor="seurat")
        genes = adata1.var[adata1.var["highly_variable"]].index.intersection(
            adata2.var[adata2.var["highly_variable"]].index
        )
    except Exception:
        genes = adata1.var_names.intersection(adata2.var_names)
    if len(genes) < 64:
        genes = adata1.var_names.intersection(adata2.var_names)
    return adata1[:, genes].copy(), adata2[:, genes].copy()


def pick_celltype_column(adata: ad.AnnData) -> str | None:
    for column in CELLTYPE_CANDIDATES:
        if column in adata.obs.columns:
            return column
    return None


def softmax_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    values = values - np.max(values, axis=1, keepdims=True)
    probs = np.exp(values)
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-8, None)
    return probs.astype(np.float32)


def build_marker_branch_inputs(
    source_features: np.ndarray,
    target_features: np.ndarray,
    target_celltypes: np.ndarray,
    *,
    max_celltypes: int = 18,
    top_markers_per_type: int = 24,
    seed_lambda: float = 0.10,
    source_prior_temperature: float = 1.60,
) -> dict[str, np.ndarray] | None:
    labels = pd.Series(np.asarray(target_celltypes).astype(str))
    if labels.nunique() < 2:
        return None

    if labels.nunique() > max_celltypes:
        keep_types = labels.value_counts().head(max_celltypes - 1).index.tolist()
        labels = labels.where(labels.isin(keep_types), other="Other")
    celltype_names = pd.Index(pd.unique(labels), dtype=object).astype(str).tolist()
    if len(celltype_names) < 2:
        return None

    source_x = np.asarray(source_features, dtype=np.float32)
    target_x = np.asarray(target_features, dtype=np.float32)
    source_x = np.nan_to_num(source_x, nan=0.0, posinf=0.0, neginf=0.0)
    target_x = np.nan_to_num(target_x, nan=0.0, posinf=0.0, neginf=0.0)
    target_x_pos = np.clip(target_x, a_min=0.0, a_max=None)
    global_gene_median = np.median(np.clip(np.median(target_x_pos, axis=0), 1e-6, None))
    global_gene_median = float(max(global_gene_median, 1e-6))

    source_marker_scores = []
    target_marker_scores = []
    source_centroid_scores = []
    target_centroid_scores = []
    target_codes = np.zeros(labels.shape[0], dtype=np.int64)

    for idx, celltype in enumerate(celltype_names):
        mask = labels.to_numpy() == celltype
        target_codes[mask] = idx
        centroid = target_x[mask].mean(axis=0)
        rest = target_x[~mask]
        background = target_x.mean(axis=0) if rest.shape[0] == 0 else rest.mean(axis=0)
        diff = centroid - background
        positive_diff = np.clip(diff, a_min=0.0, a_max=None)
        centroid_pos = np.clip(centroid, a_min=0.0, a_max=None)
        seed_weight = np.tanh(float(seed_lambda) * centroid_pos / global_gene_median).astype(np.float32)
        specificity = positive_diff * (0.35 + 0.65 * seed_weight)
        positive_idx = np.flatnonzero(specificity > 0)
        if positive_idx.size >= top_markers_per_type:
            marker_idx = positive_idx[np.argsort(specificity[positive_idx])[-top_markers_per_type:]]
        else:
            marker_idx = np.argsort(specificity)[-top_markers_per_type:]
        marker_idx = np.asarray(marker_idx, dtype=np.int64)
        marker_weight = np.clip(specificity[marker_idx], a_min=1e-6, a_max=None).astype(np.float32)
        marker_weight = marker_weight / np.clip(marker_weight.sum(), 1e-8, None)
        source_marker_scores.append((source_x[:, marker_idx] * marker_weight[None, :]).sum(axis=1))
        target_marker_scores.append((target_x[:, marker_idx] * marker_weight[None, :]).sum(axis=1))

        centroid_norm = centroid / np.clip(np.linalg.norm(centroid), 1e-8, None)
        source_norm = source_x / np.clip(np.linalg.norm(source_x, axis=1, keepdims=True), 1e-8, None)
        target_norm = target_x / np.clip(np.linalg.norm(target_x, axis=1, keepdims=True), 1e-8, None)
        source_centroid_scores.append(source_norm @ centroid_norm)
        target_centroid_scores.append(target_norm @ centroid_norm)

    source_marker_scores = np.column_stack(source_marker_scores).astype(np.float32)
    target_marker_scores = np.column_stack(target_marker_scores).astype(np.float32)
    source_centroid_scores = np.column_stack(source_centroid_scores).astype(np.float32)
    target_centroid_scores = np.column_stack(target_centroid_scores).astype(np.float32)

    marker_branch_source = np.concatenate([source_marker_scores, source_centroid_scores], axis=1).astype(np.float32)
    marker_branch_target = np.concatenate([target_marker_scores, target_centroid_scores], axis=1).astype(np.float32)
    source_prior_logits = 0.78 * source_marker_scores + 0.22 * source_centroid_scores
    source_celltype_prior = softmax_rows(float(source_prior_temperature) * source_prior_logits)
    target_type_probs = np.full((target_codes.shape[0], len(celltype_names)), 1e-4, dtype=np.float32)
    target_type_probs[np.arange(target_codes.shape[0]), target_codes] = 1.0
    target_type_probs = target_type_probs / np.clip(target_type_probs.sum(axis=1, keepdims=True), 1e-8, None)
    target_confidence = np.ones(target_codes.shape[0], dtype=np.float32)
    return {
        "source_marker_x": marker_branch_source,
        "target_marker_x": marker_branch_target,
        "source_celltype_prior": source_celltype_prior.astype(np.float32),
        "target_type_probs": target_type_probs.astype(np.float32),
        "target_type_confidence": target_confidence.astype(np.float32),
        "target_celltype_codes": target_codes.astype(np.int64),
        "celltype_names": np.asarray(celltype_names, dtype=object),
        "target_celltypes_aligned": labels.to_numpy(dtype=str),
    }


def prepare_mapping_inputs(
    spatial_adata: ad.AnnData,
    scrna_adata: ad.AnnData,
    *,
    n_top_genes: int = 2000,
    pca_components: int = 64,
    use_marker_branch: bool = True,
) -> MappingPrepared:
    source = HYBRID.preprocess(spatial_adata)
    target = HYBRID.preprocess(scrna_adata)
    HYBRID.ensure_spatial(source)
    target_raw = target.copy()

    source_hvg, target_hvg = select_hvg(source, target, n_top=n_top_genes)
    gene_names = [str(gene) for gene in source_hvg.var_names]
    source_gene_x = to_dense(source_hvg.X).astype(np.float32)
    target_gene_x = to_dense(target_hvg.X).astype(np.float32)

    scaler = HYBRID.StandardScaler()
    source_scaled = scaler.fit_transform(source_gene_x).astype(np.float32)
    target_scaled = scaler.transform(target_gene_x).astype(np.float32)

    resolved_components = max(
        8,
        min(
            int(pca_components),
            source_scaled.shape[1],
            source_scaled.shape[0],
            target_scaled.shape[0],
        ),
    )
    pca = HYBRID.PCA(n_components=resolved_components)
    source_x = pca.fit_transform(source_scaled).astype(np.float32)
    target_x = pca.transform(target_scaled).astype(np.float32)

    coords = np.asarray(source.obsm["spatial"]).astype(np.float32)
    coords_norm, coord_min, coord_span = PLUS.OMNI.safe_coord_norm(coords)
    neighbor_idx = PLUS.OMNI.build_knn_indices(coords, neighbors=8)

    cluster_col = pick_celltype_column(scrna_adata)
    marker_branch = None
    target_celltypes = None
    aligned_target_celltypes = None
    if cluster_col:
        target_celltypes = scrna_adata.obs.loc[target.obs_names, cluster_col].astype(str).to_numpy()
        if use_marker_branch:
            marker_branch = build_marker_branch_inputs(source_gene_x, target_gene_x, target_celltypes)
        if marker_branch is not None:
            aligned_target_celltypes = marker_branch["target_celltypes_aligned"].astype(str)

    return MappingPrepared(
        source_adata=source,
        target_adata=target,
        target_raw=target_raw,
        source_gene_x=source_gene_x,
        target_gene_x=target_gene_x,
        source_scaled=source_scaled,
        target_scaled=target_scaled,
        source_x=source_x,
        target_x=target_x,
        coords=coords.astype(np.float32),
        coords_norm=coords_norm.astype(np.float32),
        coord_min=coord_min.astype(np.float32),
        coord_span=coord_span.astype(np.float32),
        neighbor_idx=neighbor_idx.astype(np.int64),
        gene_names=gene_names,
        pca_components_matrix=pca.components_.astype(np.float32),
        marker_branch=marker_branch,
        target_celltypes=target_celltypes,
        aligned_target_celltypes=aligned_target_celltypes,
        cluster_col=cluster_col,
    )


def build_default_config(
    *,
    epochs: int = 180,
    lr: float = 2e-4,
    hidden_dim: int = 256,
    config_overrides: dict[str, object] | None = None,
) -> PLUS.TrainConfig:
    config = PLUS.TrainConfig(
        epochs=epochs,
        lr=lr,
        hidden_dim=hidden_dim,
        dropout=0.15,
        use_graph_context=True,
        use_region_aux=True,
        feature_topk=18,
        coord_topk=28,
        batch_topk=256,
        geometry_weight=0.22,
        anchor_kl_weight=0.18,
        mixture_coord_weight=0.34,
        mixture_expr_weight=0.12,
        mixture_kl_weight=0.28,
        mixture_anchor_kl_weight=0.12,
        source_comp_weight=0.0,
        target_cls_weight=0.0,
        mixture_comp_weight=0.0,
        ot_weight=0.0,
        ot_feature_weight=0.18,
        ot_marker_weight=0.08,
        ot_comp_weight=0.14,
        ot_type_cost_weight=0.12,
        ot_marker_cost_weight=0.04,
        ot_entropy_reg=0.18,
        ot_batch_size=256,
        ot_source_sample_size=900,
        ot_iters=14,
        transport_feature_topk=24,
        transport_coord_topk=24,
        transport_beta=1.2,
        transport_marker_beta=0.22,
        transport_gamma=4.0,
        sparse_blend=0.58,
        transport_blend=0.40,
        sharpen_power=1.0,
        final_topk=72,
        adaptive_sharpen=True,
        adaptive_sharpen_max=2.4,
        use_expr_guidance=False,
        expr_guidance_steps=10,
        expr_guidance_lr=0.85,
        expr_guidance_prior=0.40,
        use_spot_decoder_refine=True,
        spot_decoder_steps=24,
        spot_decoder_lr=0.28,
        spot_decoder_prior=0.16,
        spot_decoder_expr_weight=1.04,
        spot_decoder_marker_weight=0.42,
        spot_decoder_cosine_weight=0.30,
        spot_decoder_mass_weight=0.12,
        spot_decoder_celltype_weight=0.04,
        spot_decoder_entropy_weight=0.001,
        spot_decoder_confidence_scale=0.50,
        spot_decoder_temperature=1.00,
        use_global_expr_candidates=True,
        global_feature_topk=72,
        global_expr_beta=1.25,
        global_marker_beta=0.18,
        global_coord_gamma=1.20,
        global_candidate_blend=0.16,
        use_marker_consistency_refine=True,
        marker_refine_strength=0.20,
        marker_refine_min_conf=0.50,
        marker_refine_type_beta=0.10,
        use_celltype_prior_refine=True,
        celltype_prior_strength=0.16,
        platform_adaptive=True,
    )
    for key, value in (config_overrides or {}).items():
        setattr(config, key, value)
    return config


def fit_runtime_model(
    prepared: MappingPrepared,
    config: PLUS.TrainConfig,
    device: torch.device,
):
    marker_branch = prepared.marker_branch
    return PLUS.fit_model(
        prepared.source_x,
        prepared.coords_norm,
        prepared.neighbor_idx,
        config,
        device,
        source_marker_x=None if marker_branch is None else marker_branch["source_marker_x"].astype(np.float32),
        target_x=prepared.target_x.astype(np.float32),
        target_marker_x=None if marker_branch is None else marker_branch["target_marker_x"].astype(np.float32),
        source_celltype_prior=None if marker_branch is None else marker_branch["source_celltype_prior"].astype(np.float32),
        target_celltype_codes=None if marker_branch is None else marker_branch["target_celltype_codes"].astype(np.int64),
        celltype_names=None if marker_branch is None else marker_branch["celltype_names"].tolist(),
    )


def predict_runtime_mapping(
    model,
    prepared: MappingPrepared,
    config: PLUS.TrainConfig,
    device: torch.device,
) -> dict[str, np.ndarray]:
    marker_branch = prepared.marker_branch
    target_celltypes = prepared.target_celltypes
    if prepared.aligned_target_celltypes is not None:
        target_celltypes = prepared.aligned_target_celltypes
    pred_coords, snapped_coords, sparse_indices, sparse_weights, attention_mass, direct_coords = PLUS.predict_target(
        model,
        prepared.source_x,
        prepared.target_x,
        prepared.source_scaled,
        prepared.target_scaled,
        None if marker_branch is None else marker_branch["source_marker_x"].astype(np.float32),
        None if marker_branch is None else marker_branch["target_marker_x"].astype(np.float32),
        None if marker_branch is None else marker_branch["source_celltype_prior"].astype(np.float32),
        None if marker_branch is None else marker_branch["target_type_probs"].astype(np.float32),
        None if marker_branch is None else marker_branch["target_type_confidence"].astype(np.float32),
        prepared.coords,
        prepared.coords_norm,
        prepared.coord_min,
        prepared.coord_span,
        prepared.neighbor_idx,
        config,
        device,
        target_celltypes=target_celltypes,
    )
    tree = cKDTree(prepared.coords.astype(np.float64))
    _dist, spot_idx = tree.query(snapped_coords.astype(np.float64), k=1)
    pred_spots = prepared.source_adata.obs_names.to_numpy()[spot_idx]
    return {
        "pred_coords": snapped_coords.astype(np.float32),
        "pred_continuous": pred_coords.astype(np.float32),
        "direct_coords": direct_coords.astype(np.float32),
        "sparse_indices": sparse_indices.astype(np.int64),
        "sparse_weights": sparse_weights.astype(np.float32),
        "attention_mass": attention_mass.astype(np.float32),
        "pred_spots": pred_spots.astype(str),
    }


def attach_mapping_to_target(
    prepared: MappingPrepared,
    mapping: dict[str, np.ndarray],
    *,
    model_name: str = DEFAULT_MODEL_NAME,
) -> ad.AnnData:
    target = prepared.target_raw.copy()
    target.obsm["pred_spatial"] = mapping["pred_coords"]
    target.obsm["pred_spatial_continuous"] = mapping["pred_continuous"]
    target.obsm["pred_spatial_direct"] = mapping["direct_coords"]
    target.obsm["pred_spot_indices"] = mapping["sparse_indices"]
    target.obsm["pred_spot_weights"] = mapping["sparse_weights"]
    target.obs["pred_spot"] = mapping["pred_spots"]
    target.obs["pred_location_x"] = mapping["pred_coords"][:, 0]
    target.obs["pred_location_y"] = mapping["pred_coords"][:, 1]
    target.uns["mapping_model"] = model_name
    return target


def adaptive_point_size(n_points: int) -> float:
    if n_points <= 0:
        return 8.0
    size = 1900.0 / float(np.sqrt(n_points))
    return float(np.clip(size, 6.0, 20.0))


def spread_duplicate_points(coords: np.ndarray, seed: int = 42) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    if coords.shape[0] <= 1:
        return coords.copy()

    unique_coords, inverse, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    if len(unique_coords) <= 1:
        radius = 14.0
    else:
        tree = cKDTree(unique_coords)
        distances, _ = tree.query(unique_coords, k=2)
        nearest = distances[:, 1]
        nearest = nearest[np.isfinite(nearest) & (nearest > 0)]
        radius = max(float(np.median(nearest) * 0.24), 8.0) if len(nearest) else 14.0

    jittered = coords.copy()
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    rng = np.random.default_rng(seed)
    for group_index, count in enumerate(counts):
        if count <= 1:
            continue
        members = np.flatnonzero(inverse == group_index)
        members = members[rng.permutation(len(members))]
        seq = np.arange(count, dtype=np.float32)
        r = radius * np.sqrt((seq + 0.5) / count)
        theta = seq * golden_angle
        offsets = np.column_stack((np.cos(theta) * r, np.sin(theta) * r)).astype(np.float32)
        jittered[members] = coords[members] + offsets
    return jittered


def plot_label_scatter(
    coords: np.ndarray,
    labels: pd.Series,
    title: str,
    output_path: Path,
    *,
    point_size: float | None = None,
    max_legend_items: int | None = None,
) -> None:
    labels = labels.astype("category")
    counts = labels.value_counts()
    categories = counts.index.tolist()
    plot_coords = spread_duplicate_points(coords)
    point_size = adaptive_point_size(len(coords)) if point_size is None else float(point_size)
    cmap = plt.get_cmap("tab20", max(len(categories), 1))
    plt.figure(figsize=(14.6, 11.2))
    for i, category in enumerate(categories):
        mask = (labels == category).to_numpy()
        plt.scatter(
            plot_coords[mask, 0],
            plot_coords[mask, 1],
            s=point_size,
            color=cmap(i),
            label=f"{category} (n={int(counts[category])})",
            alpha=0.84,
            linewidths=0,
            rasterized=True,
        )
    plt.gca().invert_yaxis()
    plt.title(title, fontsize=20, weight="bold")
    plt.xlabel("Spatial x", fontsize=15)
    plt.ylabel("Spatial y", fontsize=15)
    legend = plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        markerscale=1.55,
        frameon=False,
        fontsize=13,
        handletextpad=0.35,
        labelspacing=0.42,
        ncol=1 if len(categories) <= 8 else 2,
    )
    if max_legend_items is not None:
        handles = legend.legend_handles[:max_legend_items]
        texts = legend.texts[:max_legend_items]
        legend.remove()
        plt.legend(
            handles,
            [text.get_text() for text in texts],
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            markerscale=1.55,
            frameon=False,
            fontsize=13,
            handletextpad=0.35,
            labelspacing=0.42,
        )
    plt.tight_layout()
    plt.savefig(output_path, dpi=320)
    plt.close()


def plot_plain_scatter(coords: np.ndarray, title: str, output_path: Path) -> None:
    plot_coords = spread_duplicate_points(coords)
    plt.figure(figsize=(10.5, 8.2))
    plt.scatter(
        plot_coords[:, 0],
        plot_coords[:, 1],
        s=max(4.0, adaptive_point_size(len(coords)) - 2.0),
        color="#4c78a8",
        alpha=0.75,
        linewidths=0,
        rasterized=True,
    )
    plt.gca().invert_yaxis()
    plt.title(title, fontsize=19, weight="bold")
    plt.xlabel("Spatial x", fontsize=14)
    plt.ylabel("Spatial y", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=320)
    plt.close()


def save_runtime_outputs(
    prepared: MappingPrepared,
    mapped_target: ad.AnnData,
    mapping: dict[str, np.ndarray],
    *,
    work_dir: Path,
    skip_interpretability: bool = False,
    model=None,
    config: PLUS.TrainConfig | None = None,
    device: torch.device | None = None,
) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)

    output_h5ad = mapped_target.copy()
    if output_h5ad.raw is not None:
        output_h5ad.raw = None
    output_h5ad.write_h5ad(work_dir / "visium_with_predicted_spatial.h5ad")

    label_col = prepared.cluster_col or pick_celltype_column(mapped_target)
    if label_col and label_col in mapped_target.obs.columns:
        plot_label_scatter(
            np.asarray(mapped_target.obsm["pred_spatial"]),
            mapped_target.obs[label_col],
            f"SC2ST-plus mapped spatial ({label_col})",
            work_dir / "sc_celltype_spatial.png",
        )
    else:
        plot_plain_scatter(
            np.asarray(mapped_target.obsm["pred_spatial"]),
            "SC2ST-plus mapped spatial",
            work_dir / "sc_celltype_spatial.png",
        )
    plot_plain_scatter(
        np.asarray(mapped_target.obsm["pred_spatial"]),
        "SC2ST-plus mapped spatial",
        work_dir / "sc_spatial.png",
    )

    if skip_interpretability or model is None or config is None or device is None:
        return

    prepared_ctx = SimpleNamespace(
        target_x=prepared.target_x,
        coords=prepared.coords,
        coords_norm=prepared.coords_norm,
        gene_names=prepared.gene_names,
        pca_components_matrix=prepared.pca_components_matrix,
    )
    PLUS.OMNI.generate_interpretability_outputs(
        model,
        prepared_ctx,
        mapping["attention_mass"],
        device,
        n_anchors=config.n_anchors,
    )


def run_sc2st_plus_mapping_from_adatas(
    spatial_adata: ad.AnnData,
    scrna_adata: ad.AnnData,
    *,
    epochs: int = 180,
    lr: float = 2e-4,
    hidden_dim: int = 256,
    n_top_genes: int = 2000,
    pca_components: int = 64,
    use_marker_branch: bool = True,
    seed: int = GLOBAL_SEED,
    config_overrides: dict[str, object] | None = None,
    return_model: bool = False,
) -> dict[str, object]:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepared = prepare_mapping_inputs(
        spatial_adata,
        scrna_adata,
        n_top_genes=n_top_genes,
        pca_components=pca_components,
        use_marker_branch=use_marker_branch,
    )
    config = build_default_config(
        epochs=epochs,
        lr=lr,
        hidden_dim=hidden_dim,
        config_overrides=config_overrides,
    )
    model = fit_runtime_model(prepared, config, device)
    mapping = predict_runtime_mapping(model, prepared, config, device)
    mapped_target = attach_mapping_to_target(prepared, mapping)
    result: dict[str, object] = {
        "prepared": prepared,
        "config": config,
        "device": device,
        "mapping": mapping,
        "mapped_target": mapped_target,
    }
    if return_model:
        result["model"] = model
    else:
        del model
        release_torch_memory()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--target", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--top_genes", type=int, default=2000)
    parser.add_argument("--pca_components", type=int, default=64)
    parser.add_argument("--skip_interpretability", action="store_true")
    parser.add_argument("--disable_marker_branch", action="store_true")
    args = parser.parse_args()

    spatial = sc.read_h5ad(args.source)
    scrna = sc.read_h5ad(args.target)
    result = run_sc2st_plus_mapping_from_adatas(
        spatial,
        scrna,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        n_top_genes=args.top_genes,
        pca_components=args.pca_components,
        use_marker_branch=not args.disable_marker_branch,
        return_model=not args.skip_interpretability,
    )
    model = result.get("model")
    save_runtime_outputs(
        result["prepared"],
        result["mapped_target"],
        result["mapping"],
        work_dir=Path.cwd(),
        skip_interpretability=args.skip_interpretability,
        model=model,
        config=result["config"],
        device=result["device"],
    )
    if model is not None:
        del model
    release_torch_memory()
    print("SC2ST-plus runtime mapping completed.", flush=True)


if __name__ == "__main__":
    main()
