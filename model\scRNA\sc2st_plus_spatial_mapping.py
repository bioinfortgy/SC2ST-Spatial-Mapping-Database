#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Canonical SC2ST-plus spatial mapper.

This module turns the strongest parts of the internal OMNI prototype into the
single benchmark-facing SC2ST-plus implementation:

1. OMNI backbone for global coordinate recovery.
2. Local transport refinement for candidate reranking.
3. Sparse-weight ensembling and sharpening for composition recovery.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import sc2st_omni_spatial_mapping as OMNI


@dataclass
class TrainConfig:
    epochs: int = 180
    lr: float = 2e-4
    hidden_dim: int = 256
    dropout: float = 0.15
    use_graph_context: bool = True
    use_region_aux: bool = True
    direct_weight: float = 1.8
    fused_weight: float = 0.45
    prototype_weight: float = 0.20
    local_recon_weight: float = 0.24
    expr_recon_weight: float = 0.14
    smooth_weight: float = 0.02
    region_weight: float = 0.10
    geometry_weight: float = 0.20
    anchor_kl_weight: float = 0.18
    mixture_coord_weight: float = 0.32
    mixture_expr_weight: float = 0.10
    mixture_kl_weight: float = 0.24
    mixture_anchor_kl_weight: float = 0.12
    source_comp_weight: float = 0.0
    target_cls_weight: float = 0.0
    mixture_comp_weight: float = 0.0
    ot_weight: float = 0.0
    ot_feature_weight: float = 0.18
    ot_marker_weight: float = 0.08
    ot_comp_weight: float = 0.14
    ot_type_cost_weight: float = 0.12
    ot_marker_cost_weight: float = 0.04
    ot_entropy_reg: float = 0.10
    ot_batch_size: int = 256
    ot_source_sample_size: int = 2048
    ot_iters: int = 12
    feature_topk: int = 18
    coord_topk: int = 28
    inference_coord_weight: float = 2.2
    expression_weight: float = 0.85
    region_grid: int = 6
    region_inference_weight: float = 0.20
    fusion_floor: float = 0.72
    fusion_range: float = 0.22
    capacity_factor: float = 1.45
    batch_topk: int = 256
    n_anchors: int = 32
    pair_sample_size: int = 2048
    mixture_batch_size: int = 192
    delta_scale: float = 0.16
    anchor_temp: float = 0.12
    transport_feature_topk: int = 24
    transport_coord_topk: int = 24
    transport_beta: float = 1.2
    transport_marker_beta: float = 0.22
    transport_gamma: float = 4.0
    transport_blend: float = 0.40
    sparse_blend: float = 0.58
    sharpen_power: float = 1.0
    final_topk: int = 72
    adaptive_sharpen: bool = True
    adaptive_sharpen_max: float = 2.4
    use_expr_guidance: bool = False
    expr_guidance_steps: int = 10
    expr_guidance_lr: float = 0.85
    expr_guidance_prior: float = 0.40
    use_spot_decoder_refine: bool = True
    spot_decoder_steps: int = 24
    spot_decoder_lr: float = 0.28
    spot_decoder_prior: float = 0.16
    spot_decoder_expr_weight: float = 1.04
    spot_decoder_marker_weight: float = 0.42
    spot_decoder_cosine_weight: float = 0.30
    spot_decoder_mass_weight: float = 0.12
    spot_decoder_celltype_weight: float = 0.04
    spot_decoder_entropy_weight: float = 0.001
    spot_decoder_confidence_scale: float = 0.50
    spot_decoder_temperature: float = 1.00
    use_global_expr_candidates: bool = True
    global_feature_topk: int = 72
    global_expr_beta: float = 1.25
    global_marker_beta: float = 0.18
    global_coord_gamma: float = 1.20
    global_candidate_blend: float = 0.16
    use_marker_consistency_refine: bool = True
    marker_refine_strength: float = 0.20
    marker_refine_min_conf: float = 0.50
    marker_refine_type_beta: float = 0.10
    use_celltype_prior_refine: bool = True
    celltype_prior_strength: float = 0.16
    platform_adaptive: bool = True

    def to_omni(self) -> OMNI.TrainConfig:
        return OMNI.TrainConfig(
            epochs=self.epochs,
            lr=self.lr,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
            use_graph_context=self.use_graph_context,
            use_region_aux=self.use_region_aux,
            direct_weight=self.direct_weight,
            fused_weight=self.fused_weight,
            prototype_weight=self.prototype_weight,
            local_recon_weight=self.local_recon_weight,
            expr_recon_weight=self.expr_recon_weight,
            smooth_weight=self.smooth_weight,
            region_weight=self.region_weight,
            geometry_weight=self.geometry_weight,
            anchor_kl_weight=self.anchor_kl_weight,
            mixture_coord_weight=self.mixture_coord_weight,
            mixture_expr_weight=self.mixture_expr_weight,
            mixture_kl_weight=self.mixture_kl_weight,
            mixture_anchor_kl_weight=self.mixture_anchor_kl_weight,
            source_comp_weight=self.source_comp_weight,
            target_cls_weight=self.target_cls_weight,
            mixture_comp_weight=self.mixture_comp_weight,
            ot_weight=self.ot_weight,
            ot_feature_weight=self.ot_feature_weight,
            ot_marker_weight=self.ot_marker_weight,
            ot_comp_weight=self.ot_comp_weight,
            ot_type_cost_weight=self.ot_type_cost_weight,
            ot_marker_cost_weight=self.ot_marker_cost_weight,
            ot_entropy_reg=self.ot_entropy_reg,
            ot_batch_size=self.ot_batch_size,
            ot_source_sample_size=self.ot_source_sample_size,
            ot_iters=self.ot_iters,
            feature_topk=self.feature_topk,
            coord_topk=self.coord_topk,
            inference_coord_weight=self.inference_coord_weight,
            expression_weight=self.expression_weight,
            region_grid=self.region_grid,
            region_inference_weight=self.region_inference_weight,
            fusion_floor=self.fusion_floor,
            fusion_range=self.fusion_range,
            capacity_factor=self.capacity_factor,
            batch_topk=self.batch_topk,
            n_anchors=self.n_anchors,
            pair_sample_size=self.pair_sample_size,
            mixture_batch_size=self.mixture_batch_size,
            delta_scale=self.delta_scale,
            anchor_temp=self.anchor_temp,
        )


def fit_model(
    source_x: np.ndarray,
    coords_norm: np.ndarray,
    neighbor_idx: np.ndarray,
    config: TrainConfig,
    device: torch.device,
    *,
    source_marker_x: np.ndarray | None = None,
    target_x: np.ndarray | None = None,
    target_marker_x: np.ndarray | None = None,
    source_celltype_prior: np.ndarray | None = None,
    target_celltype_codes: np.ndarray | None = None,
    celltype_names: list[str] | tuple[str, ...] | None = None,
):
    return OMNI.fit_model(
        source_x,
        coords_norm,
        neighbor_idx,
        config.to_omni(),
        device,
        source_marker_x=source_marker_x,
        target_x=target_x,
        target_marker_x=target_marker_x,
        source_celltype_prior=source_celltype_prior,
        target_celltype_codes=target_celltype_codes,
        celltype_names=celltype_names,
    )


def refine_predictions_with_local_transport(
    source_features: np.ndarray,
    target_features: np.ndarray,
    train_coords: np.ndarray,
    pred_coords: np.ndarray,
    *,
    feature_topk: int,
    coord_topk: int,
    beta: float,
    marker_beta: float,
    gamma: float,
    source_marker_features: np.ndarray | None = None,
    target_marker_features: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_norm = source_features / np.clip(np.linalg.norm(source_features, axis=1, keepdims=True), 1e-8, None)
    target_norm = target_features / np.clip(np.linalg.norm(target_features, axis=1, keepdims=True), 1e-8, None)
    if source_marker_features is not None and target_marker_features is not None:
        source_marker_norm = source_marker_features / np.clip(np.linalg.norm(source_marker_features, axis=1, keepdims=True), 1e-8, None)
        target_marker_norm = target_marker_features / np.clip(np.linalg.norm(target_marker_features, axis=1, keepdims=True), 1e-8, None)
        marker_sim = target_marker_norm @ source_marker_norm.T
    else:
        marker_sim = None

    feature_topk = min(int(feature_topk), source_norm.shape[0])
    coord_topk = min(int(coord_topk), train_coords.shape[0])
    feature_sim = target_norm @ source_norm.T
    feature_idx = np.argpartition(
        -feature_sim,
        kth=max(feature_topk - 1, 0),
        axis=1,
    )[:, :feature_topk]

    coord_neighbors = NearestNeighbors(n_neighbors=coord_topk)
    coord_neighbors.fit(train_coords)
    coord_idx = coord_neighbors.kneighbors(pred_coords, return_distance=False)

    coord_scale = max(float(np.std(train_coords)), 1e-6)
    refined_coords = np.zeros_like(pred_coords, dtype=np.float32)
    all_indices: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []

    for row_idx in range(pred_coords.shape[0]):
        merged: list[int] = []
        seen: set[int] = set()
        for candidate in np.concatenate([coord_idx[row_idx], feature_idx[row_idx]]):
            candidate = int(candidate)
            if candidate in seen:
                continue
            seen.add(candidate)
            merged.append(candidate)
        candidate_idx = np.asarray(merged, dtype=np.int64)
        sim = feature_sim[row_idx, candidate_idx]
        if marker_sim is not None and float(marker_beta) > 0:
            sim = sim + float(marker_beta) * marker_sim[row_idx, candidate_idx]
        dist = np.linalg.norm(train_coords[candidate_idx] - pred_coords[row_idx], axis=1)
        logits = beta * sim - gamma * dist / coord_scale
        logits = logits - np.max(logits)
        weights = np.exp(logits)
        weights = weights / np.clip(weights.sum(), 1e-8, None)
        refined_coords[row_idx] = np.sum(weights[:, None] * train_coords[candidate_idx], axis=0)
        all_indices.append(candidate_idx.astype(np.int64))
        all_weights.append(weights.astype(np.float32))

    max_len = max(len(item) for item in all_indices)
    padded_indices = np.full((len(all_indices), max_len), -1, dtype=np.int64)
    padded_weights = np.zeros((len(all_weights), max_len), dtype=np.float32)
    for row_idx, (indices, weights) in enumerate(zip(all_indices, all_weights, strict=True)):
        padded_indices[row_idx, : len(indices)] = indices
        padded_weights[row_idx, : len(weights)] = weights
    return refined_coords.astype(np.float32), padded_indices, padded_weights


def build_global_expression_candidates(
    source_features: np.ndarray,
    target_features: np.ndarray,
    train_coords: np.ndarray,
    pred_coords: np.ndarray,
    *,
    feature_topk: int,
    beta: float,
    marker_beta: float,
    gamma: float,
    source_marker_features: np.ndarray | None = None,
    target_marker_features: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    source_norm = source_features / np.clip(np.linalg.norm(source_features, axis=1, keepdims=True), 1e-8, None)
    target_norm = target_features / np.clip(np.linalg.norm(target_features, axis=1, keepdims=True), 1e-8, None)
    if source_marker_features is not None and target_marker_features is not None:
        source_marker_norm = source_marker_features / np.clip(np.linalg.norm(source_marker_features, axis=1, keepdims=True), 1e-8, None)
        target_marker_norm = target_marker_features / np.clip(np.linalg.norm(target_marker_features, axis=1, keepdims=True), 1e-8, None)
        marker_sim = target_marker_norm @ source_marker_norm.T
    else:
        marker_sim = None

    feature_topk = max(1, min(int(feature_topk), source_norm.shape[0]))
    feature_sim = target_norm @ source_norm.T
    topk_idx = np.argpartition(
        -feature_sim,
        kth=max(feature_topk - 1, 0),
        axis=1,
    )[:, :feature_topk]

    coord_scale = max(float(np.std(train_coords)), 1e-6)
    padded_weights = np.zeros((target_norm.shape[0], feature_topk), dtype=np.float32)
    for row_idx in range(target_norm.shape[0]):
        candidate_idx = topk_idx[row_idx].astype(np.int64)
        sim = feature_sim[row_idx, candidate_idx]
        if marker_sim is not None and float(marker_beta) > 0:
            sim = sim + float(marker_beta) * marker_sim[row_idx, candidate_idx]
        dist = np.linalg.norm(train_coords[candidate_idx] - pred_coords[row_idx], axis=1)
        logits = float(beta) * sim - float(gamma) * dist / coord_scale
        logits = logits - np.max(logits)
        weights = np.exp(logits)
        weights = weights / np.clip(weights.sum(), 1e-8, None)
        padded_weights[row_idx] = weights.astype(np.float32)
    return topk_idx.astype(np.int64), padded_weights


def _merge_sparse_candidates(
    base_indices: np.ndarray,
    base_weights: np.ndarray,
    extra_indices: np.ndarray,
    extra_weights: np.ndarray,
    *,
    base_weight: float,
    extra_weight: float,
    sharpen_power: float,
    final_topk: int,
    adaptive_sharpen: bool,
    adaptive_sharpen_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    merged_indices: list[np.ndarray] = []
    merged_weights: list[np.ndarray] = []
    keep_topk = max(1, int(final_topk))

    for row_idx in range(base_indices.shape[0]):
        weight_map: dict[int, float] = {}

        for idx, weight in zip(base_indices[row_idx], base_weights[row_idx], strict=True):
            idx = int(idx)
            if idx < 0 or weight <= 0:
                continue
            weight_map[idx] = weight_map.get(idx, 0.0) + float(base_weight * weight)

        for idx, weight in zip(extra_indices[row_idx], extra_weights[row_idx], strict=True):
            idx = int(idx)
            if idx < 0 or weight <= 0:
                continue
            weight_map[idx] = weight_map.get(idx, 0.0) + float(extra_weight * weight)

        if not weight_map:
            merged_indices.append(np.asarray([-1], dtype=np.int64))
            merged_weights.append(np.asarray([0.0], dtype=np.float32))
            continue

        items = sorted(weight_map.items(), key=lambda item: item[1], reverse=True)[:keep_topk]
        row_indices = np.asarray([item[0] for item in items], dtype=np.int64)
        row_weights = np.asarray([item[1] for item in items], dtype=np.float32)
        adaptive_power = float(sharpen_power)
        if adaptive_sharpen and len(row_weights) > 1:
            row_norm = row_weights / np.clip(row_weights.sum(), 1e-8, None)
            entropy = float(-np.sum(row_norm * np.log(row_norm + 1e-8)) / np.log(len(row_norm)))
            entropy = min(max(entropy, 0.0), 1.0)
            adaptive_power = float(sharpen_power) + (1.0 - entropy) * max(float(adaptive_sharpen_max) - float(sharpen_power), 0.0)
        if adaptive_power != 1.0:
            positive = row_weights > 0
            row_weights[positive] = np.power(row_weights[positive], adaptive_power)
        row_weights = row_weights / np.clip(row_weights.sum(), 1e-8, None)
        merged_indices.append(row_indices)
        merged_weights.append(row_weights.astype(np.float32))

    max_len = max(len(indices) for indices in merged_indices)
    padded_indices = np.full((len(merged_indices), max_len), -1, dtype=np.int64)
    padded_weights = np.zeros((len(merged_weights), max_len), dtype=np.float32)
    for row_idx, (indices, weights) in enumerate(zip(merged_indices, merged_weights, strict=True)):
        padded_indices[row_idx, : len(indices)] = indices
        padded_weights[row_idx, : len(weights)] = weights
    return padded_indices, padded_weights


def adapt_config_for_platform(
    config: TrainConfig,
    source_refine_x: np.ndarray | None,
    target_refine_x: np.ndarray | None,
    coords: np.ndarray,
    query_cells: int,
) -> TrainConfig:
    if not config.platform_adaptive:
        return config

    gene_dim = int(source_refine_x.shape[1]) if source_refine_x is not None and source_refine_x.ndim == 2 else int(coords.shape[1])
    n_spots = int(coords.shape[0])
    query_to_spot = float(query_cells) / max(float(n_spots), 1.0)

    cfg = TrainConfig(**vars(config))
    if gene_dim <= 300:
        cfg.global_feature_topk = min(max(cfg.global_feature_topk // 2, 24), n_spots)
        cfg.global_candidate_blend = min(cfg.global_candidate_blend, 0.10)
        cfg.final_topk = min(cfg.final_topk, 64)
        cfg.transport_blend = max(cfg.transport_blend, 0.42)
        cfg.spot_decoder_prior = max(cfg.spot_decoder_prior, 0.16)
        cfg.spot_decoder_mass_weight = max(cfg.spot_decoder_mass_weight, 0.10)
        cfg.celltype_prior_strength = min(max(cfg.celltype_prior_strength, 0.16), 0.22)
    else:
        cfg.global_feature_topk = min(max(cfg.global_feature_topk, 96), n_spots)
        cfg.global_candidate_blend = max(cfg.global_candidate_blend, 0.22)
        if n_spots <= 1500 or query_to_spot >= 1.5:
            cfg.final_topk = max(cfg.final_topk, 96)
            cfg.transport_blend = max(cfg.transport_blend, 0.48)
            cfg.spot_decoder_mass_weight = max(cfg.spot_decoder_mass_weight, 0.16)
            cfg.spot_decoder_prior = max(cfg.spot_decoder_prior, 0.16)
            cfg.celltype_prior_strength = max(cfg.celltype_prior_strength, 0.28)
    return cfg


def infer_spot_celltype_prior(
    source_features: np.ndarray,
    target_features: np.ndarray,
    target_celltypes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    labels = np.asarray(target_celltypes)
    if labels.size == 0:
        return None
    unique_labels, label_codes = np.unique(labels.astype(str), return_inverse=True)
    if unique_labels.size < 2:
        return None

    source_x = np.asarray(source_features, dtype=np.float32)
    target_x = np.asarray(target_features, dtype=np.float32)
    source_x = np.nan_to_num(source_x, nan=0.0, posinf=0.0, neginf=0.0)
    target_x = np.nan_to_num(target_x, nan=0.0, posinf=0.0, neginf=0.0)

    centroids = np.zeros((unique_labels.size, target_x.shape[1]), dtype=np.float32)
    for idx in range(unique_labels.size):
        mask = label_codes == idx
        if not np.any(mask):
            continue
        centroids[idx] = target_x[mask].mean(axis=0)
    global_center = target_x.mean(axis=0, keepdims=True)
    marker_proto = np.clip(centroids - global_center, a_min=0.0, a_max=None)
    marker_norm = marker_proto / np.clip(np.linalg.norm(marker_proto, axis=1, keepdims=True), 1e-8, None)

    source_norm = source_x / np.clip(np.linalg.norm(source_x, axis=1, keepdims=True), 1e-8, None)
    centroid_norm = centroids / np.clip(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-8, None)
    cosine_score = source_norm @ centroid_norm.T
    marker_score = source_norm @ marker_norm.T
    score = 0.65 * cosine_score + 0.35 * marker_score
    score = score - score.max(axis=1, keepdims=True)
    prior = np.exp(score)
    prior = prior / np.clip(prior.sum(axis=1, keepdims=True), 1e-8, None)
    return prior.astype(np.float32), unique_labels.astype(str), label_codes.astype(np.int64)


def refine_sparse_weights_with_celltype_prior(
    sparse_indices: np.ndarray,
    sparse_weights: np.ndarray,
    *,
    spot_celltype_prior: np.ndarray,
    target_celltype_codes: np.ndarray,
    strength: float,
) -> np.ndarray:
    if float(strength) <= 0:
        return sparse_weights.astype(np.float32)

    weights = sparse_weights.astype(np.float32).copy()
    log_prior = np.log(np.clip(np.asarray(spot_celltype_prior, dtype=np.float32), 1e-6, None))
    codes = np.asarray(target_celltype_codes, dtype=np.int64)
    for cell_idx in range(min(sparse_indices.shape[0], codes.shape[0])):
        valid = sparse_indices[cell_idx] >= 0
        if not np.any(valid):
            continue
        label_idx = int(codes[cell_idx])
        row_indices = sparse_indices[cell_idx, valid]
        base = np.log(np.clip(weights[cell_idx, valid], 1e-8, None))
        logits = base + float(strength) * log_prior[row_indices, label_idx]
        logits = logits - np.max(logits)
        row_weights = np.exp(logits)
        row_weights = row_weights / np.clip(row_weights.sum(), 1e-8, None)
        weights[cell_idx, valid] = row_weights.astype(np.float32)
    return weights.astype(np.float32)


def align_target_type_distributions(
    target_celltypes: np.ndarray,
    celltype_names: tuple[str, ...] | list[str] | np.ndarray,
) -> np.ndarray | None:
    labels = np.asarray(target_celltypes).astype(str)
    names = np.asarray(celltype_names).astype(str)
    if labels.size == 0 or names.size == 0:
        return None
    name_to_idx = {name: idx for idx, name in enumerate(names.tolist())}
    matched = [name_to_idx.get(label) for label in labels.tolist()]
    if not any(idx is not None for idx in matched):
        return None
    out = np.full((labels.size, names.size), 1e-4, dtype=np.float32)
    for row_idx, match in enumerate(matched):
        if match is not None:
            out[row_idx, :] = 1e-4
            out[row_idx, int(match)] = 1.0
    out = out / np.clip(out.sum(axis=1, keepdims=True), 1e-8, None)
    return out.astype(np.float32)


def refine_sparse_weights_with_marker_consistency(
    sparse_indices: np.ndarray,
    sparse_weights: np.ndarray,
    *,
    source_marker_features: np.ndarray,
    target_marker_features: np.ndarray,
    source_type_probs: np.ndarray | None,
    target_type_probs: np.ndarray | None,
    target_type_confidence: np.ndarray | None,
    strength: float,
    min_conf: float,
    type_beta: float,
) -> np.ndarray:
    if float(strength) <= 0:
        return sparse_weights.astype(np.float32)

    source_marker = np.asarray(source_marker_features, dtype=np.float32)
    target_marker = np.asarray(target_marker_features, dtype=np.float32)
    if source_marker.ndim != 2 or target_marker.ndim != 2:
        return sparse_weights.astype(np.float32)
    source_marker = source_marker / np.clip(np.linalg.norm(source_marker, axis=1, keepdims=True), 1e-8, None)
    target_marker = target_marker / np.clip(np.linalg.norm(target_marker, axis=1, keepdims=True), 1e-8, None)

    if source_type_probs is not None:
        source_type_probs = np.asarray(source_type_probs, dtype=np.float32)
        source_type_probs = np.clip(source_type_probs, 1e-8, None)
        source_type_probs = source_type_probs / np.clip(source_type_probs.sum(axis=1, keepdims=True), 1e-8, None)
        source_entropy = -np.sum(source_type_probs * np.log(source_type_probs), axis=1)
        if source_type_probs.shape[1] > 1:
            source_entropy = source_entropy / np.log(source_type_probs.shape[1])
        source_certainty = 1.0 - np.clip(source_entropy, 0.0, 1.0)
    else:
        source_certainty = None

    if target_type_probs is not None:
        target_type_probs = np.asarray(target_type_probs, dtype=np.float32)
        target_type_probs = np.clip(target_type_probs, 1e-8, None)
        target_type_probs = target_type_probs / np.clip(target_type_probs.sum(axis=1, keepdims=True), 1e-8, None)

    if target_type_confidence is None:
        target_type_confidence = np.ones(target_marker.shape[0], dtype=np.float32)
    else:
        target_type_confidence = np.asarray(target_type_confidence, dtype=np.float32)

    weights = sparse_weights.astype(np.float32).copy()
    for cell_idx in range(min(sparse_indices.shape[0], target_marker.shape[0])):
        confidence = float(target_type_confidence[cell_idx])
        if confidence < float(min_conf):
            continue
        valid = sparse_indices[cell_idx] >= 0
        if not np.any(valid):
            continue
        row_indices = sparse_indices[cell_idx, valid]
        marker_score = source_marker[row_indices] @ target_marker[cell_idx]
        score = marker_score.astype(np.float32)
        if (
            source_type_probs is not None
            and target_type_probs is not None
            and source_type_probs.shape[1] == target_type_probs.shape[1]
            and float(type_beta) > 0
        ):
            type_score = np.sum(source_type_probs[row_indices] * target_type_probs[cell_idx][None, :], axis=1)
            if source_certainty is not None:
                type_score = type_score * (0.5 + 0.5 * source_certainty[row_indices])
            score = score + float(type_beta) * type_score.astype(np.float32)
        logits = np.log(np.clip(weights[cell_idx, valid], 1e-8, None)) + float(strength) * confidence * score
        logits = logits - np.max(logits)
        row_weights = np.exp(logits)
        row_weights = row_weights / np.clip(row_weights.sum(), 1e-8, None)
        weights[cell_idx, valid] = row_weights.astype(np.float32)
    return weights.astype(np.float32)


def refine_sparse_weights_with_type_distributions(
    sparse_indices: np.ndarray,
    sparse_weights: np.ndarray,
    *,
    source_type_probs: np.ndarray,
    target_type_probs: np.ndarray,
    strength: float,
) -> np.ndarray:
    if float(strength) <= 0:
        return sparse_weights.astype(np.float32)

    source_probs = np.asarray(source_type_probs, dtype=np.float32)
    target_probs = np.asarray(target_type_probs, dtype=np.float32)
    if source_probs.ndim != 2 or target_probs.ndim != 2:
        return sparse_weights.astype(np.float32)
    if source_probs.shape[1] != target_probs.shape[1]:
        return sparse_weights.astype(np.float32)

    source_probs = np.clip(source_probs, 1e-6, None)
    source_probs = source_probs / np.clip(source_probs.sum(axis=1, keepdims=True), 1e-8, None)
    target_probs = np.clip(target_probs, 1e-6, None)
    target_probs = target_probs / np.clip(target_probs.sum(axis=1, keepdims=True), 1e-8, None)

    weights = sparse_weights.astype(np.float32).copy()
    for cell_idx in range(min(sparse_indices.shape[0], target_probs.shape[0])):
        valid = sparse_indices[cell_idx] >= 0
        if not np.any(valid):
            continue
        row_indices = sparse_indices[cell_idx, valid]
        source_rows = source_probs[row_indices]
        target_row = target_probs[cell_idx]
        similarity = np.sum(target_row[None, :] * np.log(source_rows + 1e-8), axis=1)
        logits = np.log(np.clip(weights[cell_idx, valid], 1e-8, None)) + float(strength) * similarity
        logits = logits - np.max(logits)
        row_weights = np.exp(logits)
        row_weights = row_weights / np.clip(row_weights.sum(), 1e-8, None)
        weights[cell_idx, valid] = row_weights.astype(np.float32)
    return weights.astype(np.float32)


def _coords_from_sparse(
    sparse_indices: np.ndarray,
    sparse_weights: np.ndarray,
    coords: np.ndarray,
) -> np.ndarray:
    out = np.zeros((sparse_indices.shape[0], coords.shape[1]), dtype=np.float32)
    for row_idx in range(sparse_indices.shape[0]):
        valid = sparse_indices[row_idx] >= 0
        if not np.any(valid):
            continue
        row_indices = sparse_indices[row_idx, valid]
        row_weights = sparse_weights[row_idx, valid]
        row_weights = row_weights / np.clip(row_weights.sum(), 1e-8, None)
        out[row_idx] = np.sum(coords[row_indices] * row_weights[:, None], axis=0)
    return out.astype(np.float32)


def refine_sparse_weights_by_expression(
    source_features: np.ndarray,
    target_features: np.ndarray,
    sparse_indices: np.ndarray,
    sparse_weights: np.ndarray,
    *,
    steps: int,
    lr: float,
    prior_strength: float,
) -> np.ndarray:
    source_latent = source_features.astype(np.float32)
    target_latent = target_features.astype(np.float32)
    source_latent = source_latent / np.clip(np.linalg.norm(source_latent, axis=1, keepdims=True), 1e-8, None)
    target_latent = target_latent / np.clip(np.linalg.norm(target_latent, axis=1, keepdims=True), 1e-8, None)

    weights = sparse_weights.astype(np.float32).copy()
    prior = sparse_weights.astype(np.float32).copy()
    prior = prior / np.clip(prior.sum(axis=1, keepdims=True), 1e-8, None)
    log_prior = np.log(prior + 1e-8)

    n_spots, latent_dim = source_latent.shape
    for _ in range(max(int(steps), 0)):
        reconstruction = np.zeros((n_spots, latent_dim), dtype=np.float32)
        for cell_idx in range(sparse_indices.shape[0]):
            valid = sparse_indices[cell_idx] >= 0
            if not np.any(valid):
                continue
            row_indices = sparse_indices[cell_idx, valid]
            row_weights = weights[cell_idx, valid]
            row_weights = row_weights / np.clip(row_weights.sum(), 1e-8, None)
            reconstruction[row_indices] += row_weights[:, None] * target_latent[cell_idx]

        residual = reconstruction - source_latent
        for cell_idx in range(sparse_indices.shape[0]):
            valid = sparse_indices[cell_idx] >= 0
            if not np.any(valid):
                continue
            row_indices = sparse_indices[cell_idx, valid]
            row_grad = residual[row_indices] @ target_latent[cell_idx]
            logits = (
                np.log(weights[cell_idx, valid] + 1e-8)
                - float(lr) * row_grad
                + float(prior_strength) * log_prior[cell_idx, valid]
            )
            logits = logits - np.max(logits)
            row_weights = np.exp(logits)
            row_weights = row_weights / np.clip(row_weights.sum(), 1e-8, None)
            weights[cell_idx, valid] = row_weights.astype(np.float32)
    return weights.astype(np.float32)


def refine_sparse_weights_with_spot_decoder(
    source_features: np.ndarray,
    target_features: np.ndarray,
    sparse_indices: np.ndarray,
    sparse_weights: np.ndarray,
    *,
    source_marker_features: np.ndarray | None,
    target_marker_features: np.ndarray | None,
    mass_prior: np.ndarray | None,
    spot_celltype_prior: np.ndarray | None,
    target_celltype_codes: np.ndarray | None,
    steps: int,
    lr: float,
    prior_strength: float,
    expr_weight: float,
    marker_weight: float,
    cosine_weight: float,
    mass_weight: float,
    celltype_weight: float,
    entropy_weight: float,
    confidence_scale: float,
    temperature: float,
    device: torch.device,
) -> np.ndarray:
    if max(int(steps), 0) <= 0:
        return sparse_weights.astype(np.float32)

    valid_mask_np = sparse_indices >= 0
    if not np.any(valid_mask_np):
        return sparse_weights.astype(np.float32)

    source_latent = np.asarray(source_features, dtype=np.float32)
    target_latent = np.asarray(target_features, dtype=np.float32)
    source_latent = source_latent / np.clip(np.linalg.norm(source_latent, axis=1, keepdims=True), 1e-8, None)
    target_latent = target_latent / np.clip(np.linalg.norm(target_latent, axis=1, keepdims=True), 1e-8, None)

    source_t = torch.tensor(source_latent, dtype=torch.float32, device=device)
    target_t = torch.tensor(target_latent, dtype=torch.float32, device=device)
    if source_marker_features is not None and target_marker_features is not None and float(marker_weight) > 0:
        source_marker_latent = np.asarray(source_marker_features, dtype=np.float32)
        target_marker_latent = np.asarray(target_marker_features, dtype=np.float32)
        source_marker_latent = source_marker_latent / np.clip(np.linalg.norm(source_marker_latent, axis=1, keepdims=True), 1e-8, None)
        target_marker_latent = target_marker_latent / np.clip(np.linalg.norm(target_marker_latent, axis=1, keepdims=True), 1e-8, None)
        source_marker_t = torch.tensor(source_marker_latent, dtype=torch.float32, device=device)
        target_marker_t = torch.tensor(target_marker_latent, dtype=torch.float32, device=device)
        use_marker_term = True
    else:
        source_marker_t = None
        target_marker_t = None
        use_marker_term = False

    sparse_indices_safe = np.where(valid_mask_np, sparse_indices, 0).astype(np.int64)
    index_t = torch.tensor(sparse_indices_safe, dtype=torch.long, device=device)
    valid_mask_t = torch.tensor(valid_mask_np, dtype=torch.bool, device=device)

    prior_np = sparse_weights.astype(np.float32).copy()
    prior_np *= valid_mask_np.astype(np.float32)
    prior_np = prior_np / np.clip(prior_np.sum(axis=1, keepdims=True), 1e-8, None)
    prior_t = torch.tensor(prior_np, dtype=torch.float32, device=device)
    logits = torch.log(prior_t + 1e-8).detach().clone().requires_grad_(True)

    row_counts = valid_mask_t.sum(dim=1).clamp(min=1).float()
    row_entropy = -(prior_t * torch.log(prior_t + 1e-8)).sum(dim=1) / torch.log(row_counts + 1e-8)
    row_entropy = torch.nan_to_num(row_entropy, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
    row_prior_strength = float(prior_strength) * (
        0.35 + float(confidence_scale) * (1.0 - row_entropy)
    )

    if mass_prior is None:
        mass_prior_np = np.asarray(prior_np, dtype=np.float32)
        mass_prior_np = np.zeros(source_latent.shape[0], dtype=np.float32)
        valid_rows = sparse_indices_safe.reshape(-1)
        valid_weights = prior_np.reshape(-1)
        np.add.at(mass_prior_np, valid_rows, valid_weights)
    else:
        mass_prior_np = np.asarray(mass_prior, dtype=np.float32).copy()
    mass_prior_np = np.clip(mass_prior_np, 1e-8, None)
    mass_prior_np = mass_prior_np / np.clip(mass_prior_np.sum(), 1e-8, None)
    mass_prior_t = torch.tensor(mass_prior_np, dtype=torch.float32, device=device)
    use_celltype_term = (
        spot_celltype_prior is not None
        and target_celltype_codes is not None
        and float(celltype_weight) > 0
    )
    if use_celltype_term:
        spot_celltype_prior_np = np.asarray(spot_celltype_prior, dtype=np.float32)
        spot_celltype_prior_np = np.clip(spot_celltype_prior_np, 1e-8, None)
        spot_celltype_prior_np = spot_celltype_prior_np / np.clip(
            spot_celltype_prior_np.sum(axis=1, keepdims=True),
            1e-8,
            None,
        )
        spot_celltype_prior_t = torch.tensor(spot_celltype_prior_np, dtype=torch.float32, device=device)
        target_codes_t = torch.tensor(np.asarray(target_celltype_codes, dtype=np.int64), dtype=torch.long, device=device)
        n_celltypes = int(spot_celltype_prior_np.shape[1])
    else:
        spot_celltype_prior_t = None
        target_codes_t = None
        n_celltypes = 0

    optimizer = torch.optim.Adam([logits], lr=float(lr))

    best_loss = float("inf")
    best_weights: torch.Tensor | None = None
    temperature = max(float(temperature), 1e-3)

    for _ in range(max(int(steps), 0)):
        optimizer.zero_grad(set_to_none=True)

        masked_logits = logits / temperature
        masked_logits = masked_logits.masked_fill(~valid_mask_t, -1e9)
        weights_t = torch.softmax(masked_logits, dim=1)
        weights_t = weights_t * valid_mask_t.float()
        weights_t = weights_t / weights_t.sum(dim=1, keepdim=True).clamp_min(1e-8)

        spot_sum = torch.zeros(
            (source_t.shape[0], target_t.shape[1]),
            dtype=torch.float32,
            device=device,
        )
        if use_marker_term and source_marker_t is not None and target_marker_t is not None:
            spot_marker_sum = torch.zeros(
                (source_marker_t.shape[0], target_marker_t.shape[1]),
                dtype=torch.float32,
                device=device,
            )
        else:
            spot_marker_sum = None
        spot_mass = torch.zeros(source_t.shape[0], dtype=torch.float32, device=device)
        if use_celltype_term:
            spot_type_mass = torch.zeros(
                (source_t.shape[0], n_celltypes),
                dtype=torch.float32,
                device=device,
            )
        else:
            spot_type_mass = None
        for candidate_col in range(index_t.shape[1]):
            valid_col = valid_mask_t[:, candidate_col]
            if not torch.any(valid_col):
                continue
            spots_col = index_t[valid_col, candidate_col]
            weights_col = weights_t[valid_col, candidate_col]
            weighted_target = target_t[valid_col] * weights_col.unsqueeze(1)
            spot_sum.index_add_(0, spots_col, weighted_target)
            if spot_marker_sum is not None and target_marker_t is not None:
                weighted_marker = target_marker_t[valid_col] * weights_col.unsqueeze(1)
                spot_marker_sum.index_add_(0, spots_col, weighted_marker)
            spot_mass.index_add_(0, spots_col, weights_col)
            if use_celltype_term and spot_type_mass is not None and target_codes_t is not None:
                codes_col = target_codes_t[valid_col]
                spot_type_mass.index_put_((spots_col, codes_col), weights_col, accumulate=True)

        spot_embed = spot_sum / spot_mass.clamp_min(1e-6).unsqueeze(1)
        expr_loss = F.mse_loss(spot_embed, source_t)
        cosine_loss = 1.0 - F.cosine_similarity(spot_embed, source_t, dim=1).mean()
        if spot_marker_sum is not None and source_marker_t is not None:
            spot_marker_embed = spot_marker_sum / spot_mass.clamp_min(1e-6).unsqueeze(1)
            marker_loss = F.mse_loss(spot_marker_embed, source_marker_t)
            marker_cosine = 1.0 - F.cosine_similarity(spot_marker_embed, source_marker_t, dim=1).mean()
            marker_loss = marker_loss + 0.5 * marker_cosine
        else:
            marker_loss = torch.tensor(0.0, dtype=torch.float32, device=device)

        mass_prob = spot_mass / spot_mass.sum().clamp_min(1e-8)
        mass_loss = torch.sum(
            mass_prob * (torch.log(mass_prob + 1e-8) - torch.log(mass_prior_t + 1e-8))
        )
        if use_celltype_term and spot_type_mass is not None and spot_celltype_prior_t is not None:
            type_prob = spot_type_mass / spot_type_mass.sum(dim=1, keepdim=True).clamp_min(1e-8)
            celltype_kl = type_prob * (torch.log(type_prob + 1e-8) - torch.log(spot_celltype_prior_t + 1e-8))
            valid_spots = spot_mass > 1e-6
            if torch.any(valid_spots):
                celltype_loss = celltype_kl.sum(dim=1)[valid_spots].mean()
            else:
                celltype_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
        else:
            celltype_loss = torch.tensor(0.0, dtype=torch.float32, device=device)

        kl_rows = weights_t * (torch.log(weights_t + 1e-8) - torch.log(prior_t + 1e-8))
        prior_loss = (kl_rows.sum(dim=1) * row_prior_strength).mean()
        entropy_penalty = (weights_t * torch.log(weights_t + 1e-8)).sum(dim=1).mean()

        loss = (
            float(expr_weight) * expr_loss
            + float(marker_weight) * marker_loss
            + float(cosine_weight) * cosine_loss
            + float(mass_weight) * mass_loss
            + float(celltype_weight) * celltype_loss
            + prior_loss
            + float(entropy_weight) * entropy_penalty
        )
        loss.backward()
        optimizer.step()

        loss_value = float(loss.detach().cpu())
        if loss_value < best_loss:
            best_loss = loss_value
            best_weights = weights_t.detach().clone()

    if best_weights is None:
        return sparse_weights.astype(np.float32)
    return best_weights.detach().cpu().numpy().astype(np.float32)


def predict_target(
    model,
    source_x: np.ndarray,
    target_x: np.ndarray,
    source_refine_x: np.ndarray | None,
    target_refine_x: np.ndarray | None,
    source_marker_x: np.ndarray | None,
    target_marker_x: np.ndarray | None,
    source_type_probs: np.ndarray | None,
    target_type_probs: np.ndarray | None,
    target_type_confidence: np.ndarray | None,
    coords: np.ndarray,
    coords_norm: np.ndarray,
    coord_min: np.ndarray,
    coord_span: np.ndarray,
    neighbor_idx: np.ndarray,
    config: TrainConfig,
    device: torch.device,
    target_celltypes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    config = adapt_config_for_platform(config, source_refine_x, target_refine_x, coords, target_x.shape[0])
    fused_coords, _snapped_coords, base_indices, base_weights, _attention_mass, direct_coords = OMNI.predict_target(
        model,
        source_x,
        target_x,
        coords,
        coords_norm,
        coord_min,
        coord_span,
        neighbor_idx,
        config.to_omni(),
        device,
        source_marker_x=source_marker_x,
        target_marker_x=target_marker_x,
    )

    transport_coords, transport_indices, transport_weights = refine_predictions_with_local_transport(
        source_x,
        target_x,
        coords.astype(np.float32),
        fused_coords.astype(np.float32),
        feature_topk=config.transport_feature_topk,
        coord_topk=config.transport_coord_topk,
        beta=config.transport_beta,
        marker_beta=config.transport_marker_beta,
        gamma=config.transport_gamma,
        source_marker_features=source_marker_x,
        target_marker_features=target_marker_x,
    )

    merged_indices, merged_weights = _merge_sparse_candidates(
        base_indices,
        base_weights,
        transport_indices,
        transport_weights,
        base_weight=max(1.0 - float(config.sparse_blend), 0.0),
        extra_weight=float(config.sparse_blend),
        sharpen_power=config.sharpen_power,
        final_topk=config.final_topk,
        adaptive_sharpen=config.adaptive_sharpen,
        adaptive_sharpen_max=config.adaptive_sharpen_max,
    )
    if config.use_global_expr_candidates:
        global_indices, global_weights = build_global_expression_candidates(
            source_x,
            target_x,
            coords.astype(np.float32),
            fused_coords.astype(np.float32),
            feature_topk=config.global_feature_topk,
            beta=config.global_expr_beta,
            marker_beta=config.global_marker_beta,
            gamma=config.global_coord_gamma,
            source_marker_features=source_marker_x,
            target_marker_features=target_marker_x,
        )
        merged_indices, merged_weights = _merge_sparse_candidates(
            merged_indices,
            merged_weights,
            global_indices,
            global_weights,
            base_weight=max(1.0 - float(config.global_candidate_blend), 0.0),
            extra_weight=float(config.global_candidate_blend),
            sharpen_power=config.sharpen_power,
            final_topk=config.final_topk,
            adaptive_sharpen=config.adaptive_sharpen,
            adaptive_sharpen_max=config.adaptive_sharpen_max,
        )
    spot_celltype_prior = None
    target_celltype_codes = None
    target_type_probs = None
    source_type_probs = None
    use_learned_type_probs = (
        getattr(model, "composition_head", None) is not None
        and (
            float(config.source_comp_weight) > 0
            or float(config.target_cls_weight) > 0
            or float(config.mixture_comp_weight) > 0
        )
    )
    if use_learned_type_probs:
        with torch.no_grad():
            source_tensor = torch.tensor(source_x, dtype=torch.float32, device=device)
            target_tensor = torch.tensor(target_x, dtype=torch.float32, device=device)
            neighbor_tensor = torch.tensor(neighbor_idx, dtype=torch.long, device=device)
            two_hop_tensor = torch.tensor(
                OMNI.build_two_hop_indices(neighbor_idx, width=max(8, neighbor_idx.shape[1])),
                dtype=torch.long,
                device=device,
            )
            source_marker_tensor = (
                torch.tensor(source_marker_x, dtype=torch.float32, device=device)
                if source_marker_x is not None
                else None
            )
            target_marker_tensor = (
                torch.tensor(target_marker_x, dtype=torch.float32, device=device)
                if target_marker_x is not None
                else None
            )
            source_coord_features, source_proto_features = model.encode_source(
                source_tensor,
                neighbor_tensor,
                two_hop_tensor,
                source_marker_tensor,
            )
            target_coord_features, target_proto_features = model.encode_target(target_tensor, target_marker_tensor)
            source_type_t = model.predict_composition_probs(source_coord_features, source_proto_features)
            target_type_t = model.predict_composition_probs(target_coord_features, target_proto_features)
            if source_type_t is not None and target_type_t is not None:
                source_type_probs = source_type_t.cpu().numpy().astype(np.float32)
                target_type_probs = target_type_t.cpu().numpy().astype(np.float32)
                spot_celltype_prior = source_type_probs
    if spot_celltype_prior is None and config.use_celltype_prior_refine and target_celltypes is not None and source_refine_x is not None and target_refine_x is not None:
        celltype_prior = infer_spot_celltype_prior(source_refine_x, target_refine_x, target_celltypes)
        if celltype_prior is not None:
            spot_celltype_prior, _celltype_names, target_celltype_codes = celltype_prior
    if target_celltypes is not None and hasattr(model, "celltype_names"):
        aligned_target_probs = align_target_type_distributions(target_celltypes, getattr(model, "celltype_names"))
        if aligned_target_probs is not None:
            target_type_probs = aligned_target_probs
    attention_mass_prior = OMNI.attention_mass_from_sparse(merged_indices, merged_weights, coords.shape[0])
    if config.use_spot_decoder_refine:
        refine_source = source_x if source_refine_x is None else source_refine_x
        refine_target = target_x if target_refine_x is None else target_refine_x
        decoder_steps = int(config.spot_decoder_steps)
        approx_complexity = (
            int(merged_indices.shape[0])
            * int(merged_indices.shape[1])
            * int(refine_target.shape[1] if refine_target.ndim == 2 else 1)
        )
        if approx_complexity > 250_000_000:
            refine_source = source_x
            refine_target = target_x
            decoder_steps = min(decoder_steps, 14)
        merged_weights = refine_sparse_weights_with_spot_decoder(
            refine_source,
            refine_target,
            merged_indices,
            merged_weights,
            source_marker_features=source_marker_x,
            target_marker_features=target_marker_x,
            mass_prior=attention_mass_prior,
            spot_celltype_prior=spot_celltype_prior,
            target_celltype_codes=target_celltype_codes,
            steps=decoder_steps,
            lr=config.spot_decoder_lr,
            prior_strength=config.spot_decoder_prior,
            expr_weight=config.spot_decoder_expr_weight,
            marker_weight=config.spot_decoder_marker_weight,
            cosine_weight=config.spot_decoder_cosine_weight,
            mass_weight=config.spot_decoder_mass_weight,
            celltype_weight=config.spot_decoder_celltype_weight,
            entropy_weight=config.spot_decoder_entropy_weight,
            confidence_scale=config.spot_decoder_confidence_scale,
            temperature=config.spot_decoder_temperature,
            device=device,
        )
    if (
        config.use_marker_consistency_refine
        and source_marker_x is not None
        and target_marker_x is not None
    ):
        merged_weights = refine_sparse_weights_with_marker_consistency(
            merged_indices,
            merged_weights,
            source_marker_features=source_marker_x,
            target_marker_features=target_marker_x,
            source_type_probs=source_type_probs,
            target_type_probs=target_type_probs,
            target_type_confidence=target_type_confidence,
            strength=config.marker_refine_strength,
            min_conf=config.marker_refine_min_conf,
            type_beta=config.marker_refine_type_beta,
        )
    if spot_celltype_prior is not None and target_type_probs is not None:
        merged_weights = refine_sparse_weights_with_type_distributions(
            merged_indices,
            merged_weights,
            source_type_probs=spot_celltype_prior,
            target_type_probs=target_type_probs,
            strength=config.celltype_prior_strength,
        )
    elif spot_celltype_prior is not None and target_celltype_codes is not None:
        merged_weights = refine_sparse_weights_with_celltype_prior(
            merged_indices,
            merged_weights,
            spot_celltype_prior=spot_celltype_prior,
            target_celltype_codes=target_celltype_codes,
            strength=config.celltype_prior_strength,
        )
    if config.use_expr_guidance:
        merged_weights = refine_sparse_weights_by_expression(
            source_x if source_refine_x is None else source_refine_x,
            target_x if target_refine_x is None else target_refine_x,
            merged_indices,
            merged_weights,
            steps=config.expr_guidance_steps,
            lr=config.expr_guidance_lr,
            prior_strength=config.expr_guidance_prior,
        )

    sparse_coords = _coords_from_sparse(merged_indices, merged_weights, coords.astype(np.float32))
    final_coords = (
        (1.0 - float(config.transport_blend)) * fused_coords.astype(np.float32)
        + float(config.transport_blend) * sparse_coords
    )
    final_norm = (final_coords - coord_min.astype(np.float32)) / np.clip(coord_span.astype(np.float32), 1e-8, None)
    final_norm = np.clip(final_norm, 0.0, 1.0)

    snapped_idx = OMNI.snap_predictions_to_reference_spots(
        final_norm.astype(np.float32),
        merged_indices.astype(np.int64),
        merged_weights.astype(np.float32),
        coords_norm.astype(np.float32),
        capacity_factor=config.capacity_factor,
    )
    snapped_coords = coords[snapped_idx]
    attention_mass = OMNI.attention_mass_from_sparse(merged_indices, merged_weights, coords.shape[0])

    return (
        final_coords.astype(np.float32),
        snapped_coords.astype(np.float32),
        merged_indices.astype(np.int64),
        merged_weights.astype(np.float32),
        attention_mass.astype(np.float32),
        direct_coords.astype(np.float32),
    )
