#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Hybrid dual-head spatial mapper.

Design goals:
1. Preserve the strong coordinate recovery behavior of the baseline residual mapper.
2. Add a prototype-attention branch that outputs sparse spot weights for composition recovery.
3. Keep the runtime small enough for the local benchmark pipeline.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


COL_CLUSTER = "celltype_final"
GLOBAL_SEED = 17


def seed_everything(seed: int = GLOBAL_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def preprocess(adata: ad.AnnData) -> ad.AnnData:
    adata = adata.copy()
    adata.var_names_make_unique()
    if adata.n_vars <= 300:
        min_genes = max(5, min(50, max(5, int(round(adata.n_vars * 0.05)))))
    elif adata.n_vars <= 1000:
        min_genes = max(10, min(50, max(10, int(round(adata.n_vars * 0.10)))))
    else:
        min_genes = max(20, min(50, max(20, int(round(adata.n_vars * 0.20)))))
    min_cells = max(2, min(3, max(2, int(round(adata.n_obs * 0.002)))))
    sc.pp.filter_cells(adata, min_genes=min_genes)
    sc.pp.filter_genes(adata, min_cells=min_cells)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata


def ensure_spatial(adata: ad.AnnData) -> None:
    if "spatial" in adata.obsm:
        return
    if {"location_x", "location_y"} <= set(adata.obs.columns):
        adata.obsm["spatial"] = np.column_stack((adata.obs["location_x"], adata.obs["location_y"]))
        return
    raise ValueError("No spatial coordinates found in the source dataset.")


def select_hvg(adata1: ad.AnnData, adata2: ad.AnnData, n_top: int = 2000) -> tuple[ad.AnnData, ad.AnnData]:
    n_top = max(64, min(n_top, adata1.n_vars, adata2.n_vars))
    sc.pp.highly_variable_genes(adata1, n_top_genes=n_top, flavor="seurat_v3")
    sc.pp.highly_variable_genes(adata2, n_top_genes=n_top, flavor="seurat_v3")
    genes = adata1.var[adata1.var["highly_variable"]].index.intersection(
        adata2.var[adata2.var["highly_variable"]].index
    )
    if len(genes) < 64:
        genes = adata1.var_names.intersection(adata2.var_names)
    return adata1[:, genes].copy(), adata2[:, genes].copy()


def build_knn_indices(coords: np.ndarray, neighbors: int = 8) -> np.ndarray:
    neighbors = max(2, min(neighbors + 1, coords.shape[0]))
    graph = NearestNeighbors(n_neighbors=neighbors)
    graph.fit(coords)
    _, indices = graph.kneighbors(coords)
    return indices[:, 1:]


def safe_coord_norm(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coord_min = coords.min(axis=0)
    coord_max = coords.max(axis=0)
    coord_span = np.where((coord_max - coord_min) == 0, 1.0, coord_max - coord_min)
    return (coords - coord_min) / coord_span, coord_min, coord_span


def build_region_labels(coords_norm: np.ndarray, grid_size: int = 6) -> tuple[np.ndarray, int]:
    grid_size = max(2, int(grid_size))
    clipped = np.clip(coords_norm, 0.0, 1.0 - 1e-6)
    bins = np.floor(clipped * grid_size).astype(np.int64)
    raw_labels = bins[:, 0] * grid_size + bins[:, 1]
    _unique, compact_labels = np.unique(raw_labels, return_inverse=True)
    return compact_labels.astype(np.int64), int(compact_labels.max()) + 1


def softmax_numpy(values: np.ndarray) -> np.ndarray:
    values = values - np.max(values)
    exp_values = np.exp(values)
    denom = np.sum(exp_values)
    if denom <= 0:
        return np.full_like(values, 1.0 / max(len(values), 1))
    return exp_values / denom


def release_torch_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


@dataclass
class PreparedData:
    source_adata: ad.AnnData
    target_adata: ad.AnnData
    target_raw: ad.AnnData
    source_x: np.ndarray
    target_x: np.ndarray
    coords: np.ndarray
    coords_norm: np.ndarray
    coord_min: np.ndarray
    coord_span: np.ndarray
    neighbor_idx: np.ndarray
    gene_names: list[str]
    pca_components_matrix: np.ndarray


def prepare_mapping_inputs(
    source_path: str,
    target_path: str,
    *,
    n_top_genes: int = 2000,
    pca_components: int = 64,
) -> PreparedData:
    source = preprocess(sc.read_h5ad(source_path))
    target = preprocess(sc.read_h5ad(target_path))
    target_raw = target.copy()

    source.X = to_dense(source.X).astype(np.float32)
    target.X = to_dense(target.X).astype(np.float32)
    ensure_spatial(source)

    source, target = select_hvg(source, target, n_top=n_top_genes)
    gene_names = [str(gene) for gene in source.var_names]

    scaler = StandardScaler()
    source_scaled = scaler.fit_transform(np.asarray(source.X)).astype(np.float32)
    target_scaled = scaler.transform(np.asarray(target.X)).astype(np.float32)

    resolved_components = max(
        8,
        min(
            pca_components,
            source_scaled.shape[1],
            source_scaled.shape[0],
            target_scaled.shape[0],
        ),
    )
    pca = PCA(n_components=resolved_components)
    source_x = pca.fit_transform(source_scaled).astype(np.float32)
    target_x = pca.transform(target_scaled).astype(np.float32)

    coords = np.asarray(source.obsm["spatial"]).astype(np.float32)
    coords_norm, coord_min, coord_span = safe_coord_norm(coords)
    neighbor_idx = build_knn_indices(coords, neighbors=8)

    return PreparedData(
        source_adata=source,
        target_adata=target,
        target_raw=target_raw,
        source_x=source_x,
        target_x=target_x,
        coords=coords,
        coords_norm=coords_norm.astype(np.float32),
        coord_min=coord_min.astype(np.float32),
        coord_span=coord_span.astype(np.float32),
        neighbor_idx=neighbor_idx.astype(np.int64),
        gene_names=gene_names,
        pca_components_matrix=pca.components_.astype(np.float32),
    )


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.block(x))


class HybridDualHeadMapper(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.15,
        use_graph_context: bool = True,
        fusion_floor: float = 0.80,
        fusion_range: float = 0.15,
        num_regions: int = 0,
    ) -> None:
        super().__init__()
        self.use_graph_context = use_graph_context
        self.fusion_floor = fusion_floor
        self.fusion_range = fusion_range
        self.num_regions = max(0, int(num_regions))
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.coord_tower = nn.Sequential(
            ResidualBlock(hidden_dim, dropout),
            ResidualBlock(hidden_dim, dropout),
            ResidualBlock(hidden_dim, dropout),
        )
        self.prototype_tower = nn.Sequential(
            ResidualBlock(hidden_dim, dropout),
            ResidualBlock(hidden_dim, dropout),
        )
        if use_graph_context:
            self.graph_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Sigmoid(),
            )
        else:
            self.graph_gate = None
        self.coord_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
            nn.Sigmoid(),
        )
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )
        self.region_head = nn.Linear(hidden_dim, self.num_regions) if self.num_regions > 1 else None
        self.log_temperature = nn.Parameter(torch.tensor(-1.0))

    def encode_shared(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)

    def encode_source(self, x: torch.Tensor, neighbor_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shared = self.encode_shared(x)
        coord_features = self.coord_tower(shared)
        proto_local = self.prototype_tower(shared)
        if not self.use_graph_context or self.graph_gate is None:
            return coord_features, proto_local
        neighbor_mean = proto_local[neighbor_idx].mean(dim=1)
        gate = self.graph_gate(torch.cat([proto_local, neighbor_mean], dim=-1))
        proto_features = gate * neighbor_mean + (1.0 - gate) * proto_local
        return coord_features, proto_features

    def encode_target(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shared = self.encode_shared(x)
        return self.coord_tower(shared), self.prototype_tower(shared)

    def predict_direct_coords(self, coord_features: torch.Tensor) -> torch.Tensor:
        return self.coord_head(coord_features)

    def predict_region_logits(self, coord_features: torch.Tensor) -> torch.Tensor | None:
        if self.region_head is None:
            return None
        return self.region_head(coord_features)

    def local_prototype_transfer(
        self,
        query_features: torch.Tensor,
        memory_features: torch.Tensor,
        memory_coords: torch.Tensor,
        candidate_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = F.normalize(self.query_proj(query_features), dim=-1)
        keys = F.normalize(self.key_proj(memory_features), dim=-1)
        candidate_keys = keys[candidate_idx]
        logits = torch.sum(query.unsqueeze(1) * candidate_keys, dim=-1)
        temperature = F.softplus(self.log_temperature) + 1e-3
        weights = torch.softmax(logits / temperature, dim=-1)
        candidate_coords = memory_coords[candidate_idx]
        proto_coords = torch.sum(weights.unsqueeze(-1) * candidate_coords, dim=1)
        return proto_coords, weights

    def fusion_ratio(self, coord_features: torch.Tensor, proto_features: torch.Tensor) -> torch.Tensor:
        raw = self.fusion_gate(torch.cat([coord_features, proto_features], dim=-1))
        return self.fusion_floor + self.fusion_range * raw


@dataclass
class TrainConfig:
    epochs: int
    lr: float
    hidden_dim: int
    dropout: float
    use_graph_context: bool = True
    use_prototype_loss: bool = True
    use_smoothness: bool = True
    use_region_aux: bool = False
    direct_weight: float = 2.0
    fused_weight: float = 0.35
    prototype_weight: float = 0.15
    local_recon_weight: float = 0.20
    expr_recon_weight: float = 0.12
    smooth_weight: float = 0.02
    region_weight: float = 0.10
    prototype_sigma: float = 0.06
    feature_topk: int = 16
    coord_topk: int = 24
    inference_coord_weight: float = 2.6
    expression_weight: float = 0.65
    region_grid: int = 6
    region_inference_weight: float = 0.18
    fusion_floor: float = 0.80
    fusion_range: float = 0.15
    capacity_factor: float = 1.5
    batch_topk: int = 256


def build_local_candidate_idx(neighbor_idx: np.ndarray) -> np.ndarray:
    self_idx = np.arange(neighbor_idx.shape[0], dtype=np.int64)[:, None]
    return np.concatenate([self_idx, neighbor_idx.astype(np.int64)], axis=1)


def build_local_target_distribution(
    coords_norm: torch.Tensor,
    candidate_idx: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    candidate_coords = coords_norm[candidate_idx]
    sq_dist = torch.sum((candidate_coords - coords_norm.unsqueeze(1)) ** 2, dim=-1)
    sigma_term = max(float(sigma) ** 2, 1e-4)
    logits = -sq_dist / sigma_term
    return torch.softmax(logits, dim=-1)


def smoothness_loss(embeddings: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
    neighbor_mean = embeddings[neighbor_idx].mean(dim=1)
    return ((embeddings - neighbor_mean) ** 2).mean()


def fit_model(
    source_x: np.ndarray,
    coords_norm: np.ndarray,
    neighbor_idx: np.ndarray,
    config: TrainConfig,
    device: torch.device,
) -> HybridDualHeadMapper:
    region_labels_np, num_regions = build_region_labels(coords_norm, config.region_grid)
    model = HybridDualHeadMapper(
        input_dim=source_x.shape[1],
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
        use_graph_context=config.use_graph_context,
        fusion_floor=config.fusion_floor,
        fusion_range=config.fusion_range,
        num_regions=num_regions if config.use_region_aux else 0,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))
    source_tensor = torch.tensor(source_x, dtype=torch.float32, device=device)
    coords_tensor = torch.tensor(coords_norm, dtype=torch.float32, device=device)
    neighbor_tensor = torch.tensor(neighbor_idx, dtype=torch.long, device=device)
    region_tensor = torch.tensor(region_labels_np, dtype=torch.long, device=device)
    candidate_tensor = torch.tensor(build_local_candidate_idx(neighbor_idx), dtype=torch.long, device=device)
    candidate_expr = source_tensor[candidate_tensor]
    local_target = build_local_target_distribution(coords_tensor, candidate_tensor, config.prototype_sigma)

    for _epoch in range(config.epochs):
        model.train()
        coord_features, proto_features = model.encode_source(source_tensor, neighbor_tensor)
        direct_coords = model.predict_direct_coords(coord_features)
        fusion = model.fusion_ratio(coord_features, proto_features)

        loss = config.direct_weight * F.smooth_l1_loss(direct_coords, coords_tensor)
        region_logits = model.predict_region_logits(coord_features)
        if config.use_region_aux and region_logits is not None:
            loss = loss + config.region_weight * F.cross_entropy(region_logits, region_tensor)

        if config.use_prototype_loss:
            proto_coords, proto_weights = model.local_prototype_transfer(
                proto_features,
                proto_features,
                coords_tensor,
                candidate_tensor,
            )
            proto_expr = torch.sum(proto_weights.unsqueeze(-1) * candidate_expr, dim=1)
            fused_coords = fusion * direct_coords + (1.0 - fusion) * proto_coords
            loss = loss + config.fused_weight * F.smooth_l1_loss(fused_coords, coords_tensor)
            loss = loss + config.local_recon_weight * F.smooth_l1_loss(proto_coords, coords_tensor)
            loss = loss + config.expr_recon_weight * F.smooth_l1_loss(proto_expr, source_tensor)
            loss = loss + config.prototype_weight * F.kl_div(
                torch.log(proto_weights + 1e-8),
                local_target,
                reduction="batchmean",
            )

        if config.use_graph_context and config.use_smoothness:
            loss = loss + config.smooth_weight * smoothness_loss(proto_features, neighbor_tensor)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

    return model


def batched_feature_topk(
    query_features: torch.Tensor,
    memory_features: torch.Tensor,
    *,
    top_k: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    query_proj = F.normalize(query_features, dim=-1)
    memory_proj = F.normalize(memory_features, dim=-1)
    top_k = max(2, min(top_k, memory_proj.shape[0]))
    all_indices = []
    all_scores = []
    for start in range(0, query_proj.shape[0], batch_size):
        end = min(start + batch_size, query_proj.shape[0])
        logits = query_proj[start:end] @ memory_proj.T
        values, indices = torch.topk(logits, k=top_k, dim=-1)
        all_indices.append(indices.detach().cpu().numpy())
        all_scores.append(values.detach().cpu().numpy())
    return np.vstack(all_indices), np.vstack(all_scores)


def refine_candidates(
    source_keys: np.ndarray,
    target_queries: np.ndarray,
    source_expr: np.ndarray,
    target_expr: np.ndarray,
    source_regions: np.ndarray | None,
    target_region_log_probs: np.ndarray | None,
    coords_norm: np.ndarray,
    direct_norm: np.ndarray,
    feature_indices: np.ndarray,
    feature_scores: np.ndarray,
    coord_indices: np.ndarray,
    fusion_ratio: np.ndarray,
    *,
    coord_weight: float,
    expression_weight: float,
    region_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_indices: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    fused_norm = np.zeros_like(direct_norm, dtype=np.float32)

    for row_idx in range(direct_norm.shape[0]):
        candidate_order: list[int] = []
        seen: set[int] = set()

        for spot_idx in feature_indices[row_idx]:
            spot_idx = int(spot_idx)
            if spot_idx not in seen:
                seen.add(spot_idx)
                candidate_order.append(spot_idx)

        for spot_idx in coord_indices[row_idx]:
            spot_idx = int(spot_idx)
            if spot_idx not in seen:
                seen.add(spot_idx)
                candidate_order.append(spot_idx)

        candidate_idx = np.asarray(candidate_order, dtype=np.int64)
        candidate_keys = source_keys[candidate_idx]
        sim_scores = candidate_keys @ target_queries[row_idx]
        expr_scores = source_expr[candidate_idx] @ target_expr[row_idx]
        coord_dist = np.linalg.norm(coords_norm[candidate_idx] - direct_norm[row_idx], axis=1)
        logits = sim_scores + expression_weight * expr_scores - coord_weight * coord_dist
        if (
            source_regions is not None
            and target_region_log_probs is not None
            and target_region_log_probs.shape[1] > 1
        ):
            region_scores = target_region_log_probs[row_idx, source_regions[candidate_idx]]
            logits = logits + region_weight * region_scores
        weights = softmax_numpy(logits)
        proto_coord = np.sum(weights[:, None] * coords_norm[candidate_idx], axis=0)
        fused_norm[row_idx] = (
            fusion_ratio[row_idx] * direct_norm[row_idx]
            + (1.0 - fusion_ratio[row_idx]) * proto_coord
        )
        all_indices.append(candidate_idx)
        all_weights.append(weights.astype(np.float32))

    max_len = max(len(item) for item in all_indices)
    padded_indices = np.full((len(all_indices), max_len), -1, dtype=np.int64)
    padded_weights = np.zeros((len(all_weights), max_len), dtype=np.float32)
    for row_idx, (indices, weights) in enumerate(zip(all_indices, all_weights)):
        padded_indices[row_idx, : len(indices)] = indices
        padded_weights[row_idx, : len(weights)] = weights

    return fused_norm.astype(np.float32), padded_indices, padded_weights


def snap_predictions_to_reference_spots(
    fused_norm: np.ndarray,
    candidate_indices: np.ndarray,
    candidate_weights: np.ndarray,
    reference_coords_norm: np.ndarray,
    *,
    capacity_factor: float = 1.5,
) -> np.ndarray:
    n_cells = fused_norm.shape[0]
    n_spots = reference_coords_norm.shape[0]
    capacity = max(1, int(math.ceil((n_cells / max(n_spots, 1)) * capacity_factor)))
    counts = np.zeros(n_spots, dtype=np.int32)
    assigned = np.full(n_cells, -1, dtype=np.int64)
    confidence = candidate_weights[:, 0]
    order = np.argsort(-confidence)

    for cell_idx in order:
        ranked: list[tuple[float, int]] = []
        for spot_idx, weight in zip(candidate_indices[cell_idx], candidate_weights[cell_idx]):
            if int(spot_idx) < 0:
                continue
            coord_dist = float(np.linalg.norm(reference_coords_norm[int(spot_idx)] - fused_norm[cell_idx]))
            score = float(weight) - 0.15 * coord_dist
            ranked.append((score, int(spot_idx)))
        ranked.sort(key=lambda item: item[0], reverse=True)
        for _score, spot_idx in ranked:
            if counts[spot_idx] < capacity:
                assigned[cell_idx] = spot_idx
                counts[spot_idx] += 1
                break
        if assigned[cell_idx] >= 0:
            continue
        remaining = np.flatnonzero(counts < capacity)
        if remaining.size == 0:
            remaining = np.arange(n_spots)
        nearest = remaining[np.argmin(np.linalg.norm(reference_coords_norm[remaining] - fused_norm[cell_idx], axis=1))]
        assigned[cell_idx] = int(nearest)
        counts[int(nearest)] += 1

    return assigned


def attention_mass_from_sparse(indices: np.ndarray, weights: np.ndarray, total_spots: int) -> np.ndarray:
    mass = np.zeros(total_spots, dtype=np.float32)
    for row_indices, row_weights in zip(indices, weights):
        valid = row_indices >= 0
        if np.any(valid):
            np.add.at(mass, row_indices[valid], row_weights[valid])
    return mass


def predict_target(
    model: HybridDualHeadMapper,
    source_x: np.ndarray,
    target_x: np.ndarray,
    coords: np.ndarray,
    coords_norm: np.ndarray,
    coord_min: np.ndarray,
    coord_span: np.ndarray,
    neighbor_idx: np.ndarray,
    config: TrainConfig,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    source_tensor = torch.tensor(source_x, dtype=torch.float32, device=device)
    target_tensor = torch.tensor(target_x, dtype=torch.float32, device=device)
    neighbor_tensor = torch.tensor(neighbor_idx, dtype=torch.long, device=device)

    with torch.no_grad():
        source_coord_features, source_proto_features = model.encode_source(source_tensor, neighbor_tensor)
        target_coord_features, target_proto_features = model.encode_target(target_tensor)
        direct_norm = model.predict_direct_coords(target_coord_features).cpu().numpy()
        fusion_ratio = model.fusion_ratio(
            target_coord_features,
            target_proto_features,
        ).cpu().numpy().reshape(-1, 1)
        source_keys = F.normalize(model.key_proj(source_proto_features), dim=-1).cpu().numpy()
        target_queries = F.normalize(model.query_proj(target_proto_features), dim=-1).cpu().numpy()
        source_expr = F.normalize(source_tensor, dim=-1).cpu().numpy()
        target_expr = F.normalize(target_tensor, dim=-1).cpu().numpy()
        target_region_logits = model.predict_region_logits(target_coord_features)
        target_region_log_probs = (
            F.log_softmax(target_region_logits, dim=-1).cpu().numpy()
            if target_region_logits is not None
            else None
        )
    source_regions = None
    if config.use_region_aux:
        source_regions, _ = build_region_labels(coords_norm, config.region_grid)

    feature_indices, feature_scores = batched_feature_topk(
        torch.tensor(target_queries, dtype=torch.float32, device=device),
        torch.tensor(source_keys, dtype=torch.float32, device=device),
        top_k=config.feature_topk,
        batch_size=config.batch_topk,
    )
    release_torch_memory()

    knn = NearestNeighbors(n_neighbors=min(config.coord_topk, coords_norm.shape[0]))
    knn.fit(coords_norm)
    coord_indices = knn.kneighbors(direct_norm, return_distance=False)

    fused_norm, sparse_indices, sparse_weights = refine_candidates(
        source_keys=source_keys,
        target_queries=target_queries,
        source_expr=source_expr,
        target_expr=target_expr,
        source_regions=source_regions,
        target_region_log_probs=target_region_log_probs,
        coords_norm=coords_norm,
        direct_norm=direct_norm,
        feature_indices=feature_indices,
        feature_scores=feature_scores,
        coord_indices=coord_indices,
        fusion_ratio=fusion_ratio,
        coord_weight=config.inference_coord_weight,
        expression_weight=config.expression_weight,
        region_weight=config.region_inference_weight,
    )
    fused_coords = fused_norm * coord_span + coord_min
    snapped_idx = snap_predictions_to_reference_spots(
        fused_norm,
        sparse_indices,
        sparse_weights,
        coords_norm,
        capacity_factor=config.capacity_factor,
    )
    snapped_coords = coords[snapped_idx]
    attention_mass = attention_mass_from_sparse(sparse_indices, sparse_weights, coords.shape[0])
    direct_coords = direct_norm * coord_span + coord_min
    return (
        fused_coords.astype(np.float32),
        snapped_coords.astype(np.float32),
        sparse_indices.astype(np.int64),
        sparse_weights.astype(np.float32),
        attention_mass.astype(np.float32),
        direct_coords.astype(np.float32),
    )


def save_target_visualization(target_raw: ad.AnnData, pred_coords: np.ndarray) -> None:
    if COL_CLUSTER in target_raw.obs.columns:
        celltypes = target_raw.obs[COL_CLUSTER].astype("category")
        unique_types = celltypes.cat.categories
        cmap = plt.cm.get_cmap("tab20", max(len(unique_types), 1))

        plt.figure(figsize=(8, 6))
        for index, celltype in enumerate(unique_types):
            mask = (celltypes == celltype).values
            plt.scatter(
                pred_coords[mask, 0],
                pred_coords[mask, 1],
                s=4,
                color=cmap(index),
                label=str(celltype),
                alpha=0.82,
            )
        plt.gca().invert_yaxis()
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", markerscale=2)
        plt.title("Hybrid dual-head mapped spatial (celltype)")
        plt.tight_layout()
        plt.savefig("sc_celltype_spatial.png", dpi=300)
        plt.close()
        return

    plt.figure(figsize=(7, 6))
    plt.scatter(pred_coords[:, 0], pred_coords[:, 1], s=3, alpha=0.75)
    plt.gca().invert_yaxis()
    plt.title("Hybrid dual-head mapped spatial")
    plt.tight_layout()
    plt.savefig("sc_spatial.png", dpi=300)
    plt.close()


def generate_interpretability_outputs(
    model: HybridDualHeadMapper,
    prepared: PreparedData,
    attention_mass: np.ndarray,
    device: torch.device,
) -> None:
    model.eval()
    target_tensor = torch.tensor(prepared.target_x, dtype=torch.float32, device=device, requires_grad=True)
    coord_features, _proto_features = model.encode_target(target_tensor)
    direct_norm = model.predict_direct_coords(coord_features)
    objective = direct_norm.pow(2).sum(dim=1).mean()
    gradients = torch.autograd.grad(objective, target_tensor)[0]
    component_scores = torch.mean(torch.abs(gradients * target_tensor), dim=0).detach().cpu().numpy()

    component_importance = np.abs(prepared.pca_components_matrix).T @ component_scores
    importance = pd.DataFrame(
        {
            "gene": prepared.gene_names,
            "attribution_score": component_importance,
        }
    ).sort_values("attribution_score", ascending=False)
    importance.to_csv("interpretability_gene_importance.csv", index=False)

    top_genes = importance.head(20).iloc[::-1]
    plt.figure(figsize=(7, 6))
    plt.barh(top_genes["gene"], top_genes["attribution_score"], color="#b55a37")
    plt.title("Top gene attributions")
    plt.xlabel("Projected PCA attribution score")
    plt.tight_layout()
    plt.savefig("interpretability_top_genes.png", dpi=240)
    plt.close()

    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(
        prepared.coords[:, 0],
        prepared.coords[:, 1],
        c=attention_mass,
        cmap="magma",
        s=18,
        alpha=0.9,
    )
    plt.colorbar(scatter, label="Mapped prototype weight mass")
    plt.gca().invert_yaxis()
    plt.title("Prototype attention concentration")
    plt.tight_layout()
    plt.savefig("interpretability_spatial_attention.png", dpi=240)
    plt.close()


def normalized_mae(pred_coords: np.ndarray, true_coords: np.ndarray) -> float:
    diagonal = float(np.linalg.norm(true_coords.max(axis=0) - true_coords.min(axis=0))) or 1.0
    distances = np.linalg.norm(pred_coords - true_coords, axis=1)
    return float(np.mean(distances) / diagonal)


def run_ablation_suite(
    prepared: PreparedData,
    device: torch.device,
    *,
    epochs: int,
    lr: float,
) -> None:
    if prepared.source_x.shape[0] < 32:
        return

    rng = np.random.default_rng(GLOBAL_SEED)
    sample_size = min(prepared.source_x.shape[0], 800)
    sampled = rng.choice(prepared.source_x.shape[0], size=sample_size, replace=False)
    split = max(16, int(sample_size * 0.8))
    train_idx = sampled[:split]
    val_idx = sampled[split:]
    if len(val_idx) < 8:
        return

    train_x = prepared.source_x[train_idx]
    train_coords = prepared.coords[train_idx]
    train_coords_norm, train_min, train_span = safe_coord_norm(train_coords)
    train_neighbors = build_knn_indices(train_coords, neighbors=6)
    val_x = prepared.source_x[val_idx]
    val_true = prepared.coords[val_idx]

    variants = [
        (
            "full_model",
            dict(
                use_graph_context=True,
                use_prototype_loss=True,
                use_smoothness=True,
                expr_recon_weight=0.12,
                expression_weight=0.65,
            ),
        ),
        (
            "no_graph_context",
            dict(
                use_graph_context=False,
                use_prototype_loss=True,
                use_smoothness=False,
                expr_recon_weight=0.12,
                expression_weight=0.65,
            ),
        ),
        (
            "no_prototype_loss",
            dict(
                use_graph_context=True,
                use_prototype_loss=False,
                use_smoothness=True,
                expr_recon_weight=0.0,
                expression_weight=0.0,
            ),
        ),
        (
            "no_expression_recon",
            dict(
                use_graph_context=True,
                use_prototype_loss=True,
                use_smoothness=True,
                expr_recon_weight=0.0,
                expression_weight=0.65,
            ),
        ),
        (
            "no_expression_guidance",
            dict(
                use_graph_context=True,
                use_prototype_loss=True,
                use_smoothness=True,
                expr_recon_weight=0.12,
                expression_weight=0.0,
            ),
        ),
        (
            "no_smoothness",
            dict(
                use_graph_context=True,
                use_prototype_loss=True,
                use_smoothness=False,
                expr_recon_weight=0.12,
                expression_weight=0.65,
            ),
        ),
    ]

    rows = []
    for name, flags in variants:
        config = TrainConfig(
            epochs=max(6, min(epochs, 24)),
            lr=lr,
            hidden_dim=160,
            dropout=0.10,
            feature_topk=12,
            coord_topk=16,
            batch_topk=128,
            **flags,
        )
        model = fit_model(train_x, train_coords_norm, train_neighbors, config, device)
        pred_coords, _, _, _, _, _ = predict_target(
            model,
            train_x,
            val_x,
            train_coords.astype(np.float32),
            train_coords_norm.astype(np.float32),
            train_min.astype(np.float32),
            train_span.astype(np.float32),
            train_neighbors.astype(np.int64),
            config,
            device,
        )
        rows.append(
            {
                "variant": name,
                "normalized_mae": normalized_mae(pred_coords, val_true),
                "graph_context": flags["use_graph_context"],
                "prototype_loss": flags["use_prototype_loss"],
                "smoothness_regularizer": flags["use_smoothness"],
                "expr_reconstruction": float(flags.get("expr_recon_weight", 0.0)) > 0,
                "expr_guidance": float(flags.get("expression_weight", 0.0)) > 0,
            }
        )
        release_torch_memory()

    if not rows:
        return

    ablation = pd.DataFrame(rows).sort_values("normalized_mae")
    ablation.to_csv("ablation_summary.csv", index=False)

    plot_df = ablation.iloc[::-1]
    plt.figure(figsize=(7, 5))
    plt.barh(plot_df["variant"], plot_df["normalized_mae"], color="#2f6c8f")
    plt.xlabel("Normalized MAE on held-out reference spots")
    plt.title("Hybrid mapper ablation comparison")
    plt.tight_layout()
    plt.savefig("ablation_performance.png", dpi=240)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--target", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--hidden_dim", type=int, default=224)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--top_genes", type=int, default=2000)
    parser.add_argument("--pca_components", type=int, default=64)
    parser.add_argument("--feature_topk", type=int, default=16)
    parser.add_argument("--coord_topk", type=int, default=24)
    parser.add_argument("--disable_graph_context", action="store_true")
    parser.add_argument("--disable_prototype_loss", action="store_true")
    parser.add_argument("--disable_smoothness", action="store_true")
    parser.add_argument("--skip_ablation", action="store_true")
    parser.add_argument("--skip_interpretability", action="store_true")
    args = parser.parse_args()

    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading data for hybrid dual-head mapping...")
    prepared = prepare_mapping_inputs(
        args.source,
        args.target,
        n_top_genes=args.top_genes,
        pca_components=args.pca_components,
    )
    config = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        use_graph_context=not args.disable_graph_context,
        use_prototype_loss=not args.disable_prototype_loss,
        use_smoothness=not args.disable_smoothness,
        feature_topk=args.feature_topk,
        coord_topk=args.coord_topk,
        batch_topk=max(64, min(args.batch_size, 256)),
    )

    print("Training hybrid dual-head mapper...")
    model = fit_model(
        prepared.source_x,
        prepared.coords_norm,
        prepared.neighbor_idx,
        config,
        device,
    )

    print("Predicting target coordinates and sparse spot weights...")
    pred_coords, snapped_coords, sparse_indices, sparse_weights, attention_mass, direct_coords = predict_target(
        model,
        prepared.source_x,
        prepared.target_x,
        prepared.coords,
        prepared.coords_norm,
        prepared.coord_min,
        prepared.coord_span,
        prepared.neighbor_idx,
        config,
        device,
    )

    prepared.target_raw.obsm["pred_spatial"] = snapped_coords
    prepared.target_raw.obsm["pred_spatial_continuous"] = pred_coords
    prepared.target_raw.obsm["pred_spatial_direct"] = direct_coords
    prepared.target_raw.obsm["pred_spot_indices"] = sparse_indices
    prepared.target_raw.obsm["pred_spot_weights"] = sparse_weights
    if prepared.target_raw.raw is not None:
        prepared.target_raw.raw = None
    prepared.target_raw.write_h5ad("visium_with_predicted_spatial.h5ad")
    save_target_visualization(prepared.target_raw, snapped_coords)

    if not args.skip_interpretability:
        print("Generating interpretability outputs...")
        generate_interpretability_outputs(model, prepared, attention_mass, device)

    if not args.skip_ablation:
        print("Running lightweight ablation suite...")
        run_ablation_suite(
            prepared,
            device,
            epochs=max(8, min(args.epochs, 24)),
            lr=args.lr,
        )

    print("Done.")


if __name__ == "__main__":
    main()
