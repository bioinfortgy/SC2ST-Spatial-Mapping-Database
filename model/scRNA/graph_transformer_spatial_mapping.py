#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Graph transformer based SC -> ST mapping with:
1. Graph-context encoder on the spatial reference
2. Adaptive fusion gate between local and graph features
3. Cross-attention decoder for coordinate transfer
4. Lightweight ablation outputs
5. Gradient-based interpretability outputs
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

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
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


COL_CLUSTER = "celltype_final"
GLOBAL_SEED = 7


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


def select_hvg(adata1: ad.AnnData, adata2: ad.AnnData, n_top: int = 1024) -> tuple[ad.AnnData, ad.AnnData]:
    n_top = max(64, min(n_top, adata1.n_vars, adata2.n_vars))
    sc.pp.highly_variable_genes(adata1, n_top_genes=n_top, flavor="seurat_v3")
    sc.pp.highly_variable_genes(adata2, n_top_genes=n_top, flavor="seurat_v3")
    genes = adata1.var[adata1.var["highly_variable"]].index.intersection(
        adata2.var[adata2.var["highly_variable"]].index
    )
    if len(genes) < 32:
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


def prepare_mapping_inputs(source_path: str, target_path: str, n_top_genes: int = 1024) -> PreparedData:
    source = preprocess(sc.read_h5ad(source_path))
    target = preprocess(sc.read_h5ad(target_path))
    target_raw = target.copy()

    source.X = to_dense(source.X).astype(np.float32)
    target.X = to_dense(target.X).astype(np.float32)
    ensure_spatial(source)

    source, target = select_hvg(source, target, n_top=n_top_genes)

    scaler = StandardScaler()
    source_x = scaler.fit_transform(np.asarray(source.X)).astype(np.float32)
    target_x = scaler.transform(np.asarray(target.X)).astype(np.float32)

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
        gene_names=[str(gene) for gene in source.var_names],
    )


class FeedForwardBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraphTransformerLayer(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = FeedForwardBlock(dim, dropout)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(dim)

    def forward(self, features: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
        neighbors = features[neighbor_idx]
        query = self.query(features).unsqueeze(1)
        key = self.key(neighbors)
        value = self.value(neighbors)
        attention = torch.softmax((query * key).sum(dim=-1) / self.scale, dim=1)
        aggregated = (attention.unsqueeze(-1) * value).sum(dim=1)
        hidden = self.norm1(features + self.dropout(self.out(aggregated)))
        return self.norm2(hidden + self.dropout(self.ff(hidden)))


class GraphTransformerSpatialMapper(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 192,
        depth: int = 2,
        dropout: float = 0.15,
        use_graph_context: bool = True,
        use_fusion_gate: bool = True,
    ) -> None:
        super().__init__()
        self.use_graph_context = use_graph_context
        self.use_fusion_gate = use_fusion_gate and use_graph_context
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.graph_layers = nn.ModuleList(
            GraphTransformerLayer(hidden_dim, dropout) for _ in range(depth)
        )
        if self.use_fusion_gate:
            self.gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Sigmoid(),
            )
        else:
            self.gate = None
        self.target_refine = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.coord_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),
            nn.Sigmoid(),
        )
        self.log_temperature = nn.Parameter(torch.tensor(-0.6))

    def encode_source(self, x: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
        local_features = self.input_proj(x)
        if not self.use_graph_context:
            return local_features

        graph_features = local_features
        for layer in self.graph_layers:
            graph_features = layer(graph_features, neighbor_idx)

        if self.gate is None:
            return graph_features

        gate = self.gate(torch.cat([local_features, graph_features], dim=-1))
        return gate * graph_features + (1.0 - gate) * local_features

    def encode_target(self, x: torch.Tensor) -> torch.Tensor:
        local_features = self.input_proj(x)
        return self.target_refine(local_features)

    def predict_source_coords(self, source_features: torch.Tensor) -> torch.Tensor:
        return self.coord_head(source_features)

    def attention_transfer(
        self,
        query_features: torch.Tensor,
        memory_features: torch.Tensor,
        memory_coords: torch.Tensor,
        *,
        top_k: int = 16,
        mask_self: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = query_features @ memory_features.T / math.sqrt(query_features.shape[-1])
        if mask_self and query_features.shape[0] == memory_features.shape[0]:
            logits = logits.clone()
            logits.fill_diagonal_(-1e9)

        top_k = max(2, min(top_k, memory_features.shape[0]))
        values, indices = torch.topk(logits, k=top_k, dim=-1)
        temperature = F.softplus(self.log_temperature) + 1e-3
        weights = torch.softmax(values / temperature, dim=-1)
        coords = torch.sum(weights.unsqueeze(-1) * memory_coords[indices], dim=1)
        return coords, indices, weights


@dataclass
class TrainConfig:
    epochs: int
    lr: float
    hidden_dim: int
    depth: int
    dropout: float
    use_graph_context: bool = True
    use_fusion_gate: bool = True
    use_cross_attention: bool = True
    use_smoothness: bool = True
    smooth_weight: float = 0.06
    recon_weight: float = 0.35
    top_k: int = 16


def smoothness_loss(embeddings: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
    return ((embeddings.unsqueeze(1) - embeddings[neighbor_idx]) ** 2).mean()


def fit_model(
    source_x: np.ndarray,
    coords_norm: np.ndarray,
    neighbor_idx: np.ndarray,
    config: TrainConfig,
    device: torch.device,
) -> GraphTransformerSpatialMapper:
    model = GraphTransformerSpatialMapper(
        input_dim=source_x.shape[1],
        hidden_dim=config.hidden_dim,
        depth=config.depth,
        dropout=config.dropout,
        use_graph_context=config.use_graph_context,
        use_fusion_gate=config.use_fusion_gate,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))
    source_tensor = torch.tensor(source_x, dtype=torch.float32, device=device)
    coords_tensor = torch.tensor(coords_norm, dtype=torch.float32, device=device)
    neighbor_tensor = torch.tensor(neighbor_idx, dtype=torch.long, device=device)

    for _epoch in range(config.epochs):
        model.train()
        source_features = model.encode_source(source_tensor, neighbor_tensor)
        coord_prediction = model.predict_source_coords(source_features)
        loss = F.smooth_l1_loss(coord_prediction, coords_tensor)

        if config.use_cross_attention:
            reconstructed, _, _ = model.attention_transfer(
                source_features,
                source_features,
                coords_tensor,
                top_k=min(config.top_k, max(source_tensor.shape[0] - 1, 2)),
                mask_self=True,
            )
            loss = loss + config.recon_weight * F.smooth_l1_loss(reconstructed, coords_tensor)

        if config.use_graph_context and config.use_smoothness:
            loss = loss + config.smooth_weight * smoothness_loss(source_features, neighbor_tensor)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

    return model


def attention_mass_from_topk(indices: np.ndarray, weights: np.ndarray, total_spots: int) -> np.ndarray:
    mass = np.zeros(total_spots, dtype=np.float32)
    for row_indices, row_weights in zip(indices, weights):
        np.add.at(mass, row_indices, row_weights)
    return mass


def snap_predictions_to_reference_spots(
    pred_norm: np.ndarray,
    attention_indices: np.ndarray,
    attention_weights: np.ndarray,
    reference_coords_norm: np.ndarray,
    *,
    capacity_factor: float = 1.5,
    fallback_neighbors: int = 64,
) -> np.ndarray:
    n_cells = pred_norm.shape[0]
    n_spots = reference_coords_norm.shape[0]
    if n_cells == 0 or n_spots == 0:
        return np.zeros((0,), dtype=np.int64)

    capacity = max(1, int(math.ceil((n_cells / max(n_spots, 1)) * capacity_factor)))
    neighbor_count = min(max(fallback_neighbors, attention_indices.shape[1]), n_spots)
    knn = NearestNeighbors(n_neighbors=neighbor_count)
    knn.fit(reference_coords_norm)
    _, coord_candidates = knn.kneighbors(pred_norm)

    counts = np.zeros(n_spots, dtype=np.int32)
    assigned = np.full(n_cells, -1, dtype=np.int64)
    confidence = attention_weights[:, 0]
    order = np.argsort(-confidence)

    for cell_idx in order:
        ranked_candidates: list[tuple[float, int]] = []
        seen: set[int] = set()

        for rank, spot_idx in enumerate(attention_indices[cell_idx]):
            spot_idx = int(spot_idx)
            seen.add(spot_idx)
            coord_dist = float(np.linalg.norm(reference_coords_norm[spot_idx] - pred_norm[cell_idx]))
            score = float(attention_weights[cell_idx, rank]) - 0.18 * coord_dist - 0.01 * rank
            ranked_candidates.append((score, spot_idx))

        for rank, spot_idx in enumerate(coord_candidates[cell_idx]):
            spot_idx = int(spot_idx)
            if spot_idx in seen:
                continue
            coord_dist = float(np.linalg.norm(reference_coords_norm[spot_idx] - pred_norm[cell_idx]))
            score = -0.25 * coord_dist - 0.002 * rank
            ranked_candidates.append((score, spot_idx))

        ranked_candidates.sort(key=lambda item: item[0], reverse=True)
        for _score, spot_idx in ranked_candidates:
            if counts[spot_idx] < capacity:
                assigned[cell_idx] = spot_idx
                counts[spot_idx] += 1
                break

        if assigned[cell_idx] >= 0:
            continue

        available = np.flatnonzero(counts < capacity)
        if available.size == 0:
            available = np.arange(n_spots)
        distances = np.linalg.norm(reference_coords_norm[available] - pred_norm[cell_idx], axis=1)
        best_spot = int(available[int(np.argmin(distances))])
        assigned[cell_idx] = best_spot
        counts[best_spot] += 1

    return assigned


def predict_target(
    model: GraphTransformerSpatialMapper,
    prepared: PreparedData,
    device: torch.device,
    *,
    use_cross_attention: bool,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    source_tensor = torch.tensor(prepared.source_x, dtype=torch.float32, device=device)
    target_tensor = torch.tensor(prepared.target_x, dtype=torch.float32, device=device)
    neighbor_tensor = torch.tensor(prepared.neighbor_idx, dtype=torch.long, device=device)
    coords_tensor = torch.tensor(prepared.coords_norm, dtype=torch.float32, device=device)

    with torch.no_grad():
        source_features = model.encode_source(source_tensor, neighbor_tensor)
        target_features = model.encode_target(target_tensor)
        target_local_features = model.input_proj(target_tensor)
        direct_norm = model.predict_source_coords(target_local_features)

        if use_cross_attention:
            _, indices, weights = model.attention_transfer(
                target_features,
                source_features,
                coords_tensor,
                top_k=min(top_k, prepared.source_x.shape[0]),
            )
            pred_norm_np = direct_norm.cpu().numpy()
            indices_np = indices.cpu().numpy()
            weights_np = weights.cpu().numpy()
            assigned_spots = snap_predictions_to_reference_spots(
                pred_norm_np,
                indices_np,
                weights_np,
                prepared.coords_norm,
            )
            predicted_coords = prepared.coords[assigned_spots]
            continuous_coords = pred_norm_np * prepared.coord_span + prepared.coord_min
            attention_mass = np.bincount(
                assigned_spots,
                minlength=prepared.source_x.shape[0],
            ).astype(np.float32)
        else:
            pred_norm_np = direct_norm.cpu().numpy()
            knn = NearestNeighbors(n_neighbors=1)
            knn.fit(prepared.coords_norm)
            best_np = knn.kneighbors(pred_norm_np, return_distance=False).ravel()
            predicted_coords = prepared.coords[best_np]
            continuous_coords = pred_norm_np * prepared.coord_span + prepared.coord_min
            attention_mass = np.bincount(
                best_np,
                minlength=prepared.source_x.shape[0],
            ).astype(np.float32)

    return predicted_coords.astype(np.float32), attention_mass, continuous_coords.astype(np.float32)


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
        plt.title("Graph transformer mapped spatial (celltype)")
        plt.tight_layout()
        plt.savefig("sc_celltype_spatial.png", dpi=300)
        plt.close()
        return

    plt.figure(figsize=(7, 6))
    plt.scatter(pred_coords[:, 0], pred_coords[:, 1], s=3, alpha=0.75)
    plt.gca().invert_yaxis()
    plt.title("Graph transformer mapped spatial")
    plt.tight_layout()
    plt.savefig("sc_spatial.png", dpi=300)
    plt.close()


def generate_interpretability_outputs(
    model: GraphTransformerSpatialMapper,
    prepared: PreparedData,
    attention_mass: np.ndarray,
    device: torch.device,
    *,
    use_cross_attention: bool,
    top_k: int,
) -> None:
    model.eval()
    source_tensor = torch.tensor(prepared.source_x, dtype=torch.float32, device=device)
    target_tensor = torch.tensor(prepared.target_x, dtype=torch.float32, device=device, requires_grad=True)
    neighbor_tensor = torch.tensor(prepared.neighbor_idx, dtype=torch.long, device=device)
    coords_tensor = torch.tensor(prepared.coords_norm, dtype=torch.float32, device=device)

    source_features = model.encode_source(source_tensor, neighbor_tensor)
    target_features = model.encode_target(target_tensor)
    target_local_features = model.input_proj(target_tensor)
    if use_cross_attention:
        model.attention_transfer(
            target_features,
            source_features,
            coords_tensor,
            top_k=min(top_k, prepared.source_x.shape[0]),
        )
        pred_norm = model.predict_source_coords(target_local_features)
    else:
        pred_norm = model.predict_source_coords(target_local_features)

    objective = pred_norm.pow(2).sum(dim=1).mean()
    gradients = torch.autograd.grad(objective, target_tensor)[0]
    scores = torch.mean(torch.abs(gradients * target_tensor), dim=0).detach().cpu().numpy()

    importance = pd.DataFrame(
        {
            "gene": prepared.gene_names,
            "attribution_score": scores,
            "mean_expression": prepared.target_x.mean(axis=0),
        }
    ).sort_values("attribution_score", ascending=False)
    importance.to_csv("interpretability_gene_importance.csv", index=False)

    top_genes = importance.head(20).iloc[::-1]
    plt.figure(figsize=(7, 6))
    plt.barh(top_genes["gene"], top_genes["attribution_score"], color="#b55a37")
    plt.title("Top gene attributions")
    plt.xlabel("Gradient x input score")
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
    plt.colorbar(scatter, label="Mapped cell assignment count")
    plt.gca().invert_yaxis()
    plt.title("Spatial assignment concentration")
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
    if prepared.source_x.shape[0] < 20:
        return

    rng = np.random.default_rng(GLOBAL_SEED)
    sample_size = min(prepared.source_x.shape[0], 600)
    sampled = rng.choice(prepared.source_x.shape[0], size=sample_size, replace=False)
    split = max(8, int(sample_size * 0.8))
    train_idx = sampled[:split]
    val_idx = sampled[split:]
    if len(val_idx) < 4:
        return

    train_x = prepared.source_x[train_idx]
    train_coords = prepared.coords[train_idx]
    train_coords_norm, train_min, train_span = safe_coord_norm(train_coords)
    train_neighbors = build_knn_indices(train_coords, neighbors=6)
    val_x = prepared.source_x[val_idx]
    val_true = prepared.coords[val_idx]

    variants = [
        ("full_model", dict(use_graph_context=True, use_fusion_gate=True, use_cross_attention=True, use_smoothness=True)),
        ("no_graph_context", dict(use_graph_context=False, use_fusion_gate=False, use_cross_attention=True, use_smoothness=False)),
        ("no_fusion_gate", dict(use_graph_context=True, use_fusion_gate=False, use_cross_attention=True, use_smoothness=True)),
        ("no_cross_attention", dict(use_graph_context=True, use_fusion_gate=True, use_cross_attention=False, use_smoothness=True)),
        ("no_smoothness", dict(use_graph_context=True, use_fusion_gate=True, use_cross_attention=True, use_smoothness=False)),
    ]

    rows = []
    for name, flags in variants:
        config = TrainConfig(
            epochs=max(6, min(epochs, 18)),
            lr=lr,
            hidden_dim=128,
            depth=2,
            dropout=0.1,
            top_k=12,
            **flags,
        )
        model = fit_model(train_x, train_coords_norm, train_neighbors, config, device)
        temp_prepared = PreparedData(
            source_adata=prepared.source_adata,
            target_adata=prepared.target_adata,
            target_raw=prepared.target_raw,
            source_x=train_x,
            target_x=val_x,
            coords=train_coords.astype(np.float32),
            coords_norm=train_coords_norm.astype(np.float32),
            coord_min=train_min.astype(np.float32),
            coord_span=train_span.astype(np.float32),
            neighbor_idx=train_neighbors.astype(np.int64),
            gene_names=prepared.gene_names,
        )
        pred_coords, _, _ = predict_target(
            model,
            temp_prepared,
            device,
            use_cross_attention=config.use_cross_attention,
            top_k=config.top_k,
        )
        rows.append(
            {
                "variant": name,
                "normalized_mae": normalized_mae(pred_coords, val_true),
                "graph_context": flags["use_graph_context"],
                "fusion_gate": flags["use_fusion_gate"],
                "cross_attention": flags["use_cross_attention"],
                "smoothness_regularizer": flags["use_smoothness"],
            }
        )

    if not rows:
        return

    ablation = pd.DataFrame(rows).sort_values("normalized_mae")
    ablation.to_csv("ablation_summary.csv", index=False)

    plot_df = ablation.iloc[::-1]
    plt.figure(figsize=(7, 5))
    plt.barh(plot_df["variant"], plot_df["normalized_mae"], color="#2f6c8f")
    plt.xlabel("Normalized MAE on held-out reference spots")
    plt.title("Ablation comparison")
    plt.tight_layout()
    plt.savefig("ablation_performance.png", dpi=240)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--target", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--hidden_dim", type=int, default=192)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--top_genes", type=int, default=1024)
    parser.add_argument("--top_k", type=int, default=16)
    parser.add_argument("--disable_graph_context", action="store_true")
    parser.add_argument("--disable_fusion_gate", action="store_true")
    parser.add_argument("--disable_cross_attention", action="store_true")
    parser.add_argument("--disable_smoothness", action="store_true")
    parser.add_argument("--skip_ablation", action="store_true")
    parser.add_argument("--skip_interpretability", action="store_true")
    args = parser.parse_args()

    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading data for graph transformer mapping...")
    prepared = prepare_mapping_inputs(args.source, args.target, n_top_genes=args.top_genes)
    config = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        dropout=args.dropout,
        use_graph_context=not args.disable_graph_context,
        use_fusion_gate=not args.disable_fusion_gate,
        use_cross_attention=not args.disable_cross_attention,
        use_smoothness=not args.disable_smoothness,
        top_k=args.top_k,
    )

    print("Training graph transformer mapper...")
    model = fit_model(
        prepared.source_x,
        prepared.coords_norm,
        prepared.neighbor_idx,
        config,
        device,
    )

    print("Predicting target coordinates...")
    pred_coords, attention_mass, continuous_coords = predict_target(
        model,
        prepared,
        device,
        use_cross_attention=config.use_cross_attention,
        top_k=config.top_k,
    )

    prepared.target_raw.obsm["pred_spatial"] = pred_coords
    prepared.target_raw.obsm["pred_spatial_continuous"] = continuous_coords
    if prepared.target_raw.raw is not None:
        prepared.target_raw.raw = None
    prepared.target_raw.write_h5ad("visium_with_predicted_spatial.h5ad")
    save_target_visualization(prepared.target_raw, pred_coords)

    if not args.skip_interpretability:
        print("Generating interpretability outputs...")
        generate_interpretability_outputs(
            model,
            prepared,
            attention_mass,
            device,
            use_cross_attention=config.use_cross_attention,
            top_k=config.top_k,
        )

    if not args.skip_ablation:
        print("Running lightweight ablation suite...")
        run_ablation_suite(
            prepared,
            device,
            epochs=max(8, min(args.epochs, 18)),
            lr=args.lr,
        )

    print("Done.")


if __name__ == "__main__":
    main()
