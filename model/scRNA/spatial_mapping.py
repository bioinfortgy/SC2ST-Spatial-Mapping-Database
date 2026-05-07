#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
SC -> ST mapping (celltype visualization version)
"""

import scanpy as sc
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import argparse
import os

# ------------------ args ------------------
parser = argparse.ArgumentParser()
parser.add_argument("--source", type=str, required=True)
parser.add_argument("--target", type=str, required=True)
parser.add_argument("--epochs", type=int, default=400)
parser.add_argument("--batch_size", type=int, default=512)
parser.add_argument("--lr", type=float, default=2e-4)
args = parser.parse_args()

COL_CLUSTER = "celltype_final"

# ------------------ utils ------------------
def to_dense(X):
    return X.toarray() if hasattr(X, "toarray") else X

def preprocess(adata):
    adata.var_names_make_unique()
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=10)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata

def ensure_spatial(adata):
    if "spatial" in adata.obsm:
        return
    if "location_x" in adata.obs and "location_y" in adata.obs:
        adata.obsm["spatial"] = np.column_stack((
            adata.obs["location_x"],
            adata.obs["location_y"]
        ))
    else:
        raise ValueError("No spatial coordinates found")

def select_hvg(adata1, adata2, n_top=2000):
    sc.pp.highly_variable_genes(adata1, n_top_genes=n_top, flavor='seurat_v3')
    sc.pp.highly_variable_genes(adata2, n_top_genes=n_top, flavor='seurat_v3')

    genes = adata1.var[adata1.var['highly_variable']].index.intersection(
        adata2.var[adata2.var['highly_variable']].index
    )
    return adata1[:, genes], adata2[:, genes]

# ------------------ model ------------------
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))

class SpatialModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

# ------------------ load ------------------
print("Loading data...")
source = sc.read_h5ad(args.source)
target = sc.read_h5ad(args.target)

source = preprocess(source)
target = preprocess(target)

target_raw = target.copy()

source.X = to_dense(source.X)
target.X = to_dense(target.X)

ensure_spatial(source)

# ------------------ gene selection ------------------
source, target = select_hvg(source, target)

# ------------------ scaling + PCA ------------------
scaler = StandardScaler()
X_source = scaler.fit_transform(source.X)
X_target = scaler.transform(target.X)

pca_components = min(50, X_source.shape[0], X_source.shape[1])
if pca_components < 2:
    raise ValueError(
        f"Not enough samples/features for PCA after preprocessing: {X_source.shape}"
    )

print(f"Running PCA with {pca_components} components...")
pca = PCA(n_components=pca_components)
X_source = pca.fit_transform(X_source)
X_target = pca.transform(X_target)

# ------------------ coords ------------------
coords = source.obsm["spatial"]
coord_min = coords.min(0)
coord_max = coords.max(0)
y_source = (coords - coord_min) / (coord_max - coord_min)

# ------------------ dataset ------------------
class STDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]

dataset = STDataset(X_source, y_source)
loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

# ------------------ train ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SpatialModel(X_source.shape[1]).to(device)
optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
loss_fn = nn.SmoothL1Loss()

print("Training model...")
for epoch in range(args.epochs):
    model.train()
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        pred = model(x)
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    scheduler.step()

# ------------------ embedding ------------------
model.eval()
with torch.no_grad():
    z_st = model(torch.tensor(X_source, dtype=torch.float32).to(device)).cpu().numpy()
    z_sc = model(torch.tensor(X_target, dtype=torch.float32).to(device)).cpu().numpy()

coords_st = source.obsm["spatial"]

# ------------------ mapping ------------------
print("Mapping SC to ST...")

n_sc, n_st = z_sc.shape[0], z_st.shape[0]
dist_matrix = pairwise_distances(z_sc, z_st)

pred_coords = np.zeros((n_sc, 2))
capacity = int(np.ceil(n_sc / n_st * 1.5))
spot_counts = np.zeros(n_st)

for i in range(n_sc):
    sorted_idx = np.argsort(dist_matrix[i])
    for j in sorted_idx:
        if spot_counts[j] < capacity:
            pred_coords[i] = coords_st[j]
            spot_counts[j] += 1
            break

target_raw.obsm["pred_spatial"] = pred_coords

# ------------------ visualization------------------
print("Plotting celltype spatial distribution...")

if COL_CLUSTER in target.obs:
    celltypes = target.obs[COL_CLUSTER].astype("category")
    unique_types = celltypes.cat.categories

    cmap = plt.cm.get_cmap("tab20", len(unique_types))

    plt.figure(figsize=(8,6))

    for i, ct in enumerate(unique_types):
        mask = (celltypes == ct).values
        plt.scatter(
            pred_coords[mask, 0],
            pred_coords[mask, 1],
            s=4,
            color=cmap(i),
            label=str(ct),
            alpha=0.8
        )

    plt.gca().invert_yaxis()
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', markerscale=2)
    plt.title("SC mapped spatial (celltype)")
    plt.tight_layout()
    plt.savefig("sc_celltype_spatial.png", dpi=300)
    plt.close()
else:
    print(f"Warning: {COL_CLUSTER} not found, plotting raw points")
    plt.scatter(pred_coords[:,0], pred_coords[:,1], s=3)
    plt.savefig("sc_spatial.png", dpi=300)

# ------------------ save ------------------
if target_raw.raw is not None:
    target_raw.raw = None

target_raw.write_h5ad("visium_with_predicted_spatial.h5ad")

print("Done.")
