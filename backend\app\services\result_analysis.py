from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import EvaluationMetric, EvaluationStudy


ANNOTATION_PRIORITY = (
    "celltype_final",
    "celltype_major",
    "celltype_fine",
    "level2_celltype",
    "level3_celltype",
    "leiden",
    "cluster",
)

COMMUNICATION_PAIRS = (
    ("CXCL12", "CXCR4"),
    ("VEGFA", "KDR"),
    ("TGFB1", "TGFBR2"),
    ("EGFR", "TGFA"),
    ("HGF", "MET"),
    ("TNF", "TNFRSF1A"),
    ("CCL5", "CCR5"),
    ("SPP1", "CD44"),
    ("JAG1", "NOTCH1"),
    ("DLL1", "NOTCH1"),
)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "item"


def _vector(values) -> np.ndarray:
    if sparse.issparse(values):
        return np.asarray(values.toarray()).ravel()
    return np.asarray(values).ravel()


def _resolve_coords(adata) -> np.ndarray | None:
    if "pred_spatial" in adata.obsm:
        return np.asarray(adata.obsm["pred_spatial"])
    if "spatial" in adata.obsm:
        return np.asarray(adata.obsm["spatial"])
    if {"location_x", "location_y"} <= set(adata.obs.columns):
        return np.column_stack((adata.obs["location_x"], adata.obs["location_y"]))
    if {"xcoord", "ycoord"} <= set(adata.obs.columns):
        return np.column_stack((adata.obs["xcoord"], adata.obs["ycoord"]))
    return None


def _choose_annotation_column(adata) -> str | None:
    for column in ANNOTATION_PRIORITY:
        if column in adata.obs.columns:
            return column

    for column in adata.obs.columns:
        series = adata.obs[column]
        if isinstance(series.dtype, pd.CategoricalDtype) or series.dtype == object:
            unique_values = series.astype(str).nunique(dropna=True)
            if 2 <= unique_values <= 30:
                return column
    return None


def collect_priority_genes(session: Session, model_id: int, limit: int = 12) -> list[str]:
    def _collect(for_model_id: int | None) -> list[str]:
        genes: list[str] = []
        seen: set[str] = set()
        metric_filters = [
            EvaluationStudy.evaluation_type == "cross_dataset",
            EvaluationMetric.metric_name == "top_gene_BVMI",
        ]
        study_filters = [EvaluationStudy.evaluation_type == "cross_dataset"]
        if for_model_id is not None:
            metric_filters.append(EvaluationStudy.model_id == for_model_id)
            study_filters.append(EvaluationStudy.model_id == for_model_id)

        metrics = session.scalars(
            select(EvaluationMetric)
            .join(EvaluationStudy, EvaluationMetric.evaluation_id == EvaluationStudy.id)
            .where(*metric_filters)
            .order_by(EvaluationMetric.metric_value.desc())
        ).all()

        for metric in metrics:
            if metric.gene and metric.gene not in seen:
                seen.add(metric.gene)
                genes.append(metric.gene)
            if len(genes) >= limit:
                return genes

        studies = session.scalars(select(EvaluationStudy).where(*study_filters)).all()
        for study in studies:
            try:
                summary = json.loads(study.summary_json or "{}")
            except json.JSONDecodeError:
                summary = {}
            for row in summary.get("top_genes_by_bvmi", []):
                gene = row.get("Gene")
                if gene and gene not in seen:
                    seen.add(gene)
                    genes.append(gene)
                if len(genes) >= limit:
                    return genes
        return genes

    genes = _collect(model_id)
    if genes:
        return genes

    return _collect(None)


def _select_genes(adata, candidate_genes: list[str], limit: int = 12) -> list[tuple[str, str]]:
    gene_lookup = {str(gene).upper(): str(gene) for gene in adata.var_names}
    selected: list[tuple[str, str]] = []
    seen: set[str] = set()

    for gene in candidate_genes:
        matched = gene_lookup.get(gene.upper())
        if matched and matched not in seen:
            selected.append((matched, "priority"))
            seen.add(matched)

    if len(selected) >= limit:
        return selected[:limit]

    mean_expression = _vector(adata.X.mean(axis=0))
    ranked_indices = np.argsort(mean_expression)[::-1]
    for index in ranked_indices:
        gene = str(adata.var_names[index])
        if gene in seen:
            continue
        selected.append((gene, "expression"))
        seen.add(gene)
        if len(selected) >= limit:
            break
    return selected


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _sample_network_payload(
    coords: np.ndarray,
    labels: np.ndarray,
    edge_rows: list[tuple[int, int, str, str]],
    label_column: str,
    *,
    max_nodes: int = 1200,
    max_edges: int = 2000,
) -> dict:
    rng = random.Random(7)
    by_label: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        by_label[str(label)].append(index)

    selected_indices: set[int] = set()
    if len(coords) <= max_nodes:
        selected_indices.update(range(len(coords)))
    else:
        quota = max(1, max_nodes // max(len(by_label), 1))
        for label, indices in by_label.items():
            if len(selected_indices) >= max_nodes:
                break
            take = min(len(indices), quota)
            selected_indices.update(rng.sample(indices, take))

        remaining = [index for index in range(len(coords)) if index not in selected_indices]
        if remaining and len(selected_indices) < max_nodes:
            selected_indices.update(
                rng.sample(remaining, min(len(remaining), max_nodes - len(selected_indices)))
            )

    selected_list = sorted(selected_indices)
    selected_lookup = {original_index: new_index for new_index, original_index in enumerate(selected_list)}
    sampled_nodes = [
        {
            "id": new_index,
            "x": float(coords[original_index, 0]),
            "y": float(coords[original_index, 1]),
            "celltype": str(labels[original_index]),
        }
        for new_index, original_index in enumerate(selected_list)
    ]

    sampled_edges = []
    filtered_edges = [
        edge
        for edge in edge_rows
        if edge[0] in selected_lookup and edge[1] in selected_lookup
    ]
    if len(filtered_edges) > max_edges:
        filtered_edges = rng.sample(filtered_edges, max_edges)
    for source_index, target_index, source_label, target_label in filtered_edges:
        sampled_edges.append(
            {
                "source": selected_lookup[source_index],
                "target": selected_lookup[target_index],
                "source_celltype": source_label,
                "target_celltype": target_label,
            }
        )

    return {
        "label_column": label_column,
        "celltypes": sorted({str(label) for label in labels}),
        "celltype_counts": pd.Series(labels).value_counts().sort_index().to_dict(),
        "sampled_node_count": len(sampled_nodes),
        "sampled_edge_count": len(sampled_edges),
        "nodes": sampled_nodes,
        "edges": sampled_edges,
    }


def _generate_gene_expression_artifacts(
    adata,
    coords: np.ndarray,
    output_dir: Path,
    candidate_genes: list[str],
) -> list[tuple[Path, str, str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[tuple[Path, str, str]] = []
    rows: list[dict] = []

    for gene, source in _select_genes(adata, candidate_genes):
        expression = _vector(adata[:, gene].X)
        plot_path = output_dir / f"{_safe_name(gene)}_expression.png"

        plt.figure(figsize=(6, 5))
        scatter = plt.scatter(
            coords[:, 0],
            coords[:, 1],
            c=expression,
            cmap="viridis",
            s=10,
            alpha=0.85,
        )
        plt.colorbar(scatter, label=f"{gene} expression")
        plt.gca().invert_yaxis()
        plt.title(f"{gene} mapped expression")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=220)
        plt.close()

        rows.append(
            {
                "gene": gene,
                "selection_source": source,
                "mean_expression": float(np.mean(expression)),
                "max_expression": float(np.max(expression)),
            }
        )
        outputs.append((plot_path, "gene_pattern_image", f"{gene} expression pattern"))

    if rows:
        summary_path = output_dir / "important_gene_expression_summary.csv"
        _write_csv(
            summary_path,
            ["gene", "selection_source", "mean_expression", "max_expression"],
            rows,
        )
        outputs.append(
            (summary_path, "gene_pattern_table", "Important gene expression summary")
        )
    return outputs


def _generate_communication_artifacts(
    adata,
    coords: np.ndarray,
    output_dir: Path,
) -> list[tuple[Path, str, str]]:
    label_column = _choose_annotation_column(adata)
    if label_column is None or adata.n_obs < 3:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    labels = adata.obs[label_column].astype(str).fillna("Unknown").to_numpy()
    unique_labels = sorted(set(labels))
    label_index = {label: idx for idx, label in enumerate(unique_labels)}

    n_neighbors = min(6, adata.n_obs - 1)
    model = NearestNeighbors(n_neighbors=n_neighbors + 1)
    model.fit(coords)
    _, indices = model.kneighbors(coords)

    edge_rows: list[tuple[int, int, str, str]] = []
    counts = np.zeros((len(unique_labels), len(unique_labels)), dtype=float)
    cell_counts = pd.Series(labels).value_counts().to_dict()
    for source_index, neighbor_row in enumerate(indices):
        for target_index in neighbor_row[1:]:
            source_label = labels[source_index]
            target_label = labels[target_index]
            counts[label_index[source_label], label_index[target_label]] += 1
            edge_rows.append((source_index, target_index, source_label, target_label))

    normalized = counts.copy()
    for row_index, label in enumerate(unique_labels):
        normalized[row_index, :] = normalized[row_index, :] / max(cell_counts[label], 1)

    summary_rows = []
    for source_label in unique_labels:
        for target_label in unique_labels:
            row_idx = label_index[source_label]
            col_idx = label_index[target_label]
            edge_count = int(counts[row_idx, col_idx])
            if edge_count == 0:
                continue
            summary_rows.append(
                {
                    "sender_celltype": source_label,
                    "receiver_celltype": target_label,
                    "edge_count": edge_count,
                    "normalized_score": float(normalized[row_idx, col_idx]),
                }
            )
    summary_rows.sort(key=lambda row: row["normalized_score"], reverse=True)

    outputs: list[tuple[Path, str, str]] = []
    summary_path = output_dir / "cell_communication_summary.csv"
    _write_csv(
        summary_path,
        ["sender_celltype", "receiver_celltype", "edge_count", "normalized_score"],
        summary_rows,
    )
    outputs.append((summary_path, "communication_table", "Cell communication summary"))

    heatmap_path = output_dir / "cell_communication_heatmap.png"
    plt.figure(figsize=(7, 6))
    plt.imshow(normalized, cmap="magma", aspect="auto")
    plt.colorbar(label="Normalized interaction score")
    plt.xticks(range(len(unique_labels)), unique_labels, rotation=45, ha="right")
    plt.yticks(range(len(unique_labels)), unique_labels)
    plt.title(f"Cell communication heatmap ({label_column})")
    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=220)
    plt.close()
    outputs.append((heatmap_path, "communication_plot", "Cell communication heatmap"))

    network_path = output_dir / "cell_communication_spatial_network.png"
    plt.figure(figsize=(7, 6))
    color_map = plt.cm.get_cmap("tab20", max(len(unique_labels), 1))
    for edge in random.sample(edge_rows, min(len(edge_rows), 1500)):
        source_idx, target_idx, _, _ = edge
        plt.plot(
            [coords[source_idx, 0], coords[target_idx, 0]],
            [coords[source_idx, 1], coords[target_idx, 1]],
            color="#5b4f45",
            alpha=0.03,
            linewidth=0.5,
        )
    legend_handles = []
    for idx, label in enumerate(unique_labels):
        mask = labels == label
        color = color_map(idx)
        plt.scatter(coords[mask, 0], coords[mask, 1], s=12, alpha=0.8, color=color)
        legend_handles.append(
            Line2D([0], [0], marker="o", color="w", label=label, markerfacecolor=color, markersize=7)
        )
    plt.gca().invert_yaxis()
    plt.title(f"Spatial communication network ({label_column})")
    if legend_handles:
        plt.legend(
            handles=legend_handles[:12],
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            frameon=False,
        )
    plt.tight_layout()
    plt.savefig(network_path, dpi=220)
    plt.close()
    outputs.append((network_path, "communication_plot", "Spatial communication network"))

    network_data_path = output_dir / "cell_communication_network.json"
    _write_json(
        network_data_path,
        _sample_network_payload(coords, labels, edge_rows, label_column),
    )
    outputs.append(
        (network_data_path, "communication_network", "Cell communication network data")
    )

    gene_lookup = {str(gene).upper(): str(gene) for gene in adata.var_names}
    ligand_rows = []
    if edge_rows:
        for ligand_name, receptor_name in COMMUNICATION_PAIRS:
            ligand_gene = gene_lookup.get(ligand_name.upper())
            receptor_gene = gene_lookup.get(receptor_name.upper())
            if not ligand_gene or not receptor_gene:
                continue
            ligand_expression = _vector(adata[:, ligand_gene].X)
            receptor_expression = _vector(adata[:, receptor_gene].X)
            scores = [
                float(ligand_expression[source_idx] * receptor_expression[target_idx])
                for source_idx, target_idx, _, _ in edge_rows
            ]
            ligand_rows.append(
                {
                    "ligand_gene": ligand_gene,
                    "receptor_gene": receptor_gene,
                    "edge_score_mean": float(np.mean(scores)),
                    "edge_score_max": float(np.max(scores)),
                }
            )

    if ligand_rows:
        ligand_rows.sort(key=lambda row: row["edge_score_mean"], reverse=True)
        ligand_path = output_dir / "ligand_receptor_scores.csv"
        _write_csv(
            ligand_path,
            ["ligand_gene", "receptor_gene", "edge_score_mean", "edge_score_max"],
            ligand_rows,
        )
        outputs.append((ligand_path, "communication_table", "Ligand receptor scores"))

        top_rows = ligand_rows[:10]
        pair_plot_path = output_dir / "ligand_receptor_top_pairs.png"
        plt.figure(figsize=(7, 5))
        labels_plot = [
            f"{row['ligand_gene']} -> {row['receptor_gene']}" for row in reversed(top_rows)
        ]
        values_plot = [row["edge_score_mean"] for row in reversed(top_rows)]
        plt.barh(labels_plot, values_plot, color="#c65f3d")
        plt.title("Top ligand receptor scores")
        plt.xlabel("Mean edge score")
        plt.tight_layout()
        plt.savefig(pair_plot_path, dpi=220)
        plt.close()
        outputs.append((pair_plot_path, "communication_plot", "Top ligand receptor pairs"))

    return outputs


def generate_result_analyses(
    session: Session,
    model_id: int,
    result_h5ad_path: Path,
    output_dir: Path,
) -> list[tuple[Path, str, str]]:
    if not result_h5ad_path.exists():
        return []

    adata = ad.read_h5ad(result_h5ad_path)
    coords = _resolve_coords(adata)
    if coords is None:
        return []

    outputs: list[tuple[Path, str, str]] = []
    priority_genes = collect_priority_genes(session, model_id)
    outputs.extend(
        _generate_gene_expression_artifacts(
            adata,
            coords,
            output_dir / "gene_patterns",
            priority_genes,
        )
    )
    outputs.extend(
        _generate_communication_artifacts(
            adata,
            coords,
            output_dir / "communication",
        )
    )
    return outputs
