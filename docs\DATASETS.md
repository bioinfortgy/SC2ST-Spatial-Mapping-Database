# Dataset Preparation

This repository does not include large sequencing matrices. Prepare datasets locally under `data/`.

## Expected Structure

```text
data/
  dataset_name/
    scRNA.h5ad
    Spatial.h5ad
    info.txt
```

## Required Files

- `scRNA.h5ad`: single-cell transcriptomic reference object.
- `Spatial.h5ad`: spatial transcriptomics object.
- `info.txt`: human-readable metadata displayed by the database.

## Recommended Metadata

```text
species: Human
tissue: Colorectal cancer
platform: 10x Visium
description: Paired scRNA-seq and spatial transcriptomics dataset for spatial mapping.
```

## Notes

- Keep gene identifiers consistent between scRNA-seq and spatial objects.
- Include spatial coordinates in `Spatial.h5ad`.
- Include cell-type annotations in `scRNA.h5ad` when possible.
- Avoid committing raw or processed matrices to GitHub.
