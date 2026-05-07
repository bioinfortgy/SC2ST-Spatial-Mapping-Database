from __future__ import annotations

from pathlib import Path

import win32com.client


DOCS_ROOT = Path(r"E:\data\backend\docs")
STATIC_DOCS_ROOT = Path(r"E:\data\backend\app\static\docs")
WD_FORMAT_XML_DOCUMENT = 12


MODEL_DOC_LINES = [
    ("heading1", "SC2ST-plus Model Description"),
    (
        "body",
        "This guide summarizes the design logic, core modules, and database-facing outputs of the enhanced spatial mapping model SC2ST-plus.",
    ),
    ("heading2", "1. Model Positioning"),
    (
        "body",
        "SC2ST-plus is the final enhanced model built on top of the baseline SC2ST workflow. It keeps the stable coordinate recovery behavior of SC2ST while adding global layout guidance, local composition recovery, and interpretable outputs.",
    ),
    ("heading2", "2. Key Design Goals"),
    ("bullet", "Preserve stable continuous coordinate recovery."),
    ("bullet", "Improve pseudo-spot composition reconstruction."),
    ("bullet", "Generate outputs that are directly usable in the database and case-study analysis."),
    ("heading2", "3. Main Modules"),
    ("bullet", "Shared expression encoder for paired single-cell and spatial inputs."),
    ("bullet", "Global anchor layout head for coarse spatial skeleton recovery."),
    ("bullet", "Multi-scale spatial context aggregation over neighboring spots."),
    ("bullet", "Coordinate-aware local transport for sparse candidate weighting."),
    ("bullet", "Synthetic pseudo-spot supervision for composition-aware training."),
    ("heading2", "4. Result Outputs"),
    ("bullet", "Mapped h5ad object and spatial cell-type plots."),
    ("bullet", "Gene-level interpretability tables and figures."),
    ("bullet", "Communication-ready outputs for downstream interaction analysis."),
    ("heading2", "5. Database Usage"),
    ("bullet", "Select SC2ST-plus in the Spatial Mapping page."),
    ("bullet", "Compare SC2ST and SC2ST-plus on the same dataset when needed."),
    ("bullet", "Review mapped plots, CSV previews, and downloadable artifacts in the Results page."),
]


GUIDE_DOC_LINES = [
    ("heading1", "Database Usage Guide"),
    (
        "body",
        "This guide explains how to browse datasets, launch mapping runs, and interpret outputs in the single-cell spatial mapping database.",
    ),
    ("heading2", "1. Recommended Workflow"),
    ("bullet", "Open Datasets to inspect metadata, annotations, and downloadable files."),
    ("bullet", "Go to Spatial Mapping to choose a curated dataset or upload paired h5ad files."),
    ("bullet", "Run baseline SC2ST first if you want a quick reference result."),
    ("bullet", "Run SC2ST-plus when you need stronger composition-aware mapping and interpretability outputs."),
    ("bullet", "Use Results to inspect plots, CSV previews, and communication analysis artifacts."),
    ("heading2", "2. How To Read Outputs"),
    ("bullet", "Check whether mapped cell types follow the tissue contour."),
    ("bullet", "Inspect important gene patterns for biologically meaningful spatial structure."),
    ("bullet", "Review communication tables and ligand-receptor summaries after mapping."),
    ("bullet", "Use interpretability outputs to understand which genes support the mapping decision."),
    ("heading2", "3. Practical Notes"),
    ("bullet", "Run records are session-scoped and are not restored when the page is reopened."),
    ("bullet", "Dataset detail pages provide species, tissue, platform, and file download information."),
    ("bullet", "Use the same dataset with both SC2ST and SC2ST-plus for direct comparison."),
]


def _write_lines(selection, lines: list[tuple[str, str]]) -> None:
    for line_type, text in lines:
        selection.Font.Name = "Calibri"
        selection.Font.Bold = 0
        selection.Font.Size = 11
        if line_type == "heading1":
            selection.Font.Bold = 1
            selection.Font.Size = 17
        elif line_type == "heading2":
            selection.Font.Bold = 1
            selection.Font.Size = 13
        elif line_type == "bullet":
            text = f"- {text}"
        selection.TypeText(text)
        selection.TypeParagraph()


def _save_doc(word, output_path: Path, lines: list[tuple[str, str]]) -> None:
    document = word.Documents.Add()
    try:
        selection = word.Selection
        _write_lines(selection, lines)
        document.SaveAs(str(output_path), FileFormat=WD_FORMAT_XML_DOCUMENT)
    finally:
        document.Close(False)


def main() -> None:
    DOCS_ROOT.mkdir(parents=True, exist_ok=True)
    STATIC_DOCS_ROOT.mkdir(parents=True, exist_ok=True)

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        model_path = DOCS_ROOT / "SC2ST_plus_Model_Description.docx"
        guide_path = DOCS_ROOT / "Database_Usage_Guide.docx"
        _save_doc(word, model_path, MODEL_DOC_LINES)
        _save_doc(word, guide_path, GUIDE_DOC_LINES)
    finally:
        word.Quit()

    (STATIC_DOCS_ROOT / model_path.name).write_bytes(model_path.read_bytes())
    (STATIC_DOCS_ROOT / guide_path.name).write_bytes(guide_path.read_bytes())

    print(model_path)
    print(guide_path)


if __name__ == "__main__":
    main()
