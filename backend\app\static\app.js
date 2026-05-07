const SESSION_KEY = "spatialMappingUiSession";
const PREVIEW_ROW_LIMIT = 10;

const state = {
  view: "home",
  uiSessionId: getUiSessionId(),
  datasets: [],
  models: [],
  runs: [],
  caseStudy: null,
  overview: null,
  health: null,
  selectedDatasetId: null,
  selectedModelId: null,
  selectedRunId: null,
  datasetPage: 1,
  mappingPage: 1,
  runPage: 1,
  datasetPageSize: 8,
  mappingPageSize: 6,
  runPageSize: 5,
  datasetSearch: "",
  datasetSourceFilter: "all",
  mappingSearch: "",
  geneFilter: "",
  interpretabilityGeneFilter: "",
  communicationSender: "all",
  communicationReceiver: "all",
  ligandPairFilter: "all",
  networkHighlight: "all",
  csvCache: {},
  jsonCache: {},
  refreshTimer: null,
};

function getUiSessionId() {
  let value = window.sessionStorage.getItem(SESSION_KEY);
  if (!value) {
    value = `session-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
    window.sessionStorage.setItem(SESSION_KEY, value);
  }
  return value;
}

function withSessionHeaders(options = {}) {
  const headers = new Headers(options.headers || {});
  headers.set("X-UI-Session-ID", state.uiSessionId);
  return { ...options, headers };
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, withSessionHeaders(options));
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `Request failed: ${response.status}`);
  }
  return response.json();
}

async function fetchText(url) {
  const response = await fetch(url, withSessionHeaders());
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `Request failed: ${response.status}`);
  }
  return response.text();
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function normalizeText(value) {
  return String(value ?? "").trim().toLowerCase();
}

function paginate(items, page, pageSize) {
  const totalPages = Math.max(1, Math.ceil(items.length / pageSize));
  const safePage = Math.min(Math.max(page, 1), totalPages);
  const start = (safePage - 1) * pageSize;
  return {
    items: items.slice(start, start + pageSize),
    page: safePage,
    totalPages,
    totalItems: items.length,
  };
}

function formatShape(summary) {
  if (!summary) return "N/A";
  return `${summary.n_obs ?? "?"} x ${summary.n_vars ?? "?"}`;
}

function formatArray(items) {
  if (!items || items.length === 0) return "N/A";
  return items.join(", ");
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let unitIndex = 0;
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024;
    unitIndex += 1;
  }
  return `${value.toFixed(unitIndex === 0 ? 0 : 1)} ${units[unitIndex]}`;
}

function formatDateTime(value) {
  if (!value) return "N/A";
  return new Date(value).toLocaleString();
}

function currentDataset() {
  return state.datasets.find((dataset) => dataset.id === state.selectedDatasetId) || null;
}

function currentRun() {
  return state.runs.find((run) => run.id === state.selectedRunId) || null;
}

function setView(view) {
  state.view = view;
  document.querySelectorAll(".nav-chip").forEach((button) => {
    button.classList.toggle("active", button.dataset.view === view);
  });
  document.querySelectorAll(".page-view").forEach((panel) => {
    panel.classList.toggle("active", panel.dataset.viewPanel === view);
  });
}

function renderPagination(containerId, pageState, onChange) {
  const container = document.getElementById(containerId);
  if (!container) return;
  container.innerHTML = `
    <button class="pager-button" ${pageState.page <= 1 ? "disabled" : ""} data-action="prev">Prev</button>
    <span class="pager-label">Page ${pageState.page} / ${pageState.totalPages}</span>
    <button class="pager-button" ${pageState.page >= pageState.totalPages ? "disabled" : ""} data-action="next">Next</button>
  `;
  container.querySelectorAll("[data-action]").forEach((button) => {
    button.addEventListener("click", () => {
      const nextPage = button.dataset.action === "prev" ? pageState.page - 1 : pageState.page + 1;
      onChange(nextPage);
    });
  });
}

function filteredDatasets() {
  const query = normalizeText(state.datasetSearch);
  return state.datasets.filter((dataset) => {
    const matchesSource =
      state.datasetSourceFilter === "all" ||
      (state.datasetSourceFilter === "curated" && !dataset.is_user_upload) ||
      (state.datasetSourceFilter === "upload" && dataset.is_user_upload);
    if (!matchesSource) {
      return false;
    }
    if (!query) {
      return true;
    }
    const haystack = [
      dataset.name,
      dataset.description,
      dataset.species,
      dataset.tissue,
      dataset.platform,
      dataset.source_dir,
      ...(dataset.scrna_summary?.annotation_columns || []),
    ]
      .filter(Boolean)
      .join(" ");
    return normalizeText(haystack).includes(query);
  });
}

function mappingDatasets() {
  const query = normalizeText(state.mappingSearch);
  return state.datasets.filter((dataset) => {
    if (!query) {
      return true;
    }
    const haystack = [
      dataset.name,
      dataset.description,
      dataset.species,
      dataset.tissue,
      dataset.platform,
      dataset.source_dir,
    ]
      .filter(Boolean)
      .join(" ");
    return normalizeText(haystack).includes(query);
  });
}

function resetRunFilters() {
  state.geneFilter = "";
  state.interpretabilityGeneFilter = "";
  state.communicationSender = "all";
  state.communicationReceiver = "all";
  state.ligandPairFilter = "all";
  state.networkHighlight = "all";
}

function selectRun(runId) {
  state.selectedRunId = runId;
  resetRunFilters();
  renderRunList();
  renderRunDetail();
}

function renderOverview() {
  const container = document.getElementById("overviewGrid");
  const overview = state.overview || {};
  const cards = [
    ["Curated datasets", overview.curated_dataset_count ?? 0, "Reference paired datasets indexed in the repository"],
    ["User uploads", overview.user_upload_count ?? 0, "Paired h5ad datasets added through the web portal"],
    ["Registered models", overview.model_count ?? 0, "Spatial mapping models currently available in the database"],
    ["Session runs", overview.run_count ?? 0, "Runs that belong to the current browser session"],
    ["Indexed scRNA cells", overview.total_scrna_cells ?? 0, "Total single cells stored across all indexed datasets"],
    ["Indexed spatial spots", overview.total_spatial_spots ?? 0, "Total spatial coordinates stored across all indexed datasets"],
  ];
  container.innerHTML = cards
    .map(
      ([label, value, note]) => `
        <article class="metric-card">
          <div class="metric-label">${escapeHtml(label)}</div>
          <div class="metric-value">${escapeHtml(value)}</div>
          <div class="metric-subtext">${escapeHtml(note)}</div>
        </article>
      `
    )
    .join("");
}

function renderRuntime() {
  const ready = state.health?.runtime_ready;
  const dependencies = Object.entries(state.health?.dependencies || {});
  document.getElementById("runtimeStatus").textContent = ready ? "Ready" : "Check";
  document.getElementById("dependencySummary").textContent = `${dependencies.filter(([, meta]) => meta.available).length}/${dependencies.length || 0} dependencies ready`;

  const runtimeCard = document.getElementById("runtimeCard");
  runtimeCard.className = "detail-panel";
  runtimeCard.innerHTML = `
    <article class="mini-card">
      <div class="mini-card-title">Session</div>
      <div class="cell-note">Run records are visible only in the current browser session and are not restored when the page is reopened.</div>
      <div class="mono">${escapeHtml(state.uiSessionId)}</div>
    </article>
    ${dependencies
      .map(
        ([name, meta]) => `
          <article class="mini-card">
            <div class="mini-card-title">${escapeHtml(name)}</div>
            <div>${meta.available ? "available" : "missing"}</div>
            <div class="cell-note">${escapeHtml(meta.version || meta.error || "")}</div>
          </article>
        `
      )
      .join("")}
  `;
}

function modelFeatureChips(model) {
  const name = String(model?.name || "").toLowerCase();
  if (name.includes("sc2st-plus") || name.includes("plus")) {
    return ["Global layout", "Composition-aware", "Interpretability"];
  }
  if (name.includes("hybrid") || name.includes("dual-head")) {
    return ["Dual-head mapping", "Composition-aware", "Interpretability"];
  }
  if (name.includes("graph")) {
    return ["Global layout", "Composition-aware", "Interpretability"];
  }
  if (name === "sc2st" || name.includes("baseline")) {
    return ["Residual projection", "Stable baseline", "Fast runtime"];
  }
  return ["Spatial mapping", "Paired h5ad", "Downloadable outputs"];
}

function renderHomeModels() {
  const container = document.getElementById("homeModelShowcase");
  if (!container) return;
  if (!state.models.length) {
    container.innerHTML = '<div class="empty-state inline-empty">No models are available for the home showcase yet.</div>';
    return;
  }

  container.innerHTML = state.models
    .map((model) => {
      const chips = modelFeatureChips(model);
      return `
        <article class="model-showcase-card-item ${model.id === state.selectedModelId ? "selected-card" : ""}">
          <div class="model-topline">
            <span class="signal-mini-label">MODEL</span>
            <span class="model-version">${escapeHtml(model.version || "N/A")}</span>
          </div>
          <strong>${escapeHtml(model.name || "Unnamed model")}</strong>
          <p>${escapeHtml(model.description || "No model description is available yet.")}</p>
          <div class="model-chip-row">
            ${chips.map((chip) => `<span class="model-chip">${escapeHtml(chip)}</span>`).join("")}
          </div>
          <div class="cell-note">Status: ${escapeHtml(model.status || "unknown")}</div>
          <div class="model-link-row">
            <button class="small-button" data-home-model="${model.id}">Use this model</button>
          </div>
        </article>
      `;
    })
    .join("");

  container.querySelectorAll("[data-home-model]").forEach((button) => {
    button.addEventListener("click", () => {
      state.selectedModelId = Number(button.dataset.homeModel);
      renderModelSelectorOptions();
      renderModelChooser();
      renderHomeModels();
      setView("mapping");
    });
  });
}

function renderCaseStudy() {
  const header = document.getElementById("caseStudyHeader");
  const metricGrid = document.getElementById("caseMetricGrid");
  const findings = document.getElementById("caseFindings");
  const story = document.getElementById("caseStorySections");
  const sampleBody = document.getElementById("caseSampleTableBody");
  const communicationNotes = document.getElementById("caseCommunicationNotes");
  const neighborBody = document.getElementById("caseNeighborTableBody");
  const lrBody = document.getElementById("caseLrTableBody");
  const figureGroups = document.getElementById("caseFigureGroups");

  const payload = state.caseStudy;
  if (!payload) {
    header.className = "detail-panel empty-state";
    header.textContent = "CRC case-study data are not available yet.";
    metricGrid.innerHTML = "";
    findings.innerHTML = "";
    story.innerHTML = "";
    sampleBody.innerHTML = '<tr><td colspan="7" class="empty-table">No case-study sample summary is available.</td></tr>';
    communicationNotes.innerHTML = "";
    neighborBody.innerHTML = '<tr><td colspan="4" class="empty-table">No communication summary is available.</td></tr>';
    lrBody.innerHTML = '<tr><td colspan="3" class="empty-table">No ligand-receptor summary is available.</td></tr>';
    figureGroups.innerHTML = '<div class="empty-state inline-empty">No case-study figures are available.</div>';
    return;
  }

  header.className = "detail-panel";
  header.innerHTML = `
    <article class="mini-card">
      <div class="mini-card-title">Case Theme</div>
      <div>${escapeHtml(payload.title || "CRC Case Study")}</div>
      <div class="cell-note">${escapeHtml(payload.subtitle || "")}</div>
    </article>
    <article class="mini-card">
      <div class="mini-card-title">Focus Subtype</div>
      <div class="mono">${escapeHtml(payload.focus_subtype || "N/A")}</div>
      <div class="cell-note">The story centers on the mapped macrophage state and its spatial partners.</div>
    </article>
    <article class="mini-card">
      <div class="mini-card-title">Report Downloads</div>
      <div class="case-download-row">
        ${(payload.downloads || [])
          .map(
            (item) =>
              `<a class="inline-link" href="${item.url}" target="_blank" rel="noreferrer">${escapeHtml(item.label)}</a>`
          )
          .join(" | ")}
      </div>
    </article>
  `;

  metricGrid.innerHTML = (payload.metric_cards || [])
    .map(
      (card) => `
        <article class="metric-card">
          <div class="metric-label">${escapeHtml(card.label)}</div>
          <div class="metric-value">${escapeHtml(card.value)}</div>
          <div class="metric-subtext">${escapeHtml(card.note || "")}</div>
        </article>
      `
    )
    .join("");

  findings.innerHTML = (payload.key_findings || [])
    .map(
      (item) => `
        <article class="mini-card case-note-card">
          <div class="mini-card-title">Key Finding</div>
          <div>${escapeHtml(item)}</div>
        </article>
      `
    )
    .join("");

  story.innerHTML = (payload.story_sections || [])
    .map(
      (section) => `
        <article class="mini-card">
          <div class="mini-card-title">${escapeHtml(section.title)}</div>
          <div>${escapeHtml(section.body)}</div>
        </article>
      `
    )
    .join("");

  sampleBody.innerHTML = (payload.sample_summary || [])
    .map(
      (row) => `
        <tr>
          <td>${escapeHtml(row.sample_id)}</td>
          <td>${escapeHtml(row.platform)}</td>
          <td>${escapeHtml(row.focus_positive_spots)}</td>
          <td>${escapeHtml(row.focus_positive_rate)}</td>
          <td>${escapeHtml(row.rho_myeloids)}</td>
          <td>${escapeHtml(row.rho_stromal)}</td>
          <td>${escapeHtml(row.rho_apoc1)}</td>
        </tr>
      `
    )
    .join("");
  if (!sampleBody.innerHTML) {
    sampleBody.innerHTML = '<tr><td colspan="7" class="empty-table">No case-study sample summary is available.</td></tr>';
  }

  communicationNotes.innerHTML = ((payload.communication || {}).story || [])
    .map(
      (item) => `
        <article class="mini-card case-note-card">
          <div class="mini-card-title">Communication Note</div>
          <div>${escapeHtml(item)}</div>
        </article>
      `
    )
    .join("");

  neighborBody.innerHTML = ((payload.communication || {}).neighbor_summary || [])
    .map(
      (row) => `
        <tr>
          <td>${escapeHtml(row.display_label)}</td>
          <td>${escapeHtml(row.mean_enrichment)}</td>
          <td>${escapeHtml(row.min_enrichment)}</td>
          <td>${escapeHtml(row.max_enrichment)}</td>
        </tr>
      `
    )
    .join("");
  if (!neighborBody.innerHTML) {
    neighborBody.innerHTML = '<tr><td colspan="4" class="empty-table">No communication summary is available.</td></tr>';
  }

  lrBody.innerHTML = ((payload.communication || {}).top_ligand_receptor || [])
    .map(
      (row) => `
        <tr>
          <td>${escapeHtml(row.interaction_pair)}</td>
          <td>${escapeHtml(row.ligand_receptor)}</td>
          <td>${escapeHtml(row.score)}</td>
        </tr>
      `
    )
    .join("");
  if (!lrBody.innerHTML) {
    lrBody.innerHTML = '<tr><td colspan="3" class="empty-table">No ligand-receptor summary is available.</td></tr>';
  }

  figureGroups.innerHTML = (payload.figure_groups || [])
    .map(
      (group) => `
        <div class="subsection case-figure-section">
          <h3>${escapeHtml(group.title)}</h3>
          <div class="image-grid">
            ${(group.items || [])
              .map(
                (item) => `
                  <article class="image-card">
                    <img src="${item.url}" alt="${escapeHtml(item.title)}" loading="lazy" />
                    <div class="image-card-footer">
                      <strong>${escapeHtml(item.title)}</strong>
                      <div class="cell-note">${escapeHtml(item.caption || "")}</div>
                      <a class="inline-link" href="${item.url}" target="_blank" rel="noreferrer">Open</a>
                    </div>
                  </article>
                `
              )
              .join("")}
          </div>
        </div>
      `
    )
    .join("");
  if (!figureGroups.innerHTML) {
    figureGroups.innerHTML = '<div class="empty-state inline-empty">No case-study figures are available.</div>';
  }
}

function renderDatasetTable() {
  const pageState = paginate(filteredDatasets(), state.datasetPage, state.datasetPageSize);
  state.datasetPage = pageState.page;

  const tbody = document.getElementById("datasetTableBody");
  tbody.innerHTML = pageState.items
    .map((dataset) => {
      const selected = dataset.id === state.selectedDatasetId;
      return `
        <tr class="${selected ? "selected-row" : ""}" data-dataset-id="${dataset.id}">
          <td>
            <strong>${escapeHtml(dataset.name)}</strong>
            <div class="cell-note">${escapeHtml(formatArray(dataset.scrna_summary?.annotation_columns))}</div>
          </td>
          <td>${dataset.is_user_upload ? "User upload" : "Curated"}</td>
          <td>${escapeHtml(dataset.species || "N/A")}</td>
          <td>${escapeHtml(dataset.tissue || "N/A")}</td>
          <td>${escapeHtml(dataset.platform || "N/A")}</td>
          <td>${escapeHtml(formatShape(dataset.scrna_summary))}</td>
          <td>${escapeHtml(formatShape(dataset.spatial_summary))}</td>
        </tr>
      `;
    })
    .join("");

  if (!pageState.items.length) {
    tbody.innerHTML = `
      <tr>
        <td colspan="7" class="empty-table">No datasets match the current filters.</td>
      </tr>
    `;
  }

  tbody.querySelectorAll("[data-dataset-id]").forEach((row) => {
    row.addEventListener("click", () => {
      state.selectedDatasetId = Number(row.dataset.datasetId);
      document.getElementById("runDatasetSelect").value = String(state.selectedDatasetId);
      renderDatasetTable();
      renderDatasetDetail();
      renderDatasetChooser();
    });
  });

  renderPagination("datasetPaginationTop", pageState, (nextPage) => {
    state.datasetPage = nextPage;
    renderDatasetTable();
  });
  renderPagination("datasetPaginationBottom", pageState, (nextPage) => {
    state.datasetPage = nextPage;
    renderDatasetTable();
  });
}

function renderDatasetDetail() {
  const container = document.getElementById("datasetDetail");
  const dataset = currentDataset();
  if (!dataset) {
    container.className = "detail-panel empty-state";
    container.textContent = "Select a dataset to inspect matrices, annotations, coordinates, and file downloads.";
    return;
  }

  const fileCards = dataset.files
    .map(
      (file) => `
        <article class="mini-card">
          <div class="mini-card-title">${escapeHtml(file.role.toUpperCase())}</div>
          <div>${escapeHtml(file.filename)}</div>
          <div class="cell-note">${escapeHtml(formatBytes(file.size_bytes))}</div>
          <a class="inline-link" href="${file.download_url}" target="_blank" rel="noreferrer">Download</a>
        </article>
      `
    )
    .join("");

  const coordinatePairs = (dataset.spatial_summary?.coordinate_columns || []).map((item) => item.join(" / "));
  container.className = "detail-panel";
  container.innerHTML = `
    <div class="detail-grid">
      <article class="mini-card">
        <div class="mini-card-title">Dataset type</div>
        <div>${dataset.is_user_upload ? "User upload" : "Curated repository dataset"}</div>
        <div class="cell-note">${escapeHtml(dataset.description || "No description available.")}</div>
      </article>
      <article class="mini-card">
        <div class="mini-card-title">Species</div>
        <div>${escapeHtml(dataset.species || "N/A")}</div>
        <div class="cell-note">Tissue: ${escapeHtml(dataset.tissue || "N/A")}</div>
      </article>
      <article class="mini-card">
        <div class="mini-card-title">Platform</div>
        <div>${escapeHtml(dataset.platform || "N/A")}</div>
        <div class="cell-note">Source path: ${escapeHtml(dataset.source_dir || "N/A")}</div>
      </article>
    </div>
    <div class="detail-grid">
      <article class="mini-card">
        <div class="mini-card-title">scRNA matrix</div>
        <div>${escapeHtml(formatShape(dataset.scrna_summary))}</div>
        <div class="cell-note">Annotations: ${escapeHtml(formatArray(dataset.scrna_summary?.annotation_columns))}</div>
      </article>
      <article class="mini-card">
        <div class="mini-card-title">Spatial matrix</div>
        <div>${escapeHtml(formatShape(dataset.spatial_summary))}</div>
        <div class="cell-note">Coordinates: ${escapeHtml(formatArray(coordinatePairs))}</div>
      </article>
      <article class="mini-card">
        <div class="mini-card-title">Timeline</div>
        <div>Created: ${escapeHtml(formatDateTime(dataset.created_at))}</div>
        <div class="cell-note">Updated: ${escapeHtml(formatDateTime(dataset.updated_at))}</div>
      </article>
    </div>
    <div class="subsection">
      <h3>Dataset Files</h3>
      <div class="detail-grid">${fileCards}</div>
    </div>
  `;
}

function renderDatasetChooser() {
  const pageState = paginate(mappingDatasets(), state.mappingPage, state.mappingPageSize);
  state.mappingPage = pageState.page;

  const container = document.getElementById("datasetChooser");
  container.innerHTML = pageState.items
    .map(
      (dataset) => `
        <article class="portal-card ${dataset.id === state.selectedDatasetId ? "selected-card" : ""}">
          <div class="mini-card-title">${escapeHtml(dataset.name)}</div>
          <div class="cell-note">${escapeHtml(dataset.species || "N/A")} | ${escapeHtml(dataset.tissue || "N/A")}</div>
          <div class="cell-note">Platform: ${escapeHtml(dataset.platform || "N/A")}</div>
          <div class="cell-note">${escapeHtml(formatShape(dataset.scrna_summary))} | ${escapeHtml(formatShape(dataset.spatial_summary))}</div>
          <div class="cell-note">${escapeHtml(formatArray(dataset.scrna_summary?.annotation_columns))}</div>
          <button class="small-button" data-choose-dataset="${dataset.id}">Use This Dataset</button>
        </article>
      `
    )
    .join("");

  if (!pageState.items.length) {
    container.innerHTML = '<div class="empty-state inline-empty">No datasets match the current search.</div>';
  }

  container.querySelectorAll("[data-choose-dataset]").forEach((button) => {
    button.addEventListener("click", () => {
      state.selectedDatasetId = Number(button.dataset.chooseDataset);
      document.getElementById("runDatasetSelect").value = String(state.selectedDatasetId);
      renderDatasetTable();
      renderDatasetDetail();
      renderDatasetChooser();
      setView("mapping");
    });
  });

  renderPagination("mappingPagination", pageState, (nextPage) => {
    state.mappingPage = nextPage;
    renderDatasetChooser();
  });
}

function renderRunSelectorOptions() {
  const select = document.getElementById("runDatasetSelect");
  select.innerHTML = state.datasets
    .map((dataset) => `<option value="${dataset.id}">${escapeHtml(dataset.name)}</option>`)
    .join("");
  if (state.selectedDatasetId) {
    select.value = String(state.selectedDatasetId);
  }
}

function renderModelSelectorOptions() {
  const select = document.getElementById("runModelSelect");
  select.innerHTML = state.models
    .map((model) => `<option value="${model.id}">${escapeHtml(model.name)}</option>`)
    .join("");
  if (state.selectedModelId) {
    select.value = String(state.selectedModelId);
  }
}

function renderModelChooser() {
  const container = document.getElementById("modelChooser");
  if (!state.models.length) {
    container.innerHTML = '<div class="empty-state inline-empty">No mapping models are registered.</div>';
    return;
  }

  container.innerHTML = state.models
    .map(
      (model) => `
        <article class="portal-card ${model.id === state.selectedModelId ? "selected-card" : ""}">
          <div class="mini-card-title">${escapeHtml(model.name)}</div>
          <div class="cell-note">Version: ${escapeHtml(model.version || "N/A")}</div>
          <div class="cell-note">${escapeHtml(model.description || "No description available.")}</div>
          <div class="cell-note">Status: ${escapeHtml(model.status || "unknown")}</div>
          <button class="small-button" data-choose-model="${model.id}">Use This Model</button>
        </article>
      `
    )
    .join("");

  container.querySelectorAll("[data-choose-model]").forEach((button) => {
    button.addEventListener("click", () => {
      state.selectedModelId = Number(button.dataset.chooseModel);
      renderModelSelectorOptions();
      renderModelChooser();
      renderHomeModels();
    });
  });
}

function renderRunList() {
  const pageState = paginate(state.runs, state.runPage, state.runPageSize);
  state.runPage = pageState.page;
  const container = document.getElementById("runList");

  if (!state.runs.length) {
    container.innerHTML = `
      <div class="empty-state inline-empty">
        No mapping runs have been created in this browser session yet.
      </div>
    `;
    renderPagination("runPaginationTop", pageState, () => {});
    renderPagination("runPaginationBottom", pageState, () => {});
    return;
  }

  container.innerHTML = pageState.items
    .map((run) => {
      const selected = run.id === state.selectedRunId;
      return `
        <article class="detail-card clickable-card ${selected ? "selected-card" : ""}" data-run-id="${run.id}">
          <div class="pill-row">
            <span class="pill">${escapeHtml(run.status)}</span>
            <span class="pill">${escapeHtml(run.dataset_name || "Unknown dataset")}</span>
          </div>
          <p><strong>${escapeHtml(run.model_name || "Spatial mapping model")}</strong></p>
          <p class="cell-note">${escapeHtml(formatDateTime(run.created_at))}</p>
        </article>
      `;
    })
    .join("");

  container.querySelectorAll("[data-run-id]").forEach((card) => {
    card.addEventListener("click", () => {
      selectRun(Number(card.dataset.runId));
    });
  });

  renderPagination("runPaginationTop", pageState, (nextPage) => {
    state.runPage = nextPage;
    renderRunList();
  });
  renderPagination("runPaginationBottom", pageState, (nextPage) => {
    state.runPage = nextPage;
    renderRunList();
  });
}

function artifactLinks(artifacts) {
  return artifacts
    .map(
      (artifact) =>
        `<a class="inline-link" href="${artifact.download_url}" target="_blank" rel="noreferrer">${escapeHtml(artifact.label)}</a>`
    )
    .join(" | ");
}

function imageGallery(artifacts, emptyMessage) {
  if (!artifacts.length) {
    return `<div class="cell-note">${escapeHtml(emptyMessage)}</div>`;
  }
  return artifacts
    .map(
      (artifact) => `
        <article class="image-card">
          <img src="${artifact.download_url}" alt="${escapeHtml(artifact.label)}" loading="lazy" />
          <div class="image-card-footer">
            <strong>${escapeHtml(artifact.label)}</strong>
            <a class="inline-link" href="${artifact.download_url}" target="_blank" rel="noreferrer">Open</a>
          </div>
        </article>
      `
    )
    .join("");
}

function parseCsvLine(line) {
  const values = [];
  let current = "";
  let inQuotes = false;

  for (let index = 0; index < line.length; index += 1) {
    const char = line[index];
    if (char === '"') {
      if (inQuotes && line[index + 1] === '"') {
        current += '"';
        index += 1;
      } else {
        inQuotes = !inQuotes;
      }
      continue;
    }
    if (char === "," && !inQuotes) {
      values.push(current);
      current = "";
      continue;
    }
    current += char;
  }
  values.push(current);
  return values;
}

function parseCsv(text) {
  const cleaned = text.replace(/^\uFEFF/, "");
  const lines = cleaned.split(/\r?\n/).filter((line) => line.trim().length > 0);
  if (!lines.length) {
    return { columns: [], rows: [] };
  }
  const columns = parseCsvLine(lines[0]);
  const rows = lines.slice(1).map((line) => {
    const values = parseCsvLine(line);
    const row = {};
    columns.forEach((column, index) => {
      row[column] = values[index] ?? "";
    });
    return row;
  });
  return { columns, rows };
}

async function ensureCsvLoaded(artifact) {
  if (!artifact || state.csvCache[artifact.id]) {
    return;
  }
  state.csvCache[artifact.id] = { loading: true, columns: [], rows: [] };
  if (currentRun()) {
    renderRunDetail();
  }
  try {
    const text = await fetchText(artifact.download_url);
    state.csvCache[artifact.id] = { loading: false, error: null, ...parseCsv(text) };
  } catch (error) {
    state.csvCache[artifact.id] = {
      loading: false,
      error: error.message,
      columns: [],
      rows: [],
    };
  }
  if (currentRun()) {
    renderRunDetail();
  }
}

function primeCsvArtifacts(artifacts) {
  artifacts.filter(Boolean).forEach((artifact) => {
    if (!state.csvCache[artifact.id]) {
      ensureCsvLoaded(artifact);
    }
  });
}

async function ensureJsonLoaded(artifact) {
  if (!artifact || state.jsonCache[artifact.id]) {
    return;
  }
  state.jsonCache[artifact.id] = { loading: true };
  if (currentRun()) {
    renderRunDetail();
  }
  try {
    const text = await fetchText(artifact.download_url);
    state.jsonCache[artifact.id] = {
      loading: false,
      error: null,
      payload: JSON.parse(text),
    };
  } catch (error) {
    state.jsonCache[artifact.id] = {
      loading: false,
      error: error.message,
      payload: null,
    };
  }
  if (currentRun()) {
    renderRunDetail();
  }
}

function primeJsonArtifacts(artifacts) {
  artifacts.filter(Boolean).forEach((artifact) => {
    if (!state.jsonCache[artifact.id]) {
      ensureJsonLoaded(artifact);
    }
  });
}

function previewTable(columns, rows, emptyMessage) {
  if (!rows.length) {
    return `<div class="empty-state inline-empty">${escapeHtml(emptyMessage)}</div>`;
  }
  const visibleRows = rows.slice(0, PREVIEW_ROW_LIMIT);
  return `
    <div class="table-shell preview-shell">
      <table>
        <thead>
          <tr>${columns.map((column) => `<th>${escapeHtml(column)}</th>`).join("")}</tr>
        </thead>
        <tbody>
          ${visibleRows
            .map(
              (row) => `
                <tr>
                  ${columns.map((column) => `<td>${escapeHtml(row[column])}</td>`).join("")}
                </tr>
              `
            )
            .join("")}
        </tbody>
      </table>
    </div>
  `;
}

function previewBlock(title, description, controlsHtml, artifact, data, filteredRows, emptyMessage) {
  if (!artifact) {
    return `
      <div class="preview-block">
        <div class="preview-header">
          <div>
            <h3>${escapeHtml(title)}</h3>
            <div class="cell-note">${escapeHtml(description)}</div>
          </div>
        </div>
        <div class="cell-note">No CSV artifact is available for this section.</div>
      </div>
    `;
  }

  if (!data || data.loading) {
    return `
      <div class="preview-block">
        <div class="preview-header">
          <div>
            <h3>${escapeHtml(title)}</h3>
            <div class="cell-note">${escapeHtml(description)}</div>
          </div>
          <a class="inline-link" href="${artifact.download_url}" target="_blank" rel="noreferrer">Download CSV</a>
        </div>
        <div class="cell-note">Loading CSV preview...</div>
      </div>
    `;
  }

  if (data.error) {
    return `
      <div class="preview-block">
        <div class="preview-header">
          <div>
            <h3>${escapeHtml(title)}</h3>
            <div class="cell-note">${escapeHtml(description)}</div>
          </div>
          <a class="inline-link" href="${artifact.download_url}" target="_blank" rel="noreferrer">Download CSV</a>
        </div>
        <div class="cell-note">${escapeHtml(data.error)}</div>
      </div>
    `;
  }

  return `
    <div class="preview-block">
      <div class="preview-header">
        <div>
          <h3>${escapeHtml(title)}</h3>
          <div class="cell-note">${escapeHtml(description)}</div>
        </div>
        <div class="preview-meta">
          <span>${filteredRows.length} row(s)</span>
          <a class="inline-link" href="${artifact.download_url}" target="_blank" rel="noreferrer">Download CSV</a>
        </div>
      </div>
      ${controlsHtml}
      ${previewTable(data.columns, filteredRows, emptyMessage)}
      ${filteredRows.length > PREVIEW_ROW_LIMIT ? `<div class="cell-note">Showing the first ${PREVIEW_ROW_LIMIT} rows of ${filteredRows.length} filtered rows.</div>` : ""}
    </div>
  `;
}

function renderGenePreview(artifact) {
  const data = artifact ? state.csvCache[artifact.id] : null;
  const rows = data?.rows || [];
  const filteredRows = rows.filter((row) => {
    if (!state.geneFilter) {
      return true;
    }
    return normalizeText(row.gene).includes(normalizeText(state.geneFilter));
  });
  return previewBlock(
    "Gene Summary Preview",
    "Filter mapped important genes by gene symbol and preview the summary table.",
    `
      <div class="preview-toolbar">
        <label class="select-label">
          Filter gene
          <input id="geneFilterInput" type="search" value="${escapeHtml(state.geneFilter)}" placeholder="Gene symbol" />
        </label>
      </div>
    `,
    artifact,
    data,
    filteredRows,
    "No gene summary rows match the current filter."
  );
}

function renderCommunicationPreview(artifact) {
  const data = artifact ? state.csvCache[artifact.id] : null;
  const rows = data?.rows || [];
  const senders = [...new Set(rows.map((row) => row.sender_celltype).filter(Boolean))].sort();
  const receivers = [...new Set(rows.map((row) => row.receiver_celltype).filter(Boolean))].sort();
  const filteredRows = rows.filter((row) => {
    const senderMatch =
      state.communicationSender === "all" || row.sender_celltype === state.communicationSender;
    const receiverMatch =
      state.communicationReceiver === "all" || row.receiver_celltype === state.communicationReceiver;
    return senderMatch && receiverMatch;
  });

  return previewBlock(
    "Cell Communication Preview",
    "Filter interaction rows by sender and receiver cell type.",
    `
      <div class="preview-toolbar two-column-toolbar">
        <label class="select-label">
          Sender cell type
          <select id="communicationSenderFilter">
            <option value="all">All senders</option>
            ${senders
              .map(
                (value) =>
                  `<option value="${escapeHtml(value)}" ${value === state.communicationSender ? "selected" : ""}>${escapeHtml(value)}</option>`
              )
              .join("")}
          </select>
        </label>
        <label class="select-label">
          Receiver cell type
          <select id="communicationReceiverFilter">
            <option value="all">All receivers</option>
            ${receivers
              .map(
                (value) =>
                  `<option value="${escapeHtml(value)}" ${value === state.communicationReceiver ? "selected" : ""}>${escapeHtml(value)}</option>`
              )
              .join("")}
          </select>
        </label>
      </div>
    `,
    artifact,
    data,
    filteredRows,
    "No communication rows match the current filter."
  );
}

function renderLigandPreview(artifact) {
  const data = artifact ? state.csvCache[artifact.id] : null;
  const rows = data?.rows || [];
  const pairValues = [
    ...new Set(
      rows
        .map((row) => `${row.ligand_gene || ""} -> ${row.receptor_gene || ""}`)
        .filter((value) => value !== " -> ")
    ),
  ].sort();
  const filteredRows = rows.filter((row) => {
    if (state.ligandPairFilter === "all") {
      return true;
    }
    return `${row.ligand_gene || ""} -> ${row.receptor_gene || ""}` === state.ligandPairFilter;
  });

  return previewBlock(
    "Ligand-Receptor Preview",
    "Filter ligand-receptor scores by gene pair.",
    `
      <div class="preview-toolbar">
        <label class="select-label">
          Gene pair
          <select id="ligandPairFilter">
            <option value="all">All gene pairs</option>
            ${pairValues
              .map(
                (value) =>
                  `<option value="${escapeHtml(value)}" ${value === state.ligandPairFilter ? "selected" : ""}>${escapeHtml(value)}</option>`
              )
              .join("")}
          </select>
        </label>
      </div>
    `,
    artifact,
    data,
    filteredRows,
    "No ligand-receptor rows match the current filter."
  );
}

function renderInterpretabilityPreview(artifact) {
  const data = artifact ? state.csvCache[artifact.id] : null;
  const rows = data?.rows || [];
  const filteredRows = rows.filter((row) => {
    if (!state.interpretabilityGeneFilter) {
      return true;
    }
    return normalizeText(row.gene).includes(normalizeText(state.interpretabilityGeneFilter));
  });

  return previewBlock(
    "Interpretability Preview",
    "Inspect gradient-based gene importance scores from SC2ST-plus.",
    `
      <div class="preview-toolbar">
        <label class="select-label">
          Filter gene
          <input id="interpretabilityGeneFilterInput" type="search" value="${escapeHtml(state.interpretabilityGeneFilter)}" placeholder="Gene symbol" />
        </label>
      </div>
    `,
    artifact,
    data,
    filteredRows,
    "No interpretability rows match the current filter."
  );
}

function colorForCelltype(label, orderedLabels) {
  const palette = [
    "#b55a37",
    "#2f6c8f",
    "#6b8e23",
    "#8f5ea7",
    "#cf7d2a",
    "#d1495b",
    "#3a7d6b",
    "#5262c7",
    "#a65d6d",
    "#65823f",
    "#c95d1f",
    "#4b79a1",
  ];
  const index = Math.max(orderedLabels.indexOf(label), 0);
  return palette[index % palette.length];
}

function renderCommunicationNetworkInteractive(artifact) {
  if (!artifact) {
    return `
      <div class="preview-block">
        <div class="preview-header">
          <div>
            <h3>Interactive Communication Network</h3>
            <div class="cell-note">No network data is available for interactive highlighting.</div>
          </div>
        </div>
      </div>
    `;
  }

  const record = state.jsonCache[artifact.id];
  if (!record || record.loading) {
    return `
      <div class="preview-block">
        <div class="preview-header">
          <div>
            <h3>Interactive Communication Network</h3>
            <div class="cell-note">Loading sampled network data...</div>
          </div>
          <a class="inline-link" href="${artifact.download_url}" target="_blank" rel="noreferrer">Download JSON</a>
        </div>
      </div>
    `;
  }

  if (record.error || !record.payload) {
    return `
      <div class="preview-block">
        <div class="preview-header">
          <div>
            <h3>Interactive Communication Network</h3>
            <div class="cell-note">${escapeHtml(record.error || "Network data is not available.")}</div>
          </div>
          <a class="inline-link" href="${artifact.download_url}" target="_blank" rel="noreferrer">Download JSON</a>
        </div>
      </div>
    `;
  }

  const payload = record.payload;
  const nodes = payload.nodes || [];
  const edges = payload.edges || [];
  const celltypes = payload.celltypes || [];
  const selected = state.networkHighlight;

  if (!nodes.length) {
    return `
      <div class="preview-block">
        <div class="preview-header">
          <div>
            <h3>Interactive Communication Network</h3>
            <div class="cell-note">The sampled network did not contain any nodes.</div>
          </div>
        </div>
      </div>
    `;
  }

  const width = 720;
  const height = 420;
  const padding = 24;
  const xs = nodes.map((node) => Number(node.x));
  const ys = nodes.map((node) => Number(node.y));
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;

  const projectedNodes = nodes.map((node) => {
    const x = padding + ((Number(node.x) - minX) / spanX) * (width - padding * 2);
    const y = height - padding - ((Number(node.y) - minY) / spanY) * (height - padding * 2);
    const highlighted = selected === "all" || node.celltype === selected;
    return { ...node, px: x, py: y, highlighted };
  });
  const nodeLookup = new Map(projectedNodes.map((node) => [node.id, node]));

  const edgeMarkup = edges
    .map((edge) => {
      const source = nodeLookup.get(edge.source);
      const target = nodeLookup.get(edge.target);
      if (!source || !target) {
        return "";
      }
      const highlighted =
        selected === "all" ||
        edge.source_celltype === selected ||
        edge.target_celltype === selected;
      return `
        <line
          x1="${source.px.toFixed(2)}"
          y1="${source.py.toFixed(2)}"
          x2="${target.px.toFixed(2)}"
          y2="${target.py.toFixed(2)}"
          stroke="${highlighted ? "#b55a37" : "#bcb2a8"}"
          stroke-opacity="${highlighted ? "0.32" : "0.08"}"
          stroke-width="${highlighted ? "1.2" : "0.6"}"
        />
      `;
    })
    .join("");

  const nodeMarkup = projectedNodes
    .map((node) => {
      const fill = node.highlighted
        ? colorForCelltype(node.celltype, celltypes)
        : "#d9d1c8";
      return `
        <circle
          cx="${node.px.toFixed(2)}"
          cy="${node.py.toFixed(2)}"
          r="${node.highlighted ? "3.2" : "2.1"}"
          fill="${fill}"
          fill-opacity="${node.highlighted ? "0.9" : "0.35"}"
        >
          <title>${escapeHtml(node.celltype)}</title>
        </circle>
      `;
    })
    .join("");

  const legendMarkup = celltypes
    .map((celltype) => {
      const active = selected === "all" || selected === celltype;
      const count = payload.celltype_counts?.[celltype] ?? "";
      return `
        <span class="legend-pill ${active ? "legend-pill-active" : ""}">
          <span class="legend-dot" style="background:${colorForCelltype(celltype, celltypes)}"></span>
          ${escapeHtml(celltype)}${count ? ` (${escapeHtml(count)})` : ""}
        </span>
      `;
    })
    .join("");

  return `
    <div class="preview-block">
      <div class="preview-header">
        <div>
          <h3>Interactive Communication Network</h3>
          <div class="cell-note">Highlight a cell type to emphasize its nodes and communication edges in the sampled network.</div>
        </div>
        <div class="preview-meta">
          <span>${payload.sampled_node_count || 0} node(s) | ${payload.sampled_edge_count || 0} edge(s)</span>
          <a class="inline-link" href="${artifact.download_url}" target="_blank" rel="noreferrer">Download JSON</a>
        </div>
      </div>
      <div class="preview-toolbar">
        <label class="select-label">
          Highlight cell type
          <select id="networkHighlightFilter">
            <option value="all">All cell types</option>
            ${celltypes
              .map(
                (celltype) =>
                  `<option value="${escapeHtml(celltype)}" ${celltype === state.networkHighlight ? "selected" : ""}>${escapeHtml(celltype)}</option>`
              )
              .join("")}
          </select>
        </label>
      </div>
      <div class="network-shell">
        <svg class="network-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Interactive communication network">
          ${edgeMarkup}
          ${nodeMarkup}
        </svg>
      </div>
      <div class="legend-row">${legendMarkup}</div>
    </div>
  `;
}

function attachPreviewFilterEvents() {
  const geneInput = document.getElementById("geneFilterInput");
  if (geneInput) {
    geneInput.addEventListener("input", (event) => {
      state.geneFilter = event.target.value;
      renderRunDetail();
    });
  }

  const senderSelect = document.getElementById("communicationSenderFilter");
  if (senderSelect) {
    senderSelect.addEventListener("change", (event) => {
      state.communicationSender = event.target.value;
      renderRunDetail();
    });
  }

  const receiverSelect = document.getElementById("communicationReceiverFilter");
  if (receiverSelect) {
    receiverSelect.addEventListener("change", (event) => {
      state.communicationReceiver = event.target.value;
      renderRunDetail();
    });
  }

  const ligandSelect = document.getElementById("ligandPairFilter");
  if (ligandSelect) {
    ligandSelect.addEventListener("change", (event) => {
      state.ligandPairFilter = event.target.value;
      renderRunDetail();
    });
  }

  const networkSelect = document.getElementById("networkHighlightFilter");
  if (networkSelect) {
    networkSelect.addEventListener("change", (event) => {
      state.networkHighlight = event.target.value;
      renderRunDetail();
    });
  }

  const interpretabilityInput = document.getElementById("interpretabilityGeneFilterInput");
  if (interpretabilityInput) {
    interpretabilityInput.addEventListener("input", (event) => {
      state.interpretabilityGeneFilter = event.target.value;
      renderRunDetail();
    });
  }
}

function renderRunDetail() {
  const container = document.getElementById("runDetail");
  const run = currentRun();
  if (!run) {
    container.className = "detail-panel empty-state";
    container.textContent = "Start a mapping task to inspect mapped outputs, CSV previews, and communication filters.";
    return;
  }

  const resultArtifacts = run.artifacts.filter((artifact) =>
    [
      "result_h5ad",
      "log",
      "gene_pattern_table",
      "communication_table",
      "communication_network",
      "interpretability_table",
    ].includes(artifact.artifact_type)
  );
  const mappingImages = run.artifacts.filter((artifact) => artifact.artifact_type === "image");
  const geneImages = run.artifacts.filter((artifact) => artifact.artifact_type === "gene_pattern_image");
  const communicationImages = run.artifacts.filter(
    (artifact) => artifact.artifact_type === "communication_plot"
  );
  const interpretabilityImages = run.artifacts.filter(
    (artifact) => artifact.artifact_type === "interpretability_plot"
  );
  const geneTableArtifact = run.artifacts.find((artifact) => artifact.artifact_type === "gene_pattern_table");
  const communicationTableArtifact = run.artifacts.find(
    (artifact) => artifact.label === "Cell communication summary"
  );
  const ligandTableArtifact = run.artifacts.find(
    (artifact) => artifact.label === "Ligand receptor scores"
  );
  const communicationNetworkArtifact = run.artifacts.find(
    (artifact) => artifact.artifact_type === "communication_network"
  );
  const interpretabilityTableArtifact = run.artifacts.find(
    (artifact) => artifact.artifact_type === "interpretability_table"
  );

  primeCsvArtifacts([
    geneTableArtifact,
    communicationTableArtifact,
    ligandTableArtifact,
    interpretabilityTableArtifact,
  ]);
  primeJsonArtifacts([communicationNetworkArtifact]);

  container.className = "detail-panel";
  container.innerHTML = `
    <div class="detail-grid">
      <article class="mini-card">
        <div class="mini-card-title">Status</div>
        <div>${escapeHtml(run.status)}</div>
        <div class="cell-note">${escapeHtml(run.error_message || "Run finished successfully.")}</div>
      </article>
      <article class="mini-card">
        <div class="mini-card-title">Dataset</div>
        <div>${escapeHtml(run.dataset_name || "Unknown dataset")}</div>
        <div class="cell-note">${escapeHtml(formatDateTime(run.created_at))}</div>
      </article>
      <article class="mini-card">
        <div class="mini-card-title">Model</div>
        <div>${escapeHtml(run.model_name || "Unknown model")}</div>
        <div class="cell-note">${escapeHtml(run.command || "Command will appear after the run starts.")}</div>
      </article>
      <article class="mini-card">
        <div class="mini-card-title">Parameters</div>
        <div class="mono">${escapeHtml(JSON.stringify(run.parameters || {}, null, 2))}</div>
      </article>
    </div>

    <div class="subsection">
      <h3>Downloads</h3>
      <div class="cell-note">${artifactLinks(resultArtifacts) || "No downloadable outputs yet."}</div>
    </div>

    <div class="subsection">
      <h3>Mapped Preview</h3>
      <div class="image-grid compact-grid">${imageGallery(mappingImages, "No mapped preview images available yet.")}</div>
    </div>

    <div class="subsection">
      <h3>Mapped Gene Expression</h3>
      <div class="image-grid">${imageGallery(geneImages, "No mapped gene-expression images available yet.")}</div>
      ${renderGenePreview(geneTableArtifact)}
    </div>

    <div class="subsection">
      <h3>Cell Communication</h3>
      <div class="image-grid compact-grid">${imageGallery(communicationImages, "No communication plots available yet.")}</div>
      ${renderCommunicationNetworkInteractive(communicationNetworkArtifact)}
      ${renderCommunicationPreview(communicationTableArtifact)}
      ${renderLigandPreview(ligandTableArtifact)}
    </div>

    <div class="subsection">
      <h3>Model Interpretability</h3>
      <div class="image-grid compact-grid">${imageGallery(interpretabilityImages, "No interpretability plots are available for this run.")}</div>
      ${renderInterpretabilityPreview(interpretabilityTableArtifact)}
    </div>
  `;

  attachPreviewFilterEvents();
}

function scheduleRefresh() {
  if (state.refreshTimer) {
    clearTimeout(state.refreshTimer);
    state.refreshTimer = null;
  }
  if (state.runs.some((run) => ["queued", "running"].includes(run.status))) {
    state.refreshTimer = setTimeout(() => refreshAll(), 4000);
  }
}

async function refreshAll() {
  const [health, overview, datasets, models, runs, caseStudy] = await Promise.all([
    fetchJson("/api/health"),
    fetchJson("/api/overview"),
    fetchJson("/api/datasets"),
    fetchJson("/api/models"),
    fetchJson("/api/runs"),
    fetchJson("/api/case-studies/crc").catch(() => null),
  ]);

  state.health = health;
  state.overview = overview;
  state.datasets = datasets;
  state.models = models;
  state.runs = runs;
  state.caseStudy = caseStudy;

  if (!datasets.some((dataset) => dataset.id === state.selectedDatasetId)) {
    state.selectedDatasetId = datasets[0]?.id ?? null;
  }
  if (!models.some((model) => model.id === state.selectedModelId)) {
    state.selectedModelId = models[0]?.id ?? null;
  }
  if (!runs.some((run) => run.id === state.selectedRunId)) {
    state.selectedRunId = runs[0]?.id ?? null;
    resetRunFilters();
  }

  renderOverview();
  renderRuntime();
  renderHomeModels();
  renderRunSelectorOptions();
  renderModelSelectorOptions();
  renderModelChooser();
  renderDatasetTable();
  renderDatasetDetail();
  renderDatasetChooser();
  renderRunList();
  renderRunDetail();
  renderCaseStudy();
  scheduleRefresh();
}

async function handleUpload(event) {
  event.preventDefault();
  const status = document.getElementById("uploadStatus");
  status.textContent = "Uploading dataset...";
  try {
    const formData = new FormData(event.target);
    const dataset = await fetchJson("/api/uploads/datasets", {
      method: "POST",
      body: formData,
    });
    state.selectedDatasetId = dataset.id;
    status.textContent = "Upload completed.";
    event.target.reset();
    await refreshAll();
    setView("mapping");
  } catch (error) {
    status.textContent = `Upload failed: ${error.message}`;
  }
}

async function handleRun(event) {
  event.preventDefault();
  const status = document.getElementById("runStatus");
  status.textContent = "Submitting mapping task...";
  try {
    const formData = new FormData(event.target);
    const run = await fetchJson("/api/runs", {
      method: "POST",
      body: formData,
    });
    state.selectedRunId = run.id;
    resetRunFilters();
    status.textContent = `Run #${run.id} submitted.`;
    await refreshAll();
    setView("results");
  } catch (error) {
    status.textContent = `Run submission failed: ${error.message}`;
  }
}

async function handleReindex() {
  const button = document.getElementById("reindexBtn");
  button.disabled = true;
  button.textContent = "Reindexing...";
  try {
    await fetchJson("/api/admin/reindex", { method: "POST" });
    await refreshAll();
  } finally {
    button.disabled = false;
    button.textContent = "Reindex Database";
  }
}

function bindStaticEvents() {
  document.querySelectorAll(".nav-chip").forEach((button) => {
    button.addEventListener("click", () => setView(button.dataset.view));
  });
  document.querySelectorAll("[data-jump-view]").forEach((button) => {
    button.addEventListener("click", () => setView(button.dataset.jumpView));
  });

  document.getElementById("uploadForm").addEventListener("submit", handleUpload);
  document.getElementById("runForm").addEventListener("submit", handleRun);
  document.getElementById("reindexBtn").addEventListener("click", handleReindex);

  document.getElementById("datasetSearch").addEventListener("input", (event) => {
    state.datasetSearch = event.target.value;
    state.datasetPage = 1;
    renderDatasetTable();
  });
  document.getElementById("datasetSourceFilter").addEventListener("change", (event) => {
    state.datasetSourceFilter = event.target.value;
    state.datasetPage = 1;
    renderDatasetTable();
  });
  document.getElementById("runModelSelect").addEventListener("change", (event) => {
    state.selectedModelId = Number(event.target.value);
    renderModelChooser();
    renderHomeModels();
  });
  document.getElementById("mappingSearch").addEventListener("input", (event) => {
    state.mappingSearch = event.target.value;
    state.mappingPage = 1;
    renderDatasetChooser();
  });
}

bindStaticEvents();

refreshAll().catch((error) => {
  document.getElementById("dependencySummary").textContent = error.message;
});
