/* chemEdesk — Interactive Fritzing for Chemical Engineering (Drawflow + Plotly + FastAPI) */

const state = {
  editor: null,
  presets: [],
  activePresetId: null,
  species: [],
  speciesMap: {},
  selectedNodeId: null,
  simulation: null,
  sankeyUnit: "kg_h",
  lastGoalSeek: null,
};

const PLOTLY_LAYOUT_BASE = {
  paper_bgcolor: "rgba(7, 11, 20, 0)",
  plot_bgcolor: "#0b101b",
  font: { color: "#cbd5e1", family: "Inter, Segoe UI, sans-serif", size: 11 },
  margin: { l: 50, r: 44, t: 32, b: 40 },
  xaxis: { gridcolor: "#1e293b", zerolinecolor: "#334155" },
  yaxis: { gridcolor: "#1e293b", zerolinecolor: "#334155" },
  legend: { orientation: "h", y: 1.15, x: 0, font: { size: 10 } },
};

const UNIT_DEFS = {
  feed: {
    title: "Feed Stream",
    tag: "FEED",
    accent: "#38bdf8",
    inputs: 0,
    outputs: 1,
    inLabels: [],
    outLabels: ["Out"],
    defaultData: () => ({
      label: "Feed Stream",
      molar_flow_kmol_h: 50.0,
      T_C: 25.0,
      P_bar: 1.01325,
      composition: { H2O: 1.0 },
    }),
  },
  sink: {
    title: "Product Sink",
    tag: "SINK",
    accent: "#22c55e",
    inputs: 1,
    outputs: 0,
    inLabels: ["In"],
    outLabels: [],
    defaultData: () => ({ label: "Product Sink" }),
  },
  mixer: {
    title: "Stream Mixer",
    tag: "MIX",
    accent: "#818cf8",
    inputs: 2,
    outputs: 1,
    inLabels: ["In 1", "In 2"],
    outLabels: ["Mix"],
    defaultData: () => ({ label: "Stream Mixer" }),
  },
  splitter: {
    title: "Splitter / Purge",
    tag: "SPLIT",
    accent: "#a78bfa",
    inputs: 1,
    outputs: 2,
    inLabels: ["In"],
    outLabels: ["S1", "S2"],
    defaultData: () => ({ label: "Splitter", split_ratios: [0.9, 0.1] }),
  },
  heater: {
    title: "Heater / Pump",
    tag: "HTR",
    accent: "#fb923c",
    inputs: 1,
    outputs: 1,
    inLabels: ["In"],
    outLabels: ["Out"],
    defaultData: () => ({ label: "Heater / Cooler", T_out_C: 100.0, P_out_bar: 1.01325 }),
  },
  reactor: {
    title: "Conversion Reactor",
    tag: "RXN",
    accent: "#f43f5e",
    inputs: 1,
    outputs: 1,
    inLabels: ["Feed"],
    outLabels: ["Eff"],
    defaultData: () => ({
      label: "Conversion Reactor",
      stoichiometry: { CO: -1.0, H2: -2.0, CH3OH: 1.0 },
      key_reactant: "CO",
      conversion: 0.28,
      T_out_C: 250.0,
      P_out_bar: 50.0,
      delta_H_rxn_kJ_mol: -90.7,
    }),
  },
  flash: {
    title: "Flash Separator",
    tag: "VLE",
    accent: "#2dd4bf",
    inputs: 1,
    outputs: 2,
    inLabels: ["Feed"],
    outLabels: ["Vap", "Liq"],
    defaultData: () => ({ label: "Flash Drum", T_C: 35.0, P_bar: 50.0 }),
  },
  hx: {
    title: "Multiphase HX",
    tag: "HX",
    accent: "#f97316",
    inputs: 2,
    outputs: 2,
    inLabels: ["Hot In", "Cold In"],
    outLabels: ["Hot Out", "Cold Out"],
    defaultData: () => ({
      label: "Multiphase HX",
      length_m: 8.0,
      perimeter_m: 1.6,
      flow_mode: "counter_current",
      u_1phase_W_m2K: 650.0,
      u_2phase_W_m2K: 2600.0,
      fouling_R_m2K_W: 0.0002,
      single_phase_only: false,
    }),
  },
  mt_contactor: {
    title: "Mass Transfer Column",
    tag: "COL",
    accent: "#06b6d4",
    inputs: 2,
    outputs: 2,
    inLabels: ["Gas/Raf", "Solvent"],
    outLabels: ["Lean", "Rich"],
    defaultData: () => ({
      label: "Mass Transfer Column",
      mode: "absorption",
      solute: "CO2",
      height_m: 6.0,
      diameter_m: 0.9,
      k1a_s: 0.08,
      D_ax1_m2_s: 0.005,
      D_ax2_m2_s: 0.00015,
      m_eq: 0.0125,
      isotherm_type: "linear",
      alpha_nl: 0.0,
    }),
  },
};

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function unitSvg(type, size = 34) {
  const s = size;
  const stroke = (UNIT_DEFS[type] || UNIT_DEFS.feed).accent;
  switch (type) {
    case "feed":
      return `<svg width="${s}" height="${s}" viewBox="0 0 36 36" fill="none">
        <rect x="4" y="10" width="18" height="16" rx="4" stroke="${stroke}" stroke-width="2" fill="#0b101b"/>
        <path d="M22 18 H32 M28 14 L32 18 L28 22" stroke="${stroke}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>`;
    case "sink":
      return `<svg width="${s}" height="${s}" viewBox="0 0 36 36" fill="none">
        <path d="M4 18 H15 M11 14 L15 18 L11 22" stroke="${stroke}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M17 9 H30 L32 27 H15 Z" stroke="${stroke}" stroke-width="2" fill="#0b101b"/>
      </svg>`;
    case "mixer":
      return `<svg width="${s}" height="${s}" viewBox="0 0 36 36" fill="none">
        <circle cx="18" cy="18" r="11" stroke="${stroke}" stroke-width="2" fill="#0b101b"/>
        <path d="M12 13 L18 18 L12 23 M18 18 H26" stroke="${stroke}" stroke-width="2" stroke-linecap="round"/>
      </svg>`;
    case "splitter":
      return `<svg width="${s}" height="${s}" viewBox="0 0 36 36" fill="none">
        <circle cx="18" cy="18" r="11" stroke="${stroke}" stroke-width="2" fill="#0b101b"/>
        <path d="M10 18 H18 L24 12 M18 18 L24 24" stroke="${stroke}" stroke-width="2" stroke-linecap="round"/>
      </svg>`;
    case "heater":
      return `<svg width="${s}" height="${s}" viewBox="0 0 36 36" fill="none">
        <circle cx="18" cy="18" r="12" stroke="${stroke}" stroke-width="2" fill="#0b101b"/>
        <path d="M10 22 L14 14 L18 22 L22 14 L26 22" stroke="${stroke}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>`;
    case "reactor":
      return `<svg width="${s}" height="${s}" viewBox="0 0 36 36" fill="none">
        <rect x="9" y="5" width="18" height="26" rx="7" stroke="${stroke}" stroke-width="2" fill="#0b101b"/>
        <line x1="11" y1="14" x2="25" y2="14" stroke="${stroke}" stroke-width="1.5" stroke-dasharray="2 2"/>
        <line x1="11" y1="22" x2="25" y2="22" stroke="${stroke}" stroke-width="1.5" stroke-dasharray="2 2"/>
        <circle cx="18" cy="18" r="2.2" fill="${stroke}"/>
      </svg>`;
    case "flash":
      return `<svg width="${s}" height="${s}" viewBox="0 0 36 36" fill="none">
        <rect x="11" y="5" width="14" height="26" rx="6" stroke="${stroke}" stroke-width="2" fill="#0b101b"/>
        <path d="M12 20 Q18 17 24 20" stroke="#38bdf8" stroke-width="2"/>
        <line x1="13" y1="11" x2="23" y2="11" stroke="${stroke}" stroke-width="1.4" stroke-dasharray="2 2"/>
      </svg>`;
    case "hx":
      return `<svg width="${s}" height="${s}" viewBox="0 0 36 36" fill="none">
        <circle cx="18" cy="18" r="12" stroke="${stroke}" stroke-width="2" fill="#0b101b"/>
        <path d="M6 15 H13 L16 22 L20 12 L23 21 L29 15" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>`;
    case "mt_contactor":
      return `<svg width="${s}" height="${s}" viewBox="0 0 36 36" fill="none">
        <rect x="11" y="4" width="14" height="28" rx="4" stroke="${stroke}" stroke-width="2" fill="#0b101b"/>
        <path d="M12 11 L24 17 M24 11 L12 17 M12 19 L24 25 M24 19 L12 25" stroke="${stroke}" stroke-width="1.4"/>
      </svg>`;
    default:
      return "";
  }
}

function getNodeKpiText(nodeId, type) {
  if (!state.simulation || !state.simulation.nodes) return "";
  const n = state.simulation.nodes[String(nodeId)];
  if (!n) return "";
  if (type === "hx" && n.duty_kW !== undefined) {
    return `Q=${n.duty_kW.toFixed(1)} kW | Th=${n.T_hot_out_C.toFixed(1)}°C`;
  }
  if (type === "mt_contactor" && n.removal_pct !== undefined) {
    return `Rem=${n.removal_pct.toFixed(1)}% | NTU=${n.ntu_o1.toFixed(2)}`;
  }
  if (type === "reactor" && n.actual_conversion !== undefined) {
    return `Conv=${(n.actual_conversion * 100).toFixed(1)}% | Q=${n.duty_kW.toFixed(1)} kW`;
  }
  if (type === "flash" && n.vapor_fraction !== undefined) {
    return `β_vap=${(n.vapor_fraction * 100).toFixed(1)}% | ${n.T_C.toFixed(1)}°C`;
  }
  if (type === "heater" && n.duty_kW !== undefined) {
    return `Q=${n.duty_kW.toFixed(1)} kW | Tout=${n.T_out_C.toFixed(1)}°C`;
  }
  if (type === "feed" && n.molar_flow_kmol_h !== undefined) {
    return `${n.molar_flow_kmol_h.toFixed(1)} kmol/h | ${n.T_C.toFixed(0)}°C`;
  }
  if (type === "sink" && n.molar_flow_kmol_h !== undefined) {
    return `${n.molar_flow_kmol_h.toFixed(1)} kmol/h | ${n.phase || ""}`;
  }
  return "";
}

function renderNodeHTML(nodeId, type, data) {
  const def = UNIT_DEFS[type] || UNIT_DEFS.feed;
  const label = (data && data.label) || def.title;
  const kpiText = getNodeKpiText(nodeId, type);

  const inPortsHtml = def.inLabels.map((lbl) => `<span>${esc(lbl)}</span>`).join("");
  const outPortsHtml = def.outLabels.map((lbl) => `<span>${esc(lbl)}</span>`).join("");

  return `
    <div class="node-card" data-node-id="${esc(nodeId)}">
      <div class="node-banner" style="border-top: 3px solid ${def.accent}">
        <span>${esc(label)}</span>
        <span class="node-type-tag">${esc(def.tag)}</span>
      </div>
      <div class="node-body">
        <div class="node-ports-col">${inPortsHtml}</div>
        <div class="node-svg-wrap">${unitSvg(type, 34)}</div>
        <div class="node-ports-col right">${outPortsHtml}</div>
      </div>
      ${kpiText ? `<div class="node-kpi-foot">${esc(kpiText)}</div>` : ""}
    </div>
  `;
}

function hydrateAllNodes() {
  const exported = state.editor.export();
  const dataMap = (exported.drawflow && exported.drawflow.Home && exported.drawflow.Home.data) || {};
  Object.entries(dataMap).forEach(([nid, nodeObj]) => {
    const el = document.querySelector(`#node-${nid} .drawflow_content_node`);
    if (el) {
      const type = (nodeObj.name || nodeObj.class || "feed").toLowerCase();
      el.innerHTML = renderNodeHTML(nid, type, nodeObj.data || {});
    }
  });
  const hint = document.getElementById("canvas-empty-hint");
  if (hint) {
    hint.classList.toggle("hidden", Object.keys(dataMap).length > 0);
  }
}

function purgeAllPlots() {
  ["plot-hx-axial", "plot-hx-tq", "plot-mt-axial", "plot-mt-mccabe", "plot-sankey"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) {
      if (typeof Plotly !== "undefined") {
        Plotly.purge(el);
      }
      el.classList.remove("js-plotly-plot");
      el.innerHTML = "";
    }
  });
}

function clearStreamOverlays() {
  document.querySelectorAll(".stream-overlays-layer").forEach((el) => el.remove());
}

function resetSimulationOutputs() {
  state.simulation = null;
  state.lastGoalSeek = null;
  purgeAllPlots();
  clearStreamOverlays();

  const statusStrip = document.getElementById("run-status-strip");
  statusStrip.innerHTML = `<span class="status-chip status-idle">Ready — Click Run Simulation</span>`;

  const warnDock = document.getElementById("warnings-dock");
  warnDock.innerHTML = "";
  warnDock.classList.add("hidden");

  document.getElementById("summary-empty").classList.remove("hidden");
  document.getElementById("summary-body").classList.add("hidden");
  document.getElementById("summary-kpis").innerHTML = "";
  document.getElementById("stream-table-body").innerHTML = "";
  document.getElementById("stream-count-badge").textContent = "0 streams";

  const gsRes = document.getElementById("goalseek-result");
  if (gsRes) {
    gsRes.innerHTML = "";
    gsRes.classList.add("hidden");
  }
  const eqPlots = document.getElementById("equipment-plots-container");
  if (eqPlots) {
    eqPlots.innerHTML = "";
  }
  hydrateAllNodes();
}

function buildPalette() {
  const container = document.getElementById("palette-list");
  container.innerHTML = "";
  Object.entries(UNIT_DEFS).forEach(([type, def]) => {
    const item = document.createElement("div");
    item.className = "palette-item";
    item.draggable = true;
    item.dataset.unit = type;
    item.innerHTML = `
      ${unitSvg(type, 28)}
      <div class="palette-item-meta">
        <span class="palette-item-title">${esc(def.title)}</span>
        <span class="palette-item-sub">${def.inputs} in / ${def.outputs} out</span>
      </div>
    `;
    item.addEventListener("dragstart", (ev) => {
      ev.dataTransfer.setData("unit-type", type);
    });
    item.addEventListener("dblclick", () => {
      addUnitToCanvas(type, 340 + Math.random() * 80, 180 + Math.random() * 80);
    });
    container.appendChild(item);
  });
}

function addUnitToCanvas(type, clientX, clientY, fromDrop = false) {
  const def = UNIT_DEFS[type];
  if (!def) return;
  let x = clientX;
  let y = clientY;
  if (fromDrop) {
    const rect = state.editor.precanvas.getBoundingClientRect();
    x = (clientX - rect.x) / state.editor.zoom;
    y = (clientY - rect.y) / state.editor.zoom;
  }
  const data = def.defaultData();
  const nid = state.editor.addNode(type, def.inputs, def.outputs, x, y, type, data, "");
  hydrateAllNodes();
  state.editor.selectNode(nid);
}

function setupCanvasDragDrop() {
  const dfHost = document.getElementById("drawflow");
  dfHost.addEventListener("dragover", (ev) => ev.preventDefault());
  dfHost.addEventListener("drop", (ev) => {
    ev.preventDefault();
    const type = ev.dataTransfer.getData("unit-type");
    if (type) {
      addUnitToCanvas(type, ev.clientX, ev.clientY, true);
    }
  });
}

function loadPreset(presetId) {
  const preset = state.presets.find((p) => p.id === presetId);
  if (!preset) return;
  state.activePresetId = presetId;
  state.selectedNodeId = null;
  resetSimulationOutputs();
  state.editor.clear();
  state.editor.import(JSON.parse(JSON.stringify(preset.drawflow)));
  hydrateAllNodes();
  renderInspector(null);
}

function getNodeData(nid) {
  const node = state.editor.getNodeFromId(nid);
  return node ? node.data || {} : {};
}

function updateNodeData(nid, newData) {
  state.editor.updateNodeDataFromId(nid, newData);
  hydrateAllNodes();
}

function renderInspector(nid) {
  const emptyEl = document.getElementById("inspector-empty");
  const bodyEl = document.getElementById("inspector-body");
  if (!nid) {
    emptyEl.classList.remove("hidden");
    bodyEl.classList.add("hidden");
    return;
  }
  const node = state.editor.getNodeFromId(nid);
  if (!node) {
    emptyEl.classList.remove("hidden");
    bodyEl.classList.add("hidden");
    return;
  }

  emptyEl.classList.add("hidden");
  bodyEl.classList.remove("hidden");

  const type = (node.name || node.class || "feed").toLowerCase();
  const def = UNIT_DEFS[type] || UNIT_DEFS.feed;
  const data = node.data || {};

  document.getElementById("inspector-header").innerHTML = `
    <div style="display:flex;align-items:center;gap:8px;">
      ${unitSvg(type, 24)}
      <div>
        <div style="font-weight:700;font-size:13px;">${esc(data.label || def.title)}</div>
        <div style="font-size:10.5px;color:var(--text-muted);">Node #${esc(nid)} · ${esc(def.title)}</div>
      </div>
    </div>
    <span class="badge">${esc(def.tag)}</span>
  `;

  const formBox = document.getElementById("inspector-form-container");
  formBox.innerHTML = buildUnitFormHtml(nid, type, data);
  bindUnitFormEvents(nid, type, data);

  setupGoalSeekPanel(nid, type);
  renderEquipmentPlots(nid, type);
}

function formatNumericDisplay(val) {
  if (val === null || val === undefined || val === "") return "";
  const num = Number(val);
  if (!Number.isFinite(num)) return String(val);
  return String(Number(num.toPrecision(7)));
}

function fieldInput(key, label, val, typeAttr = "number", step = "any", full = false) {
  const disp = typeAttr === "number" ? formatNumericDisplay(val) : (val ?? "");
  const inputId = `field-${esc(state.selectedNodeId || "x")}-${esc(key)}`;
  return `
    <label class="${full ? "full" : ""}" for="${inputId}">
      <span>${esc(label)}</span>
      <input id="${inputId}" name="${esc(key)}" data-field="${esc(key)}" type="${esc(typeAttr)}" step="${esc(step)}" value="${esc(disp)}" />
    </label>
  `;
}

function fieldSelect(key, label, currentVal, options, full = false) {
  const selectId = `field-${esc(state.selectedNodeId || "x")}-${esc(key)}`;
  const opts = options
    .map(([v, t]) => `<option value="${esc(v)}" ${String(currentVal) === String(v) ? "selected" : ""}>${esc(t)}</option>`)
    .join("");
  return `
    <label class="${full ? "full" : ""}" for="${selectId}">
      <span>${esc(label)}</span>
      <select id="${selectId}" name="${esc(key)}" data-field="${esc(key)}">${opts}</select>
    </label>
  `;
}

function buildUnitFormHtml(nid, type, d) {
  let html = `<div class="card-title-row"><h3>Parameters</h3><span class="badge">Live Edit</span></div><div class="form-grid">`;
  html += fieldInput("label", "Block Label", d.label || "", "text", "", true);

  if (type === "feed") {
    html += fieldInput("molar_flow_kmol_h", "Molar Flow (kmol/h)", d.molar_flow_kmol_h ?? 50);
    html += fieldInput("T_C", "Temperature (°C)", d.T_C ?? 25);
    html += fieldInput("P_bar", "Pressure (bar)", d.P_bar ?? 1.01325);
    html += fieldInput("vapor_quality", "Vapor Quality (opt 0–1)", d.vapor_quality ?? "");
    html += `</div>`;
    const comp = d.composition || { H2O: 1.0 };
    const rows = Object.entries(comp)
      .map(
        ([sid, frac]) => `
        <div class="comp-item" data-sp="${esc(sid)}">
          <span>${esc(sid)} (${esc((state.speciesMap[sid] && state.speciesMap[sid].name) || sid)})</span>
          <input class="comp-frac-input" data-sp="${esc(sid)}" type="number" step="0.001" min="0" value="${esc(frac)}" />
          <button class="btn btn-icon comp-del-btn" data-sp="${esc(sid)}" type="button" title="Remove">×</button>
        </div>`
      )
      .join("");
    const spOpts = state.species.map((s) => `<option value="${esc(s.id)}">${esc(s.id)} — ${esc(s.name)}</option>`).join("");
    html += `
      <div class="comp-editor">
        <div class="card-title-row"><h3>Mole Composition</h3><button id="btn-norm-comp" class="btn" type="button" style="padding:2px 7px;font-size:10.5px;">Normalize</button></div>
        <div id="comp-rows">${rows}</div>
        <div class="comp-add-row">
          <select id="comp-add-select">${spOpts}</select>
          <button id="btn-add-species" class="btn btn-secondary" type="button">+ Add</button>
        </div>
      </div>
    `;
    return html;
  }

  if (type === "heater") {
    html += fieldInput("T_out_C", "Outlet Temp (°C)", d.T_out_C ?? 100);
    html += fieldInput("P_out_bar", "Outlet Pressure (bar)", d.P_out_bar ?? 1.01325);
  } else if (type === "flash") {
    html += fieldInput("T_C", "Flash Temp (°C)", d.T_C ?? 35);
    html += fieldInput("P_bar", "Flash Pressure (bar)", d.P_bar ?? 50);
  } else if (type === "splitter") {
    const r = d.split_ratios || [0.9, 0.1];
    html += fieldInput("split_0", "Split Ratio Port 1", r[0] ?? 0.9, "number", "0.01");
    html += fieldInput("split_1", "Split Ratio Port 2", r[1] ?? 0.1, "number", "0.01");
  } else if (type === "reactor") {
    html += fieldSelect(
      "key_reactant",
      "Key Reactant",
      d.key_reactant || "CO",
      state.species.map((s) => [s.id, `${s.id} (${s.name})`])
    );
    html += fieldInput("conversion", "Fractional Conversion (0–1)", d.conversion ?? 0.28, "number", "0.01");
    html += fieldInput("T_out_C", "Outlet Temp (°C)", d.T_out_C ?? 250);
    html += fieldInput("delta_H_rxn_kJ_mol", "ΔH_rxn (kJ/mol)", d.delta_H_rxn_kJ_mol ?? -90.7);
    html += fieldInput("stoich_json", "Stoichiometry JSON", JSON.stringify(d.stoichiometry || {}), "text", "", true);
  } else if (type === "hx") {
    html += fieldInput("length_m", "Tube Length L (m)", d.length_m ?? 8.0);
    html += fieldInput("perimeter_m", "Wetted Perimeter (m)", d.perimeter_m ?? 1.6);
    html += fieldSelect("flow_mode", "Flow Arrangement", d.flow_mode || "counter_current", [
      ["counter_current", "Counter-Current"],
      ["co_current", "Co-Current"],
    ]);
    html += fieldInput("u_1phase_W_m2K", "U 1-Phase (W/m²·K)", d.u_1phase_W_m2K ?? 650);
    html += fieldInput("u_2phase_W_m2K", "U 2-Phase (W/m²·K)", d.u_2phase_W_m2K ?? 2600);
    html += fieldInput("fouling_R_m2K_W", "Fouling R_f (m²·K/W)", d.fouling_R_m2K_W ?? 0.0002, "number", "0.0001");
  } else if (type === "mt_contactor") {
    html += fieldSelect("mode", "Contactor Mode", d.mode || "absorption", [
      ["absorption", "Gas-Liquid Absorption"],
      ["extraction", "Liquid-Liquid Extraction"],
    ]);
    html += fieldSelect(
      "solute",
      "Solute Species",
      d.solute || "CO2",
      state.species.map((s) => [s.id, `${s.id} (${s.name})`])
    );
    html += fieldInput("height_m", "Column Height H (m)", d.height_m ?? 6.0);
    html += fieldInput("diameter_m", "Column Diameter D (m)", d.diameter_m ?? 0.9);
    html += fieldInput("k1a_s", "Overall K1a (1/s)", d.k1a_s ?? 0.08);
    html += fieldInput("m_eq", "Equilibrium Slope m", d.m_eq ?? 0.0125);
    html += fieldSelect("isotherm_type", "Isotherm", d.isotherm_type || "linear", [
      ["linear", "Linear (C1* = m·C2)"],
      ["nonlinear_quadratic", "Convex Quadratic"],
      ["langmuir", "Langmuir Saturating"],
    ]);
    html += fieldInput("alpha_nl", "Nonlinear α", d.alpha_nl ?? 0.0);
    html += fieldInput("D_ax1_m2_s", "D_ax Phase 1 (m²/s)", d.D_ax1_m2_s ?? 0.0);
    html += fieldInput("D_ax2_m2_s", "D_ax Phase 2 (m²/s)", d.D_ax2_m2_s ?? 0.0);
  }
  html += `</div>`;
  return html;
}

function bindUnitFormEvents(nid, type, initialData) {
  const container = document.getElementById("inspector-form-container");
  const commit = () => {
    const data = { ...getNodeData(nid) };
    container.querySelectorAll("[data-field]").forEach((el) => {
      const k = el.dataset.field;
      const v = el.value;
      if (k === "split_0" || k === "split_1") {
        const cur = Array.isArray(data.split_ratios) ? [...data.split_ratios] : [0.9, 0.1];
        cur[k === "split_0" ? 0 : 1] = parseFloat(v) || 0;
        data.split_ratios = cur;
      } else if (k === "stoich_json") {
        try {
          data.stoichiometry = JSON.parse(v);
        } catch (_err) {
          // Ignore invalid JSON while user is typing
        }
      } else if (el.type === "number") {
        data[k] = v === "" ? null : parseFloat(v);
      } else {
        data[k] = v;
      }
    });
    updateNodeData(nid, data);
  };

  container.querySelectorAll("[data-field]").forEach((el) => {
    el.addEventListener("change", commit);
  });

  if (type === "feed") {
    container.querySelectorAll(".comp-frac-input").forEach((inp) => {
      inp.addEventListener("change", () => {
        const data = { ...getNodeData(nid) };
        const comp = { ...(data.composition || {}) };
        comp[inp.dataset.sp] = Math.max(0, parseFloat(inp.value) || 0);
        data.composition = comp;
        updateNodeData(nid, data);
      });
    });
    container.querySelectorAll(".comp-del-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const data = { ...getNodeData(nid) };
        const comp = { ...(data.composition || {}) };
        if (Object.keys(comp).length <= 1) return;
        delete comp[btn.dataset.sp];
        data.composition = comp;
        updateNodeData(nid, data);
        renderInspector(nid);
      });
    });
    const addBtn = document.getElementById("btn-add-species");
    if (addBtn) {
      addBtn.addEventListener("click", () => {
        const sid = document.getElementById("comp-add-select").value;
        const data = { ...getNodeData(nid) };
        const comp = { ...(data.composition || {}) };
        if (!(sid in comp)) comp[sid] = 0.05;
        data.composition = comp;
        updateNodeData(nid, data);
        renderInspector(nid);
      });
    }
    const normBtn = document.getElementById("btn-norm-comp");
    if (normBtn) {
      normBtn.addEventListener("click", () => {
        const data = { ...getNodeData(nid) };
        const comp = { ...(data.composition || {}) };
        const tot = Object.values(comp).reduce((a, b) => a + Math.max(0, b), 0);
        if (tot > 0) {
          Object.keys(comp).forEach((k) => {
            comp[k] = Number((Math.max(0, comp[k]) / tot).toFixed(4));
          });
          data.composition = comp;
          updateNodeData(nid, data);
          renderInspector(nid);
        }
      });
    }
  }
}

function setupGoalSeekPanel(nid, type) {
  const card = document.getElementById("goalseek-card");
  if (type !== "hx" && type !== "mt_contactor") {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");

  const varySel = document.getElementById("gs-vary-param");
  const metricSel = document.getElementById("gs-target-metric");
  const targetInp = document.getElementById("gs-target-value");

  if (type === "hx") {
    varySel.innerHTML = `
      <option value="length_m">Tube Length L (m)</option>
      <option value="m_dot_cold">Coolant Flow (kg/s)</option>
      <option value="area_m2">Surface Area (m²)</option>
    `;
    metricSel.innerHTML = `
      <option value="T_hot_out_C">Hot Outlet Temp (°C)</option>
      <option value="x_hot_out">Hot Outlet Vapor Quality x</option>
      <option value="T_cold_out_C">Cold Outlet Temp (°C)</option>
      <option value="duty_kW">Heat Duty (kW)</option>
    `;
    targetInp.value = "65";
  } else {
    varySel.innerHTML = `
      <option value="height_m">Column Height H (m)</option>
      <option value="solvent_flow">Solvent Flow S (m³/s)</option>
    `;
    metricSel.innerHTML = `
      <option value="removal_pct">Solute Removal (%)</option>
      <option value="C1_out">Outlet Conc C1 (mol/m³)</option>
    `;
    targetInp.value = "90";
  }

  const preset = state.presets.find((p) => p.id === state.activePresetId);
  if (preset && preset.recommended_goal_seek && String(preset.recommended_goal_seek.node_id) === String(nid)) {
    const rec = preset.recommended_goal_seek;
    varySel.value = rec.vary_param;
    metricSel.value = rec.target_metric;
    targetInp.value = String(rec.target_value);
  }
}

function renderEquipmentPlots(nid, type) {
  const container = document.getElementById("equipment-plots-container");
  container.innerHTML = "";
  if (!state.simulation || !state.simulation.nodes) {
    if (type === "hx" || type === "mt_contactor") {
      container.innerHTML = `<div class="empty-state" style="padding:14px;"><p class="empty-sub">Run Simulation to plot live axial profiles and thermodynamic curves.</p></div>`;
    }
    return;
  }

  const nodeRes = state.simulation.nodes[String(nid)];
  if (!nodeRes || nodeRes.skipped) return;

  if (type === "hx" && nodeRes.hx_detail) {
    const d = nodeRes.hx_detail;
    container.innerHTML = `
      <div class="inspector-card">
        <div class="card-title-row"><h3>Axial Temperature &amp; Quality</h3><span class="badge">ΔTmin=${d.min_approach_K.toFixed(1)} K</span></div>
        <div id="plot-hx-axial" class="plotly-box"></div>
      </div>
      <div class="inspector-card">
        <div class="card-title-row"><h3>T-Q Composite Pinch Curve</h3><span class="badge">Q=${d.duty_kW.toFixed(1)} kW</span></div>
        <div id="plot-hx-tq" class="plotly-box"></div>
      </div>
    `;
    const zoneColors = {
      "Superheated Vapor": "rgba(249, 115, 22, 0.11)",
      "Condensing (2-Phase)": "rgba(251, 191, 36, 0.13)",
      "Boiling (2-Phase)": "rgba(251, 191, 36, 0.13)",
      "Subcooled Liquid": "rgba(56, 189, 248, 0.10)",
    };
    const shapes = (d.zones_hot || []).map((z) => ({
      type: "rect",
      xref: "x",
      yref: "paper",
      x0: z.z_start,
      x1: z.z_end,
      y0: 0,
      y1: 1,
      fillcolor: zoneColors[z.label] || "rgba(148,163,184,0.06)",
      line: { width: 0 },
      layer: "below",
    }));

    Plotly.newPlot(
      "plot-hx-axial",
      [
        { x: d.z_m, y: d.T_hot_C, name: "T_hot (°C)", mode: "lines", line: { color: "#fb7185", width: 2.5 } },
        { x: d.z_m, y: d.T_cold_C, name: "T_cold (°C)", mode: "lines", line: { color: "#38bdf8", width: 2.5 } },
        {
          x: d.z_m,
          y: d.x_hot,
          name: "Quality x_hot",
          yaxis: "y2",
          mode: "lines",
          line: { color: "#fbbf24", width: 2, dash: "dot" },
        },
      ],
      {
        ...PLOTLY_LAYOUT_BASE,
        shapes,
        xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, title: "Axial Position z (m)" },
        yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: "Temp (°C)" },
        yaxis2: {
          title: "Vapor Quality x",
          overlaying: "y",
          side: "right",
          range: [-0.05, 1.08],
          showgrid: false,
          color: "#fbbf24",
        },
      },
      { displayModeBar: false, responsive: true }
    );

    const pinchIdx = d.z_m.reduce((best, zVal, i) => (Math.abs(zVal - d.pinch_z_m) < Math.abs(d.z_m[best] - d.pinch_z_m) ? i : best), 0);
    Plotly.newPlot(
      "plot-hx-tq",
      [
        { x: d.Q_cum_kW, y: d.T_hot_C, name: "Hot Stream", mode: "lines", line: { color: "#fb7185", width: 2.5 } },
        { x: d.Q_cum_kW, y: d.T_cold_C, name: "Cold Stream", mode: "lines", line: { color: "#38bdf8", width: 2.5 } },
        {
          x: [d.Q_cum_kW[pinchIdx], d.Q_cum_kW[pinchIdx]],
          y: [d.T_cold_C[pinchIdx], d.T_hot_C[pinchIdx]],
          name: `Pinch (${d.min_approach_K.toFixed(1)} K)`,
          mode: "lines+markers",
          line: { color: "#fbbf24", width: 2, dash: "dash" },
          marker: { size: 7, color: "#fbbf24" },
        },
      ],
      {
        ...PLOTLY_LAYOUT_BASE,
        xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, title: "Cumulative Duty Q (kW)" },
        yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: "Temperature (°C)" },
      },
      { displayModeBar: false, responsive: true }
    );
  } else if (type === "mt_contactor" && nodeRes.mt_detail) {
    const d = nodeRes.mt_detail;
    container.innerHTML = `
      <div class="inspector-card">
        <div class="card-title-row"><h3>Axial Concentration Profiles</h3><span class="badge">Rem=${d.removal_pct.toFixed(1)}%</span></div>
        <div id="plot-mt-axial" class="plotly-box"></div>
      </div>
      <div class="inspector-card">
        <div class="card-title-row"><h3>Operating vs. Equilibrium (McCabe-Thiele)</h3><span class="badge">A=${d.absorption_factor_A.toFixed(2)}</span></div>
        <div id="plot-mt-mccabe" class="plotly-box"></div>
      </div>
    `;

    Plotly.newPlot(
      "plot-mt-axial",
      [
        { x: d.z_m, y: d.C1_mol_m3, name: "C1 (Phase 1)", mode: "lines", line: { color: "#f97316", width: 2.5 } },
        { x: d.z_m, y: d.C2_mol_m3, name: "C2 (Solvent)", mode: "lines", line: { color: "#38bdf8", width: 2.5 } },
        { x: d.z_m, y: d.C1_star_mol_m3, name: "C1* (Eq)", mode: "lines", line: { color: "#34d399", width: 2, dash: "dash" } },
      ],
      {
        ...PLOTLY_LAYOUT_BASE,
        xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, title: "Column Height z (m)" },
        yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: "Solute Conc (mol/m³)" },
      },
      { displayModeBar: false, responsive: true }
    );

    const mt = d.mccabe_thiele;
    Plotly.newPlot(
      "plot-mt-mccabe",
      [
        { x: mt.eq_C2, y: mt.eq_C1, name: "Equilibrium C1*(C2)", mode: "lines", line: { color: "#34d399", width: 2.2 } },
        { x: mt.op_C2, y: mt.op_C1, name: "Operating Line", mode: "lines+markers", line: { color: "#f97316", width: 2.4 }, marker: { size: 6 } },
        { x: mt.staircase_C2, y: mt.staircase_C1, name: "Stages", mode: "lines", line: { color: "#a78bfa", width: 1.5, dash: "dot" } },
      ],
      {
        ...PLOTLY_LAYOUT_BASE,
        xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, title: "Solvent C2 (mol/m³)" },
        yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: "Raffinate / Gas C1 (mol/m³)" },
      },
      { displayModeBar: false, responsive: true }
    );
  }
}

function renderStreamOverlays() {
  clearStreamOverlays();
  if (!state.simulation || !state.simulation.stream_list) return;
  const dfInner = document.querySelector("#drawflow .drawflow");
  if (!dfInner) return;

  const layer = document.createElement("div");
  layer.className = "stream-overlays-layer";
  dfInner.appendChild(layer);

  state.simulation.stream_list.forEach((st) => {
    const sel = `svg.connection.node_out_node-${st.source_node}.node_in_node-${st.target_node}.${st.source_port}.${st.target_port} path.main-path`;
    const pathEl = dfInner.querySelector(sel);
    if (!pathEl) return;

    const totalLen = pathEl.getTotalLength();
    if (!totalLen) return;
    const pt = pathEl.getPointAtLength(totalLen * 0.5);

    const phaseCls = st.phase === "V" ? "phase-V" : st.phase === "2-Phase" ? "phase-2P" : "phase-L";
    const segs = Object.entries(st.mol_pct || {})
      .sort((a, b) => b[1] - a[1])
      .map(([sid, pct]) => {
        const col = (st.species_colors && st.species_colors[sid]) || "#64748b";
        return `<div class="ratio-seg" style="width:${pct.toFixed(2)}%;background:${col};"></div>`;
      })
      .join("");

    const tooltipLines = Object.entries(st.mol_pct || {})
      .sort((a, b) => b[1] - a[1])
      .map(([sid, mp]) => `${sid}: ${mp.toFixed(1)} mol% (${(st.wt_pct[sid] || 0).toFixed(1)} wt%)`)
      .join("\n");

    const pill = document.createElement("div");
    pill.className = "stream-pill";
    pill.dataset.edgeId = st.id;
    pill.style.left = `${pt.x}px`;
    pill.style.top = `${pt.y}px`;
    pill.title = `${st.id}\n${st.molar_flow_kmol_h.toFixed(2)} kmol/h | ${st.mass_flow_kg_h.toFixed(1)} kg/h\n${st.T_C.toFixed(1)} °C, ${st.P_bar.toFixed(2)} bar\n${tooltipLines}`;
    pill.innerHTML = `
      <div class="stream-pill-top">
        <span class="stream-pill-flow">${st.molar_flow_kmol_h.toFixed(1)} <small>kmol/h</small></span>
        <span class="stream-pill-temp">${st.T_C.toFixed(1)}°C</span>
        <span class="phase-badge ${phaseCls}">${esc(st.phase)}</span>
      </div>
      <div class="ratio-bar">${segs}</div>
    `;
    layer.appendChild(pill);
  });
}

function syncStreamOverlayPositions() {
  const dfInner = document.querySelector("#drawflow .drawflow");
  if (!dfInner || !state.simulation) return;
  document.querySelectorAll(".stream-pill").forEach((pill) => {
    const eid = pill.dataset.edgeId;
    const st = state.simulation.streams && state.simulation.streams[eid];
    if (!st) return;
    const sel = `svg.connection.node_out_node-${st.source_node}.node_in_node-${st.target_node}.${st.source_port}.${st.target_port} path.main-path`;
    const pathEl = dfInner.querySelector(sel);
    if (!pathEl) return;
    const len = pathEl.getTotalLength();
    if (!len) return;
    const pt = pathEl.getPointAtLength(len * 0.5);
    pill.style.left = `${pt.x}px`;
    pill.style.top = `${pt.y}px`;
  });
}

function renderSummaryTab() {
  if (!state.simulation) return;
  document.getElementById("summary-empty").classList.add("hidden");
  document.getElementById("summary-body").classList.remove("hidden");

  const ps = state.simulation.plant_summary;
  const kpiBox = document.getElementById("summary-kpis");
  kpiBox.innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Feed / Product</div>
      <div class="kpi-val">${ps.total_feed_kg_h.toFixed(1)} / ${ps.total_product_kg_h.toFixed(1)} kg/h</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Mass Balance Error</div>
      <div class="kpi-val ${ps.mass_balance_closed ? "ok" : ""}">${ps.mass_balance_rel_error.toExponential(2)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Net Thermal Duty</div>
      <div class="kpi-val">${ps.total_duty_kW.toFixed(2)} kW</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Recycle Solver</div>
      <div class="kpi-val ${ps.recycle_converged ? "ok" : ""}">${ps.has_recycle ? `${ps.recycle_iterations} iters (${ps.recycle_converged ? "Converged" : "Check"})` : "Open Flowsheet"}</div>
    </div>
  `;

  renderSankeyPlot();

  const streams = state.simulation.stream_list || [];
  document.getElementById("stream-count-badge").textContent = `${streams.length} streams`;
  const tbody = document.getElementById("stream-table-body");
  tbody.innerHTML = streams
    .map((st) => {
      const molStr = Object.entries(st.mol_pct)
        .sort((a, b) => b[1] - a[1])
        .map(([k, v]) => `${esc(k)}:${v.toFixed(1)}%`)
        .join(" ");
      const wtStr = Object.entries(st.wt_pct)
        .sort((a, b) => b[1] - a[1])
        .map(([k, v]) => `${esc(k)}:${v.toFixed(1)}%`)
        .join(" ");
      const phaseCls = st.phase === "V" ? "phase-V" : st.phase === "2-Phase" ? "phase-2P" : "phase-L";
      return `
        <tr>
          <td>${esc(st.source_node)}:${esc(st.source_port.replace("output_", "O"))} → ${esc(st.target_node)}:${esc(st.target_port.replace("input_", "I"))}</td>
          <td><span class="phase-badge ${phaseCls}">${esc(st.phase)}</span></td>
          <td>${st.T_C.toFixed(1)}</td>
          <td>${st.P_bar.toFixed(2)}</td>
          <td>${st.molar_flow_kmol_h.toFixed(2)}</td>
          <td>${st.mass_flow_kg_h.toFixed(1)}</td>
          <td>${molStr}</td>
          <td>${wtStr}</td>
        </tr>
      `;
    })
    .join("");
}

function renderSankeyPlot() {
  if (!state.simulation || !state.simulation.sankey) return;
  const sk = state.simulation.sankey;
  const useMol = state.sankeyUnit === "kmol_h";
  const values = sk.links.map((l) => (useMol ? l.value_kmol_h : l.value_kg_h));
  const unitLbl = useMol ? "kmol/h" : "kg/h";

  Plotly.newPlot(
    "plot-sankey",
    [
      {
        type: "sankey",
        orientation: "h",
        node: {
          pad: 14,
          thickness: 16,
          line: { color: "#0b101b", width: 1 },
          label: sk.node_labels,
          color: sk.node_colors,
        },
        link: {
          source: sk.links.map((l) => l.source),
          target: sk.links.map((l) => l.target),
          value: values,
          color: sk.links.map((l) => `${l.color}aa`),
          label: sk.links.map((l) => `${l.species}: ${(useMol ? l.value_kmol_h : l.value_kg_h).toFixed(2)} ${unitLbl}`),
        },
      },
    ],
    {
      paper_bgcolor: "rgba(7, 11, 20, 0)",
      font: { color: "#e2e8f0", size: 10.5 },
      margin: { l: 8, r: 8, t: 10, b: 10 },
    },
    { displayModeBar: false, responsive: true }
  );
}

function applySimulationResult(sim) {
  state.simulation = sim;
  hydrateAllNodes();
  renderStreamOverlays();

  const ps = sim.plant_summary;
  const strip = document.getElementById("run-status-strip");
  const mbClass = ps.mass_balance_closed ? "ok" : "err";
  const warnCount = (sim.warnings || []).length;
  strip.innerHTML = `
    <span class="status-chip ok">${esc(sim.device.toUpperCase())} · ${sim.solve_time_ms.toFixed(1)} ms</span>
    <span class="status-chip ${mbClass}">Mass Err: ${ps.mass_balance_rel_error.toExponential(1)}</span>
    ${ps.has_recycle ? `<span class="status-chip ${ps.recycle_converged ? "ok" : "warn"}">Wegstein: ${ps.recycle_iterations} it</span>` : ""}
    ${warnCount > 0 ? `<span class="status-chip warn">${warnCount} Warning${warnCount > 1 ? "s" : ""}</span>` : ""}
  `;

  const warnDock = document.getElementById("warnings-dock");
  if (warnCount > 0) {
    warnDock.classList.remove("hidden");
    warnDock.innerHTML = sim.warnings
      .map((w) => `<div class="warning-banner ${w.severity === "error" ? "error" : ""}"><strong>${esc(w.code)}</strong>: ${esc(w.message)}</div>`)
      .join("");
  } else {
    warnDock.innerHTML = "";
    warnDock.classList.add("hidden");
  }

  if (state.selectedNodeId) {
    renderInspector(state.selectedNodeId);
  }
  renderSummaryTab();
}

async function runSimulation() {
  const btn = document.getElementById("btn-simulate");
  btn.disabled = true;
  btn.textContent = "Solving…";
  try {
    const drawflow = state.editor.export();
    const res = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ drawflow }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Simulation failed");
    }
    applySimulationResult(data);
  } catch (err) {
    const warnDock = document.getElementById("warnings-dock");
    warnDock.classList.remove("hidden");
    warnDock.innerHTML = `<div class="warning-banner error"><strong>SIMULATION_ERROR</strong>: ${esc(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "▶ Run Simulation";
  }
}

async function runGoalSeek() {
  if (!state.selectedNodeId) return;
  const btn = document.getElementById("btn-goalseek");
  const resBox = document.getElementById("goalseek-result");
  btn.disabled = true;
  btn.textContent = "Optimizing wp.Tape()…";
  try {
    const payload = {
      drawflow: state.editor.export(),
      node_id: String(state.selectedNodeId),
      vary_param: document.getElementById("gs-vary-param").value,
      target_metric: document.getElementById("gs-target-metric").value,
      target_value: parseFloat(document.getElementById("gs-target-value").value),
    };
    const res = await fetch("/api/goal-seek", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Goal-Seek failed");
    }
    const gs = data.goal_seek;
    state.lastGoalSeek = gs;

    // Import updated flowsheet while keeping selected node
    const keepId = state.selectedNodeId;
    state.editor.clear();
    state.editor.import(data.updated_drawflow);
    state.selectedNodeId = keepId;
    applySimulationResult(data.simulation);

    resBox.classList.remove("hidden", "failed");
    if (!gs.converged) resBox.classList.add("failed");
    resBox.innerHTML = `
      <div><strong>${gs.converged ? "Converged" : "Bounded"}</strong> in ${gs.iterations} Warp Tape iters</div>
      <div>${esc(gs.vary_param)}: ${gs.initial_param_value.toFixed(4)} → <strong>${gs.optimal_param_value.toFixed(4)}</strong></div>
      <div>${esc(gs.target_metric)}: achieved <strong>${gs.achieved_value.toFixed(3)}</strong> (target ${gs.target_value}, err ${(gs.rel_error * 100).toFixed(3)}%)</div>
    `;
  } catch (err) {
    resBox.classList.remove("hidden");
    resBox.classList.add("failed");
    resBox.textContent = `Goal-Seek error: ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "⚡ Run Warp Goal-Seek";
  }
}

function setupTabs() {
  const btns = [
    ["tab-btn-inspector", "tab-inspector"],
    ["tab-btn-summary", "tab-summary"],
  ];
  btns.forEach(([bId, pId]) => {
    document.getElementById(bId).addEventListener("click", () => {
      btns.forEach(([ob, op]) => {
        const active = ob === bId;
        document.getElementById(ob).classList.toggle("active", active);
        document.getElementById(ob).setAttribute("aria-selected", active ? "true" : "false");
        document.getElementById(op).classList.toggle("active", active);
      });
      if (pId === "tab-summary" && state.simulation) {
        renderSankeyPlot();
      }
    });
  });
}

async function initApp() {
  const dfEl = document.getElementById("drawflow");
  state.editor = new Drawflow(dfEl);
  state.editor.reroute = true;
  state.editor.start();

  state.editor.on("nodeSelected", (id) => {
    state.selectedNodeId = String(id);
    renderInspector(state.selectedNodeId);
  });
  state.editor.on("nodeUnselected", () => {
    state.selectedNodeId = null;
    renderInspector(null);
  });
  state.editor.on("nodeMoved", () => {
    requestAnimationFrame(syncStreamOverlayPositions);
  });
  state.editor.on("connectionCreated", () => {
    clearStreamOverlays();
  });
  state.editor.on("connectionRemoved", () => {
    clearStreamOverlays();
  });
  state.editor.on("nodeRemoved", () => {
    clearStreamOverlays();
    hydrateAllNodes();
  });

  setupTabs();
  setupCanvasDragDrop();

  document.getElementById("btn-simulate").addEventListener("click", runSimulation);
  document.getElementById("btn-goalseek").addEventListener("click", runGoalSeek);
  document.getElementById("btn-load-preset").addEventListener("click", () => {
    const pid = document.getElementById("preset-select").value;
    if (pid) loadPreset(pid);
  });
  document.getElementById("preset-select").addEventListener("change", (ev) => {
    if (ev.target.value) loadPreset(ev.target.value);
  });
  document.getElementById("btn-zoom-in").addEventListener("click", () => state.editor.zoom_in());
  document.getElementById("btn-zoom-out").addEventListener("click", () => state.editor.zoom_out());
  document.getElementById("btn-fit").addEventListener("click", () => state.editor.zoom_reset());
  document.getElementById("btn-clear").addEventListener("click", () => {
    state.selectedNodeId = null;
    state.editor.clear();
    resetSimulationOutputs();
    renderInspector(null);
  });

  document.getElementById("sankey-unit-mass").addEventListener("click", () => {
    state.sankeyUnit = "kg_h";
    document.getElementById("sankey-unit-mass").classList.add("active");
    document.getElementById("sankey-unit-mol").classList.remove("active");
    renderSankeyPlot();
  });
  document.getElementById("sankey-unit-mol").addEventListener("click", () => {
    state.sankeyUnit = "kmol_h";
    document.getElementById("sankey-unit-mol").classList.add("active");
    document.getElementById("sankey-unit-mass").classList.remove("active");
    renderSankeyPlot();
  });

  // Fetch health + 13 species metadata
  const healthRes = await fetch("/api/health");
  const health = await healthRes.json();
  state.species = health.species || [];
  state.speciesMap = Object.fromEntries(state.species.map((s) => [s.id, s]));

  const devBadge = document.getElementById("device-badge");
  devBadge.textContent = `Warp ${health.warp_version} · ${health.device.toUpperCase()}`;

  const spLeg = document.getElementById("species-legend");
  spLeg.innerHTML = state.species
    .map((s) => `<span class="species-chip"><span class="species-swatch" style="background:${s.color}"></span>${esc(s.id)}</span>`)
    .join("");

  buildPalette();

  // Fetch starter plant presets and load the first plant VISUALLY ONLY (zero fake results!)
  const preRes = await fetch("/api/presets");
  const preData = await preRes.json();
  state.presets = preData.presets || [];
  const sel = document.getElementById("preset-select");
  sel.innerHTML = state.presets.map((p) => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join("");
  if (state.presets.length > 0) {
    loadPreset(state.presets[0].id);
  }
}

document.addEventListener("DOMContentLoaded", initApp);
