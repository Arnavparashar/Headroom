"use strict";

// All calculation happens in the API. This file only collects inputs, calls
// it, and renders what comes back. Data is inserted as text nodes only.

const GIB = 2 ** 30;
const GB = 1e9;
const PRESETS = [[4096, "4K"], [8192, "8K"], [32768, "32K"], [131072, "128K"]];
const SORTS = [
  ["", "Default order"], ["name", "GPU"], ["memory", "Memory"], ["needed", "GPUs needed"],
  ["usage", "Per-GPU usage"], ["context", "Max context"], ["speed", "Decode ceiling"],
];
const BADGES = { exact: "exact", approximate: "approximate", upper_bound: "upper bound" };

const $ = (id) => document.getElementById(id);

const app = {
  models: [], gpus: [], formats: null,
  detail: null,        // record of the selected model
  result: null,        // last estimate response
  unit: "gib",
  sort: "", ascending: true,
  formatChosen: false, // false: follow each model's published format
  modelRequest: 0, estimateRequest: 0, timer: null,
};

// ------------------------------------------------------------ small helpers

function el(tag, attributes, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes || {})) {
    if (value !== null && value !== undefined && value !== false) node.setAttribute(name, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

const whole = (n) => n.toLocaleString("en-US");

function decimal(n) {
  const size = Math.abs(n);
  if (size >= 1000) return n.toLocaleString("en-US", { maximumFractionDigits: 1 });
  if (size >= 1) return n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (size === 0) return "none";
  return n.toPrecision(3);  // never round a small value down to 0
}

const unitName = () => (app.unit === "gb" ? "GB" : "GiB");
const fromBytes = (bytes) => bytes / (app.unit === "gb" ? GB : GIB);
const fromGib = (gib) => (app.unit === "gb" ? (gib * GIB) / GB : gib);
const size = (gib) => decimal(fromGib(gib));

function badge(exactness) {
  const kind = BADGES[exactness] ? exactness : "unavailable";
  return el("span", { class: `badge ${kind}` }, BADGES[kind] || "unavailable");
}

function link(url, label) {
  if (!url || !url.startsWith("https://")) return null;
  return el("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, label);
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    throw new Error(`Could not reach the server (${error.message}). Is it still running?`);
  }
  const body = await response.json().catch(() => null);
  if (response.ok && body) return body;
  const detail = body && body.detail;
  if (Array.isArray(detail)) {
    throw new Error(detail.map((d) => `${d.loc.filter((p) => p !== "body").join(".")}: ${d.msg}`).join("; "));
  }
  throw new Error(detail || `The server answered ${response.status}.`);
}

function showNotice(id, text) {
  $(id).textContent = text || "";
  $(id).hidden = !text;
}

// ------------------------------------------------------------ setting up

async function start() {
  try {
    const [models, gpus, formats] = await Promise.all([
      request("/api/models?include_unsupported=true"),
      request("/api/gpus"),
      request("/api/formats"),
    ]);
    app.models = models.models;
    app.gpus = gpus.gpus;
    app.formats = formats;
  } catch (error) {
    showNotice("fatal", error.message);
    return;
  }
  fillControls();
  const problems = applyUrl();
  showNotice("link-problems", problems.join(" "));
  listen();
  await loadModel();
}

function fillControls() {
  fillModels("", null);

  $("fmt").append(el("option", { value: "" }, "Choose a format…"));
  for (const f of app.formats.formats) {
    $("fmt").append(el("option", { value: f.id }, f.label));
  }
  for (const bits of app.formats.kv_bits) {
    $("kv").append(el("option", { value: bits }, `${bits}-bit`));
  }
  $("kv").value = app.formats.default_kv_bits;

  $("gpu").append(el("option", { value: "" }, "All GPUs"));
  const groups = new Map();
  for (const gpu of app.gpus) {
    if (!groups.has(gpu.vendor)) groups.set(gpu.vendor, el("optgroup", { label: gpu.vendor }));
    groups.get(gpu.vendor).append(el("option", { value: gpu.id }, `${gpu.name} (${gpu.memory_gib} GiB)`));
  }
  $("gpu").append(...groups.values());

  for (const [value, label] of SORTS) $("sort").append(el("option", { value }, label));

  $("fmt-embed").textContent = app.formats.embedding_note;
  $("embedding-note").textContent = app.formats.embedding_note;
  for (const f of app.formats.formats) {
    $("format-table").append(el("tr", null,
      el("td", null, f.label), el("td", null, String(Math.round(f.bpw * 10000) / 10000)),
      el("td", null, badge(f.exactness))));
  }
}

function fillModels(query, selected) {
  const needle = query.trim().toLowerCase();
  const matches = app.models.filter((m) =>
    m.repo_id === selected ||
    m.repo_id.toLowerCase().includes(needle) ||
    (m.model_type || "").toLowerCase().includes(needle));
  const option = (m) => el("option", { value: m.repo_id },
    m.supported ? m.repo_id : `${m.repo_id} (unsupported: ${m.status})`);
  $("model").replaceChildren(
    el("option", { value: "" }, matches.length ? "Choose a model…" : "No model matches"),
    ...matches.filter((m) => m.supported).map(option),
    ...matches.filter((m) => !m.supported).map(option));
  $("model").value = selected || "";
}

// Read the query string into the controls. Returns what could not be applied;
// an unknown value is reported, never silently swapped for another.
function applyUrl() {
  const params = new URLSearchParams(location.search);
  const problems = [];
  const choose = (id, value, what) => {
    $(id).value = value;
    if ($(id).value !== value) {
      $(id).value = "";
      problems.push(`The link asked for ${what} "${value}", which is not available.`);
      return false;
    }
    return true;
  };

  // A first visit selects no model.
  if (params.has("model")) choose("model", params.get("model"), "model");

  $("ctx").value = params.has("ctx") ? params.get("ctx") : "4096";
  $("batch").value = params.get("batch") || "";
  $("overhead").value = params.get("overhead") || "";
  $("uf").value = params.get("uf") || "";
  if (params.has("fmt")) {
    app.formatChosen = true;
    choose("fmt", params.get("fmt"), "weight format");
  }
  if (params.has("kv")) choose("kv", params.get("kv"), "KV bits");
  if (params.has("gpu")) choose("gpu", params.get("gpu"), "GPU");
  if ($("uf").value && !$("gpu").value) {
    $("uf").value = "";
    problems.push("The link has a usable fraction but no GPU, so it was not applied.");
  }
  if (params.has("mtp")) {
    const mtp = params.get("mtp");
    if (mtp === "0" || mtp === "1") $("mtp").checked = mtp === "1";
    else problems.push(`The link's MTP setting "${mtp}" is not 0 or 1.`);
  }
  if (params.has("unit")) {
    const unit = params.get("unit");
    if (unit === "gb" || unit === "gib") app.unit = unit;
    else problems.push(`The link asked for unit "${unit}", which is not gb or gib.`);
  }
  return problems;
}

function writeUrl() {
  const params = new URLSearchParams();
  const put = (name, value) => { if (value !== "") params.set(name, value); };
  put("model", $("model").value);
  put("ctx", $("ctx").value.trim());
  put("batch", $("batch").value.trim());
  put("fmt", $("fmt").value);
  put("kv", $("kv").value);
  put("overhead", $("overhead").value.trim());
  put("gpu", $("gpu").value);
  put("uf", $("uf").value.trim());
  if (!$("mtp-field").hidden) params.set("mtp", $("mtp").checked ? "1" : "0");
  params.set("unit", app.unit);
  history.replaceState(null, "", `${location.pathname}?${params}`);
}

function listen() {
  $("inputs").addEventListener("submit", (event) => event.preventDefault());
  $("model-search").addEventListener("input", (event) => fillModels(event.target.value, $("model").value));
  $("model").addEventListener("change", loadModel);
  for (const id of ["ctx", "batch", "overhead", "uf"]) {
    $(id).addEventListener("input", () => changed(300));
  }
  for (const id of ["kv", "mtp"]) $(id).addEventListener("change", () => changed(0));
  $("gpu").addEventListener("change", () => { describeFraction(); changed(0); });
  $("fmt").addEventListener("change", () => {
    app.formatChosen = true;
    describeFormat();
    changed(0);
  });
  for (const button of document.querySelectorAll("[data-unit]")) {
    button.addEventListener("click", () => {
      app.unit = button.dataset.unit;
      writeUrl();
      render();
    });
  }
  $("sort").addEventListener("change", () => sortBy($("sort").value, true));
  $("sort-dir").addEventListener("click", () => sortBy(app.sort, !app.ascending));
}

function changed(delay) {
  markPresets();
  writeUrl();
  clearTimeout(app.timer);
  app.timer = setTimeout(estimate, delay);
}

// ------------------------------------------------------------ the model

async function loadModel() {
  const ticket = ++app.modelRequest;
  const repo = $("model").value;
  app.detail = null;
  if (repo) {
    try {
      const detail = await request(`/api/models/${repo.split("/").map(encodeURIComponent).join("/")}`);
      if (ticket !== app.modelRequest) return;
      app.detail = detail;
    } catch (error) {
      if (ticket !== app.modelRequest) return;
      showNotice("fatal", error.message);
    }
  }
  if (app.detail && !app.formatChosen) $("fmt").value = app.detail.native_format || "";
  const model = app.detail;
  $("mtp-field").hidden = !(model && model.num_nextn_predict_layers > 0);
  renderModel();
  renderPresets();
  describeFormat();
  describeFraction();
  changed(0);
}

function attentionSummary(model) {
  if (!model.attention_layers) return `unavailable: ${model.status_reason || "not in the record"}`;
  const groups = new Map();
  for (const layer of model.attention_layers) {
    let name = {
      full: "full", sliding: "sliding window", chunked: "chunked", mla: "MLA",
      linear_or_recurrent: "linear or recurrent",
    }[layer.type] || "unknown";
    if (layer.window_size) name += ` (${whole(layer.window_size)})`;
    if (layer.chunk_size) name += ` (${whole(layer.chunk_size)})`;
    if (layer.reason) name += ` (${layer.reason})`;
    groups.set(name, (groups.get(name) || 0) + 1);
  }
  let text = [...groups].map(([name, count]) => `${count} × ${name}`).join(" + ");
  if (model.mla && model.mla.index_head_dim) text += ", with a sparse-attention indexer";
  return text;
}

function renderModel() {
  const panel = $("model-panel");
  const model = app.detail;
  if (!model) {
    panel.replaceChildren(el("p", { class: "hint" }, "Choose a model to see its details."));
    return;
  }
  const list = el("dl");
  const row = (term, ...value) => list.append(el("dt", null, term), el("dd", null, ...value));
  const missing = (reason) => el("span", { class: "reason" }, `unavailable: ${reason || "not stated"}`);
  const params = (n) => `${whole(n)} (${decimal(n / 1e9)}B)`;

  row("Status", model.status === "ok" ? "supported"
    : el("span", { class: "reason" }, `unsupported (${model.status}): ${model.status_reason}`));
  row("Total parameters", model.param_count && model.param_count_reliable !== false
    && (model.param_count_reliable || model.status !== "ok")
    ? params(model.param_count) : missing(model.param_count_reason));
  row("Active parameters", model.active_params
    ? el("span", null, params(model.active_params), " ",
      model.active_params_estimated ? badge("approximate") : null)
    : missing(model.active_params_reason));
  row("Context window", model.max_position_embeddings
    ? `${whole(model.max_position_embeddings)} tokens` : missing(model.status_reason));
  row("Attention", attentionSummary(model));
  row("Published format", model.native_format || missing("not determined from the record"));

  const limits = model.context_limits;
  const limit = (entry) => (entry
    ? el("span", null, `${whole(entry.tokens)} `,
      entry.method ? `with ${entry.method} ` : null, link(entry.source_url, "source"))
    : el("span", { class: "reason" }, "not stated"));
  const label = limits.native ? limits.native.label : "native limit";
  row(label[0].toUpperCase() + label.slice(1), limit(limits.native));
  row("Default limit", limit(limits.default));
  row("Extended limit", limit(limits.extended));

  const note = limits.native && limits.native.label !== "native limit"
    && limits.extended && limits.default
    && limits.extended.tokens === limits.default.tokens
    ? el("p", { class: "hint" }, `The ${label} is the original length. This model's config `
      + `already applies rope scaling up to ${whole(limits.default.tokens)}, so nothing needs switching on.`)
    : null;
  const page = link(model.sources.model_page, "Model page");
  panel.replaceChildren(list, ...[note, page && el("p", { class: "hint" }, page)].filter(Boolean));
}

function renderPresets() {
  const limits = app.detail && app.detail.context_limits;
  const fallback = limits && limits.default ? limits.default.tokens : null;
  const button = (tokens, label) => {
    const over = fallback !== null && tokens > fallback;
    const node = el("button", {
      type: "button", "data-tokens": tokens, class: over ? "over" : null,
      title: over ? "Above the model's default limit" : null,
    }, over ? `⚠ ${label}` : label);
    node.addEventListener("click", () => { $("ctx").value = String(tokens); changed(0); });
    return node;
  };
  const buttons = PRESETS.map(([tokens, label]) => button(tokens, label));
  buttons.push(fallback !== null
    ? button(fallback, `max (${whole(fallback)})`)
    : el("button", {
      type: "button", disabled: "disabled",
      title: app.detail ? "The model states no maximum" : "Choose a model first",
    }, "max"));
  $("presets").replaceChildren(...buttons);

  let note = "";
  if (fallback !== null && PRESETS.some(([tokens]) => tokens > fallback)) {
    const extended = limits.extended;
    note = `Presets marked ⚠ are above the default limit of ${whole(fallback)}. `;
    note += extended && extended.tokens > fallback
      ? `They need ${extended.method}, which reaches ${whole(extended.tokens)}.`
      : "No extended limit is stated.";
  } else if (app.detail && fallback === null) {
    note = "This model states no maximum context, so there is no max preset.";
  }
  $("preset-note").textContent = note;
  markPresets();
}

function markPresets() {
  const current = $("ctx").value.replace(/[,_\s]/g, "");
  for (const button of $("presets").querySelectorAll("[data-tokens]")) {
    button.setAttribute("aria-pressed", String(button.dataset.tokens === current));
  }
}

function describeFormat() {
  const model = app.detail;
  // A native-only format is offered only for checkpoints published in it.
  for (const f of app.formats.formats) {
    if (!f.native_only) continue;
    const option = [...$("fmt").options].find((o) => o.value === f.id);
    option.disabled = !model || model.native_format !== f.id;
  }
  let note = "";
  if (model && model.native_format) {
    note = $("fmt").value === model.native_format
      ? "This is the checkpoint's published format."
      : `Published format: ${model.native_format}.`;
  } else if (model) {
    note = model.quant_method
      ? `This checkpoint is quantized with ${model.quant_method}; its native layout is not determined here.`
      : "The checkpoint's format is not determined from the record.";
  }
  $("fmt-note").textContent = note;
}

function describeFraction() {
  const gpu = app.gpus.find((g) => g.id === $("gpu").value);
  $("uf").disabled = !gpu;
  if (!gpu) $("uf").value = "";
  let placeholder = "pick a GPU first";
  let note = "Each GPU uses its own default. Pick a GPU to override it.";
  if (gpu && gpu.usable_fraction === null) {
    placeholder = "no default";
    note = "This GPU has no confirmed default, so the fit is unavailable until you set one.";
  } else if (gpu) {
    placeholder = `default ${gpu.usable_fraction}`;
    note = `Default for this GPU: ${gpu.usable_fraction}. Blank uses it.`;
  }
  $("uf").placeholder = placeholder;
  $("uf-note").textContent = note;
}

// ------------------------------------------------------------ the estimate

// The request body, or a list of what is wrong with the inputs.
function readInputs() {
  const problems = [];
  const body = {};
  if ($("model").value) body.model_id = $("model").value;
  else problems.push("Choose a model.");

  const number = (id, key, label, valid, rule, required) => {
    const text = $(id).value.replace(/[,_\s]/g, "");
    if (text === "") {
      if (required) problems.push(`${label} is required.`);
      return;
    }
    const value = Number(text);
    if (Number.isFinite(value) && valid(value)) body[key] = value;
    else problems.push(`${label} must be ${rule}.`);
  };
  const count = (n) => Number.isInteger(n) && n >= 1;
  number("ctx", "context_tokens", "Context length", count, "a whole number, 1 or more", true);
  number("batch", "batch", "Batch size", count, "a whole number, 1 or more");
  number("overhead", "overhead_gib_per_gpu", "Overhead", (n) => n >= 0, "0 or more");
  number("uf", "usable_fraction", "Usable fraction", (n) => n > 0 && n <= 1, "above 0 and at most 1");

  if ($("fmt").value) body.weight_format = $("fmt").value;
  else {
    const model = app.detail;
    if (model && model.status !== "ok") {
      problems.push(`This model is unsupported (${model.status}): ${model.status_reason}.`);
    }
    problems.push("Choose a weight format.");
  }
  if ($("kv").value) body.kv_bits = Number($("kv").value);
  else problems.push("Choose the KV-cache bits.");
  if ($("gpu").value) body.gpu_id = $("gpu").value;
  if (!$("mtp-field").hidden) body.include_mtp = $("mtp").checked;
  return { body, problems };
}

async function estimate() {
  const ticket = ++app.estimateRequest;
  const { body, problems } = readInputs();
  // Nothing chosen yet is not an error.
  let error = $("model").value ? problems.join(" ") : "";
  let result = null;
  if ($("model").value && !error) {
    try {
      result = await request("/api/estimate", {
        method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
      });
    } catch (failure) {
      error = failure.message;
    }
    if (ticket !== app.estimateRequest) return;
  }
  app.result = result;  // cleared on error, so no stale numbers remain
  showNotice("results-error", error && `No results. ${error}`);
  render();
}

function render() {
  for (const button of document.querySelectorAll("[data-unit]")) {
    button.setAttribute("aria-pressed", String(button.dataset.unit === app.unit));
  }
  renderTotals();
  renderTable();
  showNotice("context-warning", app.result && app.result.context.warning);
}

function renderTotals() {
  const result = app.result;
  const box = (title, figure, extra) => el("div", { class: "total" },
    el("h3", null, title),
    figure.bytes === null
      ? el("p", { class: "reason" }, `Unavailable: ${figure.reason}`)
      : el("p", { class: "number" },
        figure.bytes === 0 ? "none counted (see warnings)" : `${decimal(fromBytes(figure.bytes))} ${unitName()}`),
    badge(figure.exactness),
    extra);

  if (!result) {
    $("totals").replaceChildren(...($("model").value ? []
      : [el("p", { class: "hint" }, "Choose a model to see results.")]));
    $("warnings").replaceChildren();
    $("warnings-title").hidden = true;
    return;
  }
  const names = {
    attention: "attention", mla_latent: "latent cache",
    indexer_keys: "indexer keys", indexer_scales: "indexer scales",
  };
  const parts = result.kv.parts.length > 1
    ? el("p", { class: "hint" }, result.kv.parts
      .map((p) => `${names[p.name] || p.name} ${decimal(fromBytes(p.bytes))} ${unitName()}`).join(", "))
    : null;
  $("totals").replaceChildren(
    box("Weights", result.weights),
    box("KV cache", result.kv, parts),
    box("Total (without overhead)", result.total));

  const warnings = new Set([...result.warnings, ...result.weights.warnings, ...result.kv.warnings]);
  for (const row of result.fit) {
    for (const text of [...row.warnings, ...row.decode_ceiling.warnings]) warnings.add(text);
  }
  $("warnings").replaceChildren(...[...warnings].map((text) => el("li", null, text)));
  $("warnings-title").hidden = warnings.size === 0;
}

// ------------------------------------------------------------ the GPU table

const COLUMNS = [
  ["name", "GPU"], ["memory", "Memory"], ["needed", "GPUs needed"], ["usage", "Per-GPU usage"],
  ["context", "Max context at that count"], ["speed", "Decode ceiling (tokens/s)"],
];

// The entry the usage bar shows: the chosen count, else the largest valid one.
function shownUsage(row) {
  return row.usage || [...row.counts].reverse().find((c) => c.valid) || null;
}

function sortValue(row, key) {
  if (key === "name") return row.name;
  if (key === "memory") return row.memory_gib;
  if (key === "needed") return row.status === "fits" ? row.count : null;
  if (key === "usage") {
    return row.status === "fits" ? row.usage.used_gib / row.usage.budget_gib : null;
  }
  if (key === "context") return row.max_context.tokens;
  if (key === "speed") return row.decode_ceiling.tokens_per_second;
  return null;
}

function sortedRows(rows) {
  if (!app.sort) return app.ascending ? rows : [...rows].reverse();
  const direction = app.ascending ? 1 : -1;
  return [...rows].sort((a, b) => {
    const x = sortValue(a, app.sort);
    const y = sortValue(b, app.sort);
    if (x === null || y === null) return (x === null) - (y === null);  // no value: last
    const order = typeof x === "string" ? x.localeCompare(y) : x - y;
    return order * direction || a.name.localeCompare(b.name);
  });
}

function sortBy(key, ascending) {
  app.sort = key;
  app.ascending = ascending;
  renderTable();
}

function renderHead() {
  const cells = COLUMNS.map(([key, label]) => {
    const active = app.sort === key;
    const button = el("button", { type: "button" }, active ? `${label} ${app.ascending ? "▲" : "▼"}` : label);
    button.addEventListener("click", () => sortBy(key, active ? !app.ascending : true));
    return el("th", { "aria-sort": active ? (app.ascending ? "ascending" : "descending") : null }, button);
  });
  $("fit").querySelector("thead tr").replaceChildren(...cells);
  $("sort").value = app.sort;
  $("sort-dir").textContent = app.ascending ? "▲" : "▼";
}

function usageBar(row, entry) {
  const share = entry.used_gib / entry.budget_gib;
  const fill = el("span", { class: entry.fits ? "fill" : "fill over" });
  fill.style.width = `${Math.min(100, share * 100)}%`;
  const where = row.status === "fits" ? "" : ` on ${entry.count}`;
  return el("div", null,
    el("div", { class: "bar", role: "img", "aria-label": `${Math.round(share * 100)}% of usable memory` }, fill),
    el("div", null, `${size(entry.used_gib)} of ${size(entry.budget_gib)} ${unitName()}${where} (${Math.round(share * 100)}%)`),
    badge(row.exactness));
}

function countTable(row) {
  const head = ["GPUs", "Weights", "KV", "Overhead", "Used", "Usable", "Free"];
  const body = row.counts.map((c) => {
    if (!c.valid) {
      return el("tr", null, el("td", null, String(c.count)), el("td", { colspan: 6 }, `invalid: ${c.reason}`));
    }
    const values = [c.weights_gib, c.kv_gib, c.overhead_gib, c.used_gib, c.budget_gib, c.headroom_gib];
    return el("tr", null, el("td", null, String(c.count)), ...values.map((v) => el("td", null, size(v))));
  });
  return el("div", { class: "scroll" }, el("table", { class: "plain" },
    el("caption", null, `Per GPU, in ${unitName()}, approximate`),
    el("thead", null, el("tr", null, ...head.map((h) => el("th", null, h)))),
    el("tbody", null, ...body)));
}

function details(row, open) {
  const fraction = row.usable_fraction === null ? "not confirmed" : row.usable_fraction;
  const node = el("details", { "data-gpu": row.gpu_id, open: open ? "open" : null },
    el("summary", null, "Details"),
    el("p", null, row.message),
    el("p", { class: "hint" }, `Usable fraction ${fraction}, bandwidth ${whole(row.memory_bandwidth_gbps)} GB/s`),
    row.counts.length ? countTable(row) : null,
    row.max_context.warnings.length
      ? el("ul", { class: "hint" }, ...row.max_context.warnings.map((w) => el("li", null, w)))
      : null);
  return node;
}

function contextCell(row) {
  const context = row.max_context;
  if (context.tokens === null) return el("span", { class: "reason" }, `Unavailable: ${context.reason}`);
  const lowerName = context.lower_kind === "default" ? "default limit" : context.lower_kind;
  const lower = context.lower_limit === null ? null : el("div", { class: "hint" },
    `within the ${lowerName} of ${whole(context.lower_limit)}: ${whole(context.lower_tokens)}`);
  return el("div", null,
    el("div", { class: "number" }, whole(context.tokens), context.tokens === context.limit ? " (model limit)" : ""),
    lower, badge(context.exactness));
}

function speedCell(row) {
  const speed = row.decode_ceiling;
  if (speed.tokens_per_second === null) return el("span", { class: "reason" }, `Unavailable: ${speed.reason}`);
  return el("div", null,
    el("div", { class: "number" }, `≤ ${decimal(speed.tokens_per_second)}`), badge(speed.exactness));
}

function tableRow(row, open) {
  const cell = (label, content, attributes) => el("td", { "data-label": label, ...attributes }, content);
  const cells = [
    cell("GPU", el("div", null, el("b", null, row.name), details(row, open))),
    cell("Memory", `${size(row.memory_gib)} ${unitName()}`),
  ];
  if (row.status === "fits") {
    cells.push(
      cell("GPUs needed", el("div", null, el("div", { class: "number" }, String(row.count)), badge(row.exactness))),
      cell("Per-GPU usage", usageBar(row, row.usage)),
      cell("Max context", contextCell(row)),
      cell("Decode ceiling", speedCell(row)));
  } else if (row.status === "unavailable") {
    cells.push(cell("Result",
      el("div", null, el("div", { class: "reason" }, `Unavailable: ${row.message}`), badge(null)),
      { colspan: 4 }));
  } else {
    const entry = shownUsage(row);
    const tokens = whole(app.result.settings.context_tokens);
    cells.push(
      cell("GPUs needed", el("div", null, el("div", { class: "reason" }, row.message), badge(row.exactness))),
      cell("Per-GPU usage", entry ? usageBar(row, entry)
        : el("span", { class: "reason" }, "Unavailable: no valid GPU count")),
      cell("Max context and speed",
        el("span", { class: "reason" }, `No GPU count fits at ${tokens} tokens, so neither is shown.`),
        { colspan: 2 }));
  }
  return el("tr", { class: row.status === "fits" ? null : "off" }, ...cells);
}

function renderTable() {
  renderHead();
  const body = $("fit").querySelector("tbody");
  const open = new Set([...body.querySelectorAll("details[open]")].map((d) => d.dataset.gpu));
  if (!app.result) {
    const message = $("model").value
      ? "No results yet. See the message above." : "Choose a model to see which GPUs fit it.";
    body.replaceChildren(el("tr", null, el("td", { colspan: 6 }, message)));
    return;
  }
  body.replaceChildren(...sortedRows(app.result.fit).map((row) => tableRow(row, open.has(row.gpu_id))));
}

start();
