"use strict";

// All calculation happens in the API. This file only collects inputs, calls
// it, and renders what comes back. Data is inserted as text nodes only.

const GIB = 2 ** 30;
const GB = 1e9;
const PRESETS = [[4096, "4K"], [8192, "8K"], [32768, "32K"], [131072, "128K"]];
const SLIDER_MIN = 512;
const SORTS = [
  ["", "Default order"], ["name", "GPU"], ["memory", "Memory"], ["needed", "GPUs needed"],
  ["usage", "Per-GPU usage"], ["context", "Max context"], ["speed", "Decode ceiling"],
];
const BADGES = {
  exact: "exact", approximate: "approximate", upper_bound: "upper bound", lower_estimate: "lower estimate",
};
const GPU_CATEGORIES = [
  ["all", "All"], ["consumer", "Consumer"], ["datacenter", "Datacenter"], ["apple", "Apple"],
];
const CATEGORY_GROUP = {
  consumer: "consumer", amd_consumer: "consumer", datacenter: "datacenter", amd_datacenter: "datacenter", apple: "apple",
};
const PAGE = 30;                       // search result rows shown before "Show more"
const RECENT_KEY = "headroom.recent";

const $ = (id) => document.getElementById(id);

const app = {
  models: [], entries: [], gpus: [], formats: null,
  detail: null,        // record of the selected model
  result: null,        // last estimate response (every GPU)
  mine: null,          // the row of "My GPU", when one is picked
  unit: "gib",
  sort: "", ascending: true, gpuCategory: "all", fitsOnly: false,
  formatChosen: false, // false: follow each model's published format
  modelRequest: 0, estimateRequest: 0, timer: null, toastTimer: null,
  // search
  query: "", filters: { orgs: new Set(), sizes: new Set(), archs: new Set(), formats: new Set() },
  browse: false, engaged: true, shown: PAGE, expanded: new Set(), groups: [], rows: [], active: -1, moreOrgs: false,
  details: {}, indexed: false, indexing: 0, renderTimer: null,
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

const STATUS = {
  fits: ["fits", "Fits"], does_not_fit: ["nofit", "Doesn't fit"],
  invalid_count: ["na", "Invalid count"], unavailable: ["na", "Unavailable"],
};

function statusPill(status) {
  const [kind, text] = STATUS[status] || ["na", "Unavailable"];
  return el("span", { class: `pill ${kind}` }, text);
}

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

// A small message in the corner that goes away by itself. An error is orange.
function showToast(text, kind) {
  const toast = $("toast");
  toast.textContent = text;
  toast.className = kind === "error" ? "toast error" : "toast";
  toast.hidden = false;
  clearTimeout(app.toastTimer);
  app.toastTimer = setTimeout(() => { toast.hidden = true; }, 3500);
}

async function copyLink() {
  // writeUrl keeps the address bar equal to the current inputs, so the address is the link.
  try {
    await navigator.clipboard.writeText(location.href);
    showToast("Link copied");
  } catch (error) {
    showToast("Could not copy the link. Copy it from the address bar.", "error");
  }
}

function showNotice(id, text) {
  $(id).textContent = text || "";
  $(id).hidden = !text;
}


const tokensShort = (n) => {
  if (n >= 1048576 && n % 1048576 === 0) return `${n / 1048576}M`;
  if (n >= 1024) return `${+(n / 1024).toFixed(n % 1024 ? 1 : 0)}K`;
  return String(n);
};

// Parameters as "7.62B" or "494M"; the count is exact where the Hub reports one.
function paramLabel(count, reliable) {
  if (!count) return "size unknown";
  const text = count >= 1e9 ? `${+(count / 1e9).toPrecision(3)}B` : `${Math.round(count / 1e6)}M`;
  return reliable === false ? `~${text}` : text;
}

const encodeRepo = (repo) => repo.split("/").map(encodeURIComponent).join("/");

// ------------------------------------------------------------ setting up

async function start() {
  const wanted = new URLSearchParams(location.search).get("model");
  if (wanted) showSelectedStub(wanted);   // no layout shift: the selection card is there from the start
  try {
    const [models, gpus, formats] = await Promise.all([
      request("/api/models"),
      request("/api/gpus"),
      request("/api/formats"),
    ]);
    app.models = models.models;
    app.gpus = gpus.gpus;
    app.formats = formats;
  } catch (error) {
    showNotice("fatal", error.message);
    $("results-status").textContent = "";
    return;
  }
  app.entries = Search.build(app.models);
  fillControls();
  const problems = applyUrl();
  showNotice("link-problems", problems.join(" "));
  listen();
  initSearch();
  await loadModel();
  if (!$("model").value) $("model-search").focus({ preventScroll: true });
}

function fillControls() {
  $("fmt").append(el("option", { value: "" }, "Choose a format…"));
  for (const f of app.formats.formats) $("fmt").append(el("option", { value: f.id }, f.label));
  for (const bits of app.formats.kv_bits) $("kv").append(el("option", { value: bits }, `${bits}-bit`));
  $("kv").value = app.formats.default_kv_bits;

  $("gpu").append(el("option", { value: "" }, "None picked"));
  const groups = new Map();
  for (const gpu of app.gpus) {
    if (!groups.has(gpu.vendor)) groups.set(gpu.vendor, el("optgroup", { label: gpu.vendor }));
    groups.get(gpu.vendor).append(el("option", { value: gpu.id }, `${gpu.name} (${gpu.memory_gib} GiB)`));
  }
  $("gpu").append(...groups.values());
  for (const [value, label] of SORTS) $("sort").append(el("option", { value }, label));
  $("fmt-embed").textContent = app.formats.embedding_note;
  $("kbd-key").textContent = /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘" : "Ctrl";
}

// ------------------------------------------------------------ the URL

const PRECISION = [["full", "Full"], ["8", "8-bit"], ["4", "4-bit"]];
// The format each precision button picks when the model's own format is not in that class.
const PRECISION_DEFAULT = { full: "BF16", 8: "FP8", 4: "Q4_K_M" };

function precisionOf(formatId) {
  const f = app.formats && app.formats.formats.find((x) => x.id === formatId);
  if (!f) return null;
  if (f.bpw >= 14) return "full";
  if (f.bpw >= 7 && f.bpw <= 10) return "8";
  if (f.bpw < 6) return "4";
  return null;    // 5 to 7 bits per weight (Q5, Q6): shown as a custom choice
}

// Read the query string into the controls. Returns what could not be applied;
// an unknown value is reported, never silently swapped for another.
function applyUrl() {
  const params = new URLSearchParams(location.search);
  const problems = [];
  if (params.has("model")) {
    const repo = params.get("model");
    if (app.models.some((m) => m.repo_id === repo)) $("model").value = repo;
    else {
      problems.push(`The link asked for model "${repo}", which is not available.`);
      showSelectedStub(null);
    }
  }
  const choose = (id, value, what) => {
    $(id).value = value;
    if ($(id).value !== value) {
      $(id).value = "";
      problems.push(`The link asked for ${what} "${value}", which is not available.`);
      return false;
    }
    return true;
  };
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
  if (params.has("sort")) {
    const sort = params.get("sort");
    if (SORTS.some(([value]) => value === sort)) app.sort = sort;
    else problems.push(`The link asked to sort by "${sort}", which is not available.`);
  }
  if (params.get("dir") === "desc") app.ascending = false;
  if (params.has("cat")) {
    const cat = params.get("cat");
    if (GPU_CATEGORIES.some(([value]) => value === cat)) app.gpuCategory = cat;
    else problems.push(`The link asked for GPU group "${cat}", which is not available.`);
  }
  if (params.get("fits") === "1") app.fitsOnly = true;
  if (["kv", "overhead", "uf", "mtp"].some((name) => params.has(name))) {
    $("advanced").open = true;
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
  if (app.sort) params.set("sort", app.sort);
  if (app.sort && !app.ascending) params.set("dir", "desc");
  if (app.gpuCategory !== "all") params.set("cat", app.gpuCategory);
  if (app.fitsOnly) params.set("fits", "1");
  history.replaceState(null, "", `${location.pathname}?${params}`);
}

function changed(delay) {
  markPresets();
  syncSlider();
  renderPrecision();
  writeUrl();
  renderSummary();
  clearTimeout(app.timer);
  app.timer = setTimeout(estimate, delay);
}

function listen() {
  $("inputs").addEventListener("submit", (event) => event.preventDefault());
  $("copy-link").addEventListener("click", copyLink);
  $("fmt-info").addEventListener("click", () => toggleFormatHelp());
  for (const id of ["ctx", "batch", "overhead", "uf"]) $(id).addEventListener("input", () => changed(300));
  for (const id of ["kv", "mtp"]) $(id).addEventListener("change", () => changed(0));
  $("ctx-range").addEventListener("input", () => {
    $("ctx").value = String(sliderTokens());
    changed(150);
  });
  $("gpu").addEventListener("change", () => { describeFraction(); changed(0); });
  $("fmt").addEventListener("change", () => {
    app.formatChosen = true;
    describeFormat();
    changed(0);
  });
  for (const button of document.querySelectorAll("#precision [data-prec]")) {
    button.addEventListener("click", () => choosePrecision(button.dataset.prec));
  }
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

// ------------------------------------------------------------ setup controls

// The context slider is logarithmic: the same distance doubles the length.
function sliderMax() {
  const limits = app.detail && app.detail.context_limits;
  const known = limits ? ["native", "default", "extended"].map((k) => limits[k] && limits[k].tokens).filter(Boolean) : [];
  return Math.max(131072, ...known);
}

function sliderTokens() {
  const position = Number($("ctx-range").value) / 1000;
  const raw = SLIDER_MIN * (sliderMax() / SLIDER_MIN) ** position;
  const step = raw >= 8192 ? 1024 : 256;
  return Math.max(SLIDER_MIN, Math.round(raw / step) * step);
}

function syncSlider() {
  const tokens = Number($("ctx").value.replace(/[,_\s]/g, ""));
  const range = $("ctx-range");
  if (Number.isFinite(tokens) && tokens > 0) {
    const position = Math.log(Math.max(tokens, SLIDER_MIN) / SLIDER_MIN) / Math.log(sliderMax() / SLIDER_MIN);
    range.value = String(Math.round(Math.min(1, Math.max(0, position)) * 1000));
  }
  range.style.setProperty("--fill", `${Number(range.value) / 10}%`);
}

function choosePrecision(precision) {
  const model = app.detail;
  let id = null;
  if (model && model.native_format && precisionOf(model.native_format) === precision) id = model.native_format;
  else if (precisionOf($("fmt").value) === precision) id = $("fmt").value;
  else id = PRECISION_DEFAULT[precision];
  app.formatChosen = true;
  $("fmt").value = id;
  describeFormat();
  changed(0);
}

function renderPrecision() {
  const current = precisionOf($("fmt").value);
  for (const button of document.querySelectorAll("#precision [data-prec]")) {
    button.setAttribute("aria-pressed", String(button.dataset.prec === current));
  }
  const f = app.formats && app.formats.formats.find((x) => x.id === $("fmt").value);
  $("prec-note").textContent = !f ? ""
    : current ? `Stored as ${f.label}.`
    : `Custom: ${f.label}, set under Advanced.`;
}

// ------------------------------------------------------------ the summary bar

function renderSummary() {
  const repo = $("model").value;
  $("sum-model-v").textContent = repo || "None yet";
  const f = app.formats && app.formats.formats.find((x) => x.id === $("fmt").value);
  $("sum-prec").textContent = f ? f.label : "–";
  const tokens = Number($("ctx").value.replace(/[,_\s]/g, ""));
  $("sum-ctx").textContent = Number.isFinite(tokens) && tokens > 0 ? `${tokensShort(tokens)} tokens` : "–";
  $("sum-batch").textContent = $("batch").value.trim() || "1";
  const gpu = app.gpus.find((g) => g.id === $("gpu").value);
  $("sum-gpu").textContent = gpu ? gpu.name : "Any";
  document.title = repo ? `${repo} · Calculator · Headroom` : "Calculator · Headroom";
}

// ------------------------------------------------------------ Step 1: finding a model

const isPhone = () => matchMedia("(max-width: 760px)").matches;

function recentList() {
  try { return JSON.parse(localStorage.getItem(RECENT_KEY) || "[]").filter((r) => typeof r === "string"); } catch (e) { return []; }
}

function remember(repo) {
  try {
    localStorage.setItem(RECENT_KEY, JSON.stringify([repo, ...recentList().filter((r) => r !== repo)].slice(0, 6)));
  } catch (e) { /* private mode: recent models just are not kept */ }
}

function showSelectedStub(repo) {
  $("search-panel").hidden = Boolean(repo);
  $("selected").hidden = !repo;
  if (repo) $("selected").replaceChildren(el("div", { class: "nm" }, repo));
}

// Which result list is up: the start panel (before anything is typed) or the matches.
function searching() {
  const f = app.filters;
  return app.query.trim() !== "" || app.browse || f.orgs.size + f.sizes.size + f.archs.size + f.formats.size > 0;
}

function initSearch() {
  const input = $("model-search");
  input.addEventListener("input", () => { app.query = input.value; app.dismissed = false; app.shown = PAGE; app.active = -1; renderSearch(); });
  input.addEventListener("focus", () => { if (isPhone()) openOverlay(); });
  input.addEventListener("keydown", searchKeys);
  $("search-clear").addEventListener("click", () => { input.value = ""; app.query = ""; app.active = -1; renderSearch(); input.focus(); });
  $("search-close").addEventListener("click", closeOverlay);
  $("browse").addEventListener("click", () => { app.browse = true; app.dismissed = false; renderSearch(); input.focus(); });
  $("clear-filters").addEventListener("click", clearAll);
  $("empty-clear").addEventListener("click", clearAll);
  $("results").addEventListener("click", resultClick);
  $("results").addEventListener("mousemove", (event) => {
    const row = event.target.closest(".row");
    if (row && Number(row.dataset.index) !== app.active) setActive(Number(row.dataset.index), false);
  });
  $("popular").addEventListener("click", chipClick);
  $("recent").addEventListener("click", chipClick);
  $("selected").addEventListener("click", (event) => { if (event.target.closest("button.change")) reopenSearch(); });
  document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      reopenSearch();
    }
  });
  $("filters-box").open = !isPhone();
  app.popular = Search.popular(app.entries, Grouping.describe, 8);
  renderSearch();
  if (location.hash === "#step1" || !$("model").value) { /* panel already visible */ }
}

function clearAll() {
  app.query = "";
  $("model-search").value = "";
  for (const set of Object.values(app.filters)) set.clear();
  app.browse = false;
  app.dismissed = false;
  app.active = -1;
  renderSearch();
  $("model-search").focus();
}

function reopenSearch() {
  showSelectedStub(null);
  $("selected").hidden = true;
  $("search-panel").hidden = false;
  $("step1").scrollIntoView({ block: "start", behavior: "auto" });
  const input = $("model-search");
  input.focus();
  input.select();
  if (isPhone()) openOverlay();
  renderSearch();
}

function openOverlay() {
  $("search-panel").classList.add("open");
  document.body.classList.add("search-lock");
}

function closeOverlay() {
  $("search-panel").classList.remove("open");
  document.body.classList.remove("search-lock");
  $("model-search").blur();
}

function chipClick(event) {
  const button = event.target.closest("button[data-repo]");
  if (button) chooseModel(button.dataset.repo);
}

function resultClick(event) {
  const toggle = event.target.closest("button.expander");
  if (toggle) { toggleGroup(toggle.dataset.key); return; }
  if (event.target.closest("button.more")) { app.shown += PAGE; renderSearch(); return; }
  const row = event.target.closest(".row");
  if (row) chooseModel(row.dataset.repo);
}

function toggleGroup(key, open) {
  const want = open === undefined ? !app.expanded.has(key) : open;
  if (want) app.expanded.add(key); else app.expanded.delete(key);
  renderSearch();
}

function setActive(index, scroll = true) {
  app.active = index;
  const rows = [...$("results").querySelectorAll(".row")];
  rows.forEach((row, i) => row.classList.toggle("active", i === index));
  const input = $("model-search");
  if (rows[index]) {
    input.setAttribute("aria-activedescendant", rows[index].id);
    if (scroll) rows[index].scrollIntoView({ block: "nearest" });
  } else input.removeAttribute("aria-activedescendant");
}

function searchKeys(event) {
  const rows = [...$("results").querySelectorAll(".row")];
  const current = rows[app.active];
  const showing = searching() && !app.dismissed && rows.length > 0;
  switch (event.key) {
    case "ArrowDown":
      event.preventDefault();
      if (!searching() || app.dismissed) { app.dismissed = false; app.browse = true; renderSearch(); return; }
      if (rows.length) setActive(Math.min(rows.length - 1, app.active + 1));
      break;
    case "ArrowUp":
      event.preventDefault();
      if (showing) setActive(Math.max(0, app.active - 1));
      break;
    case "Home":
      if (showing && app.active >= 0 && event.ctrlKey) { event.preventDefault(); setActive(0); }
      break;
    case "ArrowRight":
      if (current && current.dataset.group && !app.expanded.has(current.dataset.group) && event.target.selectionStart === event.target.value.length) {
        event.preventDefault();
        toggleGroup(current.dataset.group, true);
      }
      break;
    case "ArrowLeft":
      if (current && app.active >= 0) {
        const key = current.dataset.group || current.dataset.parent;
        if (key && app.expanded.has(key)) { event.preventDefault(); toggleGroup(key, false); }
      }
      break;
    case "Enter":
      if (!showing) break;
      event.preventDefault();
      chooseModel((current || rows[0]).dataset.repo);
      break;
    case "Escape":
      event.preventDefault();
      if ($("search-panel").classList.contains("open")) closeOverlay();
      else if ($("model-search").value || searching()) { app.dismissed = true; app.query = ""; $("model-search").value = ""; app.browse = false; app.active = -1; renderSearch(); }
      else if ($("model").value) { $("search-panel").hidden = true; $("selected").hidden = false; renderSelected(); $("selected").querySelector("button")?.focus(); }
      else $("model-search").blur();
      break;
    default:
  }
}

function chooseModel(repo) {
  $("model").value = repo;
  remember(repo);
  app.query = "";
  $("model-search").value = "";
  app.browse = false;
  app.active = -1;
  closeOverlay();
  loadModel().then(() => {
    if (app.detail && !isPhone() && document.activeElement === document.body) $("step2").scrollIntoView({ block: "start", behavior: "smooth" });
  });
}

function renderSelected() {
  const repo = $("model").value;
  const box = $("selected");
  if (!repo) { box.hidden = true; $("search-panel").hidden = false; return; }
  const m = app.models.find((x) => x.repo_id === repo);
  const d = app.detail && app.detail.repo_id === repo ? app.detail : null;
  const desc = Grouping.describe(repo);
  const facts = el("div", { class: "facts" });
  const fact = (label, value) => { if (value) facts.append(el("span", null, `${label} `, el("b", null, value))); };
  if (m) fact("Total", paramLabel(m.param_count, m.param_count_reliable));
  if (d) {
    if (d.active_params) fact("Active", paramLabel(d.active_params, true));
    if (d.max_position_embeddings) fact("Context window", tokensShort(d.max_position_embeddings));
    fact("Format", d.native_format || null);
    if (d.moe) fact("Type", "MoE");
    if (d.multimodal) fact("", "Vision");
  }
  const change = el("button", { type: "button", class: "btn change" }, "Change model");
  change.setAttribute("aria-label", `Change model, currently ${repo}`);
  box.replaceChildren(
    el("div", { class: "nm" }, repo, el("small", null, desc.label && desc.label !== "default" ? `${desc.org} · ${desc.label}` : desc.org)),
    facts, change);
  box.hidden = false;
  $("search-panel").hidden = true;
}

// Details of a model (active parameters, architecture) are read from its record, one request each.
function fetchDetail(repo) {
  if (app.details[repo] || app.pending && app.pending.has(repo)) return;
  app.pending = app.pending || new Set();
  app.pending.add(repo);
  request(`/api/models/${encodeRepo(repo)}`).then((d) => { app.details[repo] = d; }, () => { app.details[repo] = { failed: true }; })
    .finally(() => { app.pending.delete(repo); scheduleRender(); });
}

function scheduleRender() {
  if (app.renderTimer) return;
  app.renderTimer = setTimeout(() => { app.renderTimer = null; renderSearch(); }, 120);
}

// Filtering by architecture needs every model's record, so they are read once, six at a time.
async function ensureIndex() {
  if (app.indexed || app.indexing) return;
  const todo = app.entries.map((e) => e.repo).filter((r) => !app.details[r]);
  app.indexing = todo.length;
  let next = 0, done = 0;
  const worker = async () => {
    while (next < todo.length) {
      const repo = todo[next++];
      try { app.details[repo] = await request(`/api/models/${encodeRepo(repo)}`); } catch (e) { app.details[repo] = { failed: true }; }
      done++;
      app.indexing = todo.length - done;
      if (done % 80 === 0) scheduleRender();
    }
  };
  await Promise.all(Array.from({ length: 6 }, worker));
  app.indexed = true;
  app.indexing = 0;
  renderSearch();
}

function chipButton(label, pressed, onclick, count, extra) {
  const b = el("button", { type: "button", class: "chip", "aria-pressed": String(pressed), ...extra },
    label, count === undefined ? null : el("span", { class: "count" }, String(count)));
  b.addEventListener("click", onclick);
  return b;
}

function toggleFilter(group, id) {
  const set = app.filters[group];
  if (set.has(id)) set.delete(id); else set.add(id);
  app.dismissed = false;
  app.shown = PAGE;
  app.active = -1;
  if (group === "archs" && set.size) ensureIndex();
  if (group === "formats" && id === "gguf" && set.size) ensureIndex();
  renderSearch();
}

function renderFilters() {
  const f = app.filters;
  const entries = app.entries;
  const details = app.details;
  const orgCounts = Search.facetCounts(entries, "orgs", f, details, (e) => [e.org]);
  const orgs = [...orgCounts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  const top = orgs.slice(0, 8).map(([o]) => o);
  for (const o of f.orgs) if (!top.includes(o)) top.push(o);
  const shownOrgs = app.moreOrgs ? orgs.map(([o]) => o) : top;
  const sizeCounts = Search.facetCounts(entries, "sizes", f, details, (e) => Search.SIZES.filter((s) => e.model.param_count && s[2](e.model.param_count)).map((s) => s[0]));
  const fmtCounts = Search.facetCounts(entries, "formats", f, details, (e) => [e.format]);
  const group = (name, key, chips) => el("div", { class: "filter-group", role: "group", "aria-label": name },
    el("span", { class: "flabel" }, name), ...chips);
  const orgChips = shownOrgs.map((o) => chipButton(o, f.orgs.has(o), () => toggleFilter("orgs", o), orgCounts.get(o) || 0));
  if (orgs.length > top.length || app.moreOrgs) {
    const more = el("button", { type: "button", class: "chip", "aria-expanded": String(app.moreOrgs) }, app.moreOrgs ? "Fewer" : `+${orgs.length - top.length} more`);
    more.addEventListener("click", () => { app.moreOrgs = !app.moreOrgs; renderFilters(); });
    orgChips.push(more);
  }
  const archCounts = app.indexed ? Search.facetCounts(entries, "archs", f, details, (e) => {
    const a = Search.architecture(e, details);
    return a ? Search.ARCHS.map((x) => x[0]).filter((id) => a[id]) : [];
  }) : null;
  $("filters").replaceChildren(
    group("Organisation", "orgs", orgChips),
    group("Size", "sizes", Search.SIZES.map(([id, label]) => chipButton(label, f.sizes.has(id), () => toggleFilter("sizes", id), sizeCounts.get(id) || 0))),
    group("Architecture", "archs", Search.ARCHS.map(([id, label]) => chipButton(label, f.archs.has(id), () => toggleFilter("archs", id), archCounts ? archCounts.get(id) || 0 : undefined))),
    group("Format", "formats", Search.FORMATS.map(([id, label]) => chipButton(label, f.formats.has(id), () => toggleFilter("formats", id), id === "gguf" ? undefined : fmtCounts.get(id) || 0))));
  const orgGroup = $("filters").firstChild;
  orgGroup.classList.toggle("tall", app.moreOrgs);
}

function nameNodes(repo, ranges, nameStart) {
  const parts = Search.highlight(repo, ranges, nameStart, repo.length);
  return parts.map((p) => (p.hit ? el("mark", null, p.text) : p.text));
}

function resultRow(item, index, extra) {
  const entry = item.entry, m = entry.model;
  const d = app.details[entry.repo];
  const arch = d && !d.failed ? Search.architecture(entry, app.details) : null;
  const active = d && !d.failed && d.active_params ? paramLabel(d.active_params, true) : null;
  const row = el("div", {
    class: "row", id: `opt-${index}`, role: "option", "data-index": index, "data-repo": entry.repo,
    "aria-selected": String(entry.repo === $("model").value), ...extra,
  },
    el("div", { class: "name" }, ...nameNodes(entry.repo, item.ranges, entry.nameStart),
      el("small", null, entry.org, arch && arch.moe ? el("span", { class: "tag" }, "MoE") : null,
        arch && arch.vision ? el("span", { class: "tag" }, "Vision") : null,
        arch && arch.hybrid ? el("span", { class: "tag" }, "Hybrid") : null)),
    el("div", { class: "col paramc" }, el("small", null, "Params"), el("b", null, paramLabel(m.param_count, m.param_count_reliable)),
      active && d.active_params !== m.param_count ? ` · ${active} active` : (d ? "" : " ")),
    el("div", { class: "col ctxc" }, el("small", null, "Context"), el("b", null, m.max_position_embeddings ? tokensShort(m.max_position_embeddings) : "–")),
    el("div", { class: "col fmtc" }, el("small", null, "Format"), el("b", null, Grouping.formatLabel(m))));
  return row;
}

function renderSearch() {
  const input = $("model-search");
  const show = searching() && !app.dismissed;
  const f = app.filters;
  $("search-clear").hidden = !app.query;
  const active = f.orgs.size + f.sizes.size + f.archs.size + f.formats.size;
  $("clear-filters").hidden = !active;
  $("filters-title").textContent = active ? `Filters (${active})` : "Filters";
  renderFilters();
  $("start-panel").hidden = show;
  $("results").hidden = true;
  $("empty").hidden = true;
  input.setAttribute("aria-expanded", String(show));
  input.removeAttribute("aria-activedescendant");

  // start panel: popular and recently used
  $("popular").replaceChildren(...(app.popular || []).map(({ entry, name }) =>
    el("button", { type: "button", class: "chip", "data-repo": entry.repo, title: entry.repo }, name)));
  const recent = recentList().filter((r) => app.models.some((m) => m.repo_id === r));
  $("recent-row").hidden = recent.length === 0;
  $("recent").replaceChildren(...recent.map((r) => el("button", { type: "button", class: "chip", "data-repo": r, title: r }, r.split("/").pop())));

  if (!show) {
    $("results-status").textContent = `${app.models.length.toLocaleString("en-US")} models. Type to search, or pick one below.`;
    return;
  }
  const matches = Search.query(app.entries, app.query, f, app.details);
  const groups = Search.group(matches, Grouping.describe);
  app.groups = groups;
  const pending = app.indexing > 0 && (f.archs.size || f.formats.has("gguf"));
  const progress = pending ? ` Reading architectures… ${app.entries.length - app.indexing} of ${app.entries.length}` : "";
  $("results-status").textContent = `${matches.length.toLocaleString("en-US")} model${matches.length === 1 ? "" : "s"}${matches.length ? ` in ${groups.length.toLocaleString("en-US")} ${groups.length === 1 ? "family" : "families"}` : ""}.${progress}`;
  if (!groups.length) {
    $("empty").hidden = false;
    $("empty").firstElementChild.textContent = pending ? "Reading architectures…" : "No models match.";
    return;
  }
  $("results").hidden = false;
  const visible = groups.slice(0, app.shown);
  let index = 0;
  const items = [];
  for (const g of visible) {
    const p = g.primary;
    const row = resultRow(p, index++, { "data-group": g.items.length > 1 ? g.key : null });
    const li = el("li", { class: "result", role: "presentation" }, row);
    if (g.items.length > 1) {
      const open = app.expanded.has(g.key);
      const button = el("button", { type: "button", class: "expander", "data-key": g.key, "aria-expanded": String(open),
        "aria-label": `${open ? "Hide" : "Show"} ${g.items.length - 1} more variants of ${g.family}` }, `${open ? "−" : "+"}${g.items.length - 1} variants`);
      row.append(button);
      if (open) {
        li.append(el("ul", { class: "variants", role: "presentation" }, ...g.items.slice(1).map((v) =>
          el("li", { role: "presentation" }, resultRow(v, index++, { "data-parent": g.key })))));
      }
    }
    items.push(li);
  }
  if (groups.length > visible.length) {
    items.push(el("li", { role: "presentation" }, el("button", { type: "button", class: "btn more" }, `Show ${Math.min(PAGE, groups.length - visible.length)} more of ${groups.length - visible.length} families`)));
  }
  $("results").replaceChildren(...items);
  // detail records of the rows on screen: active parameters, architecture tags
  for (const g of visible) { fetchDetail(g.primary.entry.repo); }
  if (app.active >= 0) setActive(Math.min(app.active, index - 1), false);
}

// ------------------------------------------------------------ the model

async function loadModel() {
  const ticket = ++app.modelRequest;
  const repo = $("model").value;
  app.detail = null;
  if (repo) {
    renderSelected();
    try {
      const detail = await request(`/api/models/${encodeRepo(repo)}`);
      if (ticket !== app.modelRequest) return;
      app.detail = detail;
      app.details[repo] = detail;
    } catch (error) {
      if (ticket !== app.modelRequest) return;
      showNotice("fatal", error.message);
    }
  } else {
    renderSelected();
  }
  if (app.detail && !app.formatChosen) $("fmt").value = app.detail.native_format || "";
  const model = app.detail;
  $("mtp-field").hidden = !(model && model.num_nextn_predict_layers > 0 && model.mtp_params !== 0);
  renderSelected();
  renderModel();
  renderPresets();
  describeFormat();
  describeFraction();
  changed(0);
  renderSearch();
}

function attentionSummary(model) {
  if (!model.attention_layers) return "unavailable: not in the record";
  const groups = new Map();
  for (const layer of model.attention_layers) {
    let name = {
      full: "full", sliding: "sliding window", chunked: "chunked", mla: "MLA",
      linear_or_recurrent: "linear or recurrent", no_cache: "no cache",
      full_with_state: "full + recurrent state",
    }[layer.type] || "unknown";
    if (layer.window_size) name += ` (${whole(layer.window_size)})`;
    if (layer.chunk_size) name += ` (${whole(layer.chunk_size)})`;
    if (layer.num_kv_heads || layer.head_dim) {
      name += ` (${layer.num_kv_heads || model.num_kv_heads} KV heads × ${layer.head_dim || model.head_dim})`;
    }
    if (layer.has_indexer === false) name += " (no indexer)";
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

  row("Total parameters", model.param_count && model.param_count_reliable
    ? params(model.param_count) : missing(model.param_count_reason));
  row("Active parameters", model.active_params
    ? el("span", null, params(model.active_params), " ",
      model.active_params_estimated ? badge("approximate") : null,
      model.vision_params
        ? el("span", { class: "reason" }, ` without the vision encoder (${whole(model.vision_params)}): it runs only while an image is read, not per token`)
        : null,
      model.input_embedding_params
        ? el("span", { class: "reason" }, ` without the input embedding (${whole(model.input_embedding_params)}): a step reads one row of it`)
        : null,
      model.stated_active_params
        ? el("span", { class: "reason" }, ` · the model card states ${+(model.stated_active_params / 1e9).toPrecision(3)}B`)
        : null)
    : missing(model.active_params_reason));
  row("Context window", model.max_position_embeddings
    ? `${whole(model.max_position_embeddings)} tokens` : missing("not in the record"));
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
      type: "button", "data-tokens": tokens, class: over ? "chip over" : "chip", "aria-pressed": "false",
      title: over ? "Above the model's default limit" : null,
    }, over ? `⚠ ${label}` : label);
    node.addEventListener("click", () => { $("ctx").value = String(tokens); changed(0); });
    return node;
  };
  const buttons = PRESETS.map(([tokens, label]) => button(tokens, label));
  buttons.push(fallback !== null
    ? button(fallback, `max (${whole(fallback)})`)
    : el("button", {
        type: "button", disabled: "disabled", class: "chip",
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

function toggleFormatHelp(show) {
  const open = show === undefined ? $("fmt-help").hidden : show;
  $("fmt-help").hidden = !open;
  $("fmt-info").setAttribute("aria-expanded", String(open));
}

function describeFormat() {
  const model = app.detail;
  // A native-only format is offered only for checkpoints published in it.
  for (const f of app.formats.formats) {
    if (!f.native_only) continue;
    const option = [...$("fmt").options].find((o) => o.value === f.id);
    option.disabled = !model || model.native_format !== f.id;
  }
  // A GGUF format whose size is a real file of this model says so in the list.
  for (const f of app.formats.formats) {
    const option = [...$("fmt").options].find((o) => o.value === f.id);
    const real = model && model.gguf_files && model.gguf_files[f.id];
    option.textContent = real ? `${f.label} · real file` : f.label;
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
  $("fmt-info").classList.toggle("has-note", Boolean(note));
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
  let result = null, mine = null;
  if ($("model").value && !error) {
    const post = (payload) => request("/api/estimate", {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(payload),
    });
    // The table lists every GPU; with "My GPU" picked the API answers only for that GPU,
    // so it takes a second request (which also carries the usable-fraction override).
    const { gpu_id: gpuId, usable_fraction: fraction, ...everyGpu } = body;
    try {
      [result, mine] = await Promise.all([post(everyGpu), gpuId ? post(body) : null]);
    } catch (failure) {
      error = failure.message;
      result = mine = null;
    }
    if (ticket !== app.estimateRequest) return;
  }
  app.result = result;  // cleared on error, so no stale numbers remain
  app.mine = mine && mine.fit.length ? mine.fit[0] : null;
  app.mineSettings = mine ? mine.settings : null;
  showNotice("results-error", error && `No results. ${error}`);
  render();
}

function render() {
  for (const button of document.querySelectorAll("[data-unit]")) {
    button.setAttribute("aria-pressed", String(button.dataset.unit === app.unit));
  }
  renderAnswer();
  renderTotals();
  renderGpuFilters();
  renderTable();
  showNotice("context-warning", app.result && app.result.context.warning);
}

// ------------------------------------------------------------ Step 3: the answer

// The one plain sentence. With "My GPU" picked it is about that GPU; otherwise it names the
// smallest listed setup that fits: fewest GPUs, then least total memory.
function renderAnswer() {
  const node = $("answer");
  const result = app.result;
  if (!$("model").value) { node.textContent = "Pick a model to see if it fits."; return; }
  if (!result) { node.textContent = $("results-error").hidden ? "Working it out…" : "No answer yet."; return; }
  const gib = (n) => `${size(n)} ${unitName()}`;
  const gpuName = (row) => row.name;
  const row = app.mine;
  if (row) {
    if (row.status === "fits") {
      const spare = row.usage.headroom_gib;
      node.replaceChildren(el("span", { class: "ok" }, `Fits on ${row.count}× ${gpuName(row)}`),
        ` with ${gib(spare)} to spare${row.count > 1 ? " on each" : ""}`);
    } else if (row.status === "does_not_fit") {
      node.replaceChildren(el("span", { class: "no" }, `Doesn't fit on ${gpuName(row)}`), ` at ${tokensShort(result.settings.context_tokens)} tokens`);
    } else {
      node.replaceChildren(el("span", { class: "no" }, `Can't tell for ${gpuName(row)}`), ` (${row.message})`);
    }
    return;
  }
  const fits = result.fit.filter((r) => r.status === "fits");
  if (!fits.length) {
    node.replaceChildren(el("span", { class: "no" }, "Doesn't fit on any listed GPU"), ` at ${tokensShort(result.settings.context_tokens)} tokens`);
    return;
  }
  fits.sort((a, b) => a.count - b.count || a.count * a.memory_gib - b.count * b.memory_gib || a.name.localeCompare(b.name));
  const best = fits[0];
  if (best.count === 1) {
    node.replaceChildren(el("span", { class: "ok" }, `Fits on 1× ${best.name}`), ` with ${gib(best.usage.headroom_gib)} to spare`);
  } else {
    node.replaceChildren(el("span", { class: "ok" }, `Needs ${best.count}× ${best.name}`));
  }
}

// The real GGUF file a size comes from, cited: the file, its repository, who chose the repository.
function weightsSource(source) {
  if (!source) return null;
  const why = { lab: "the model's own organisation", "ggml-org": "ggml-org" }[source.selected_by] || "most downloaded";
  return el("p", { class: "hint" }, "Real file ", link(source.url, source.file),
    ` (${decimal(fromBytes(source.bytes))} ${unitName()}) in ${source.repo}, chosen as ${why}.`);
}

function settingsSummary(result) {
  const s = result.settings;
  const format = app.formats.formats.find((f) => f.id === s.weight_format);
  const gpu = s.gpu_id ? app.gpus.find((g) => g.id === s.gpu_id) : null;
  const parts = [
    result.model_id,
    `${whole(s.context_tokens)} tokens`,
    `batch ${whole(s.batch)}`,
    format ? format.label : s.weight_format,
    `${s.kv_bits}-bit KV cache`,
    `${s.overhead_gib_per_gpu} GiB overhead per GPU`,
  ];
  if (gpu) parts.push(s.gpu_count ? `${s.gpu_count} × ${gpu.name}` : gpu.name);
  return parts.join(" · ");
}
function renderTotals() {
  const result = app.result;
  const box = (title, figure, extra, hero) => el("div", { class: hero ? "total hero" : "total" },
    el("h3", null, title),
    figure.bytes === null
      ? el("p", { class: "reason" }, `Unavailable: ${figure.reason}`)
      : el("p", { class: "number" },
        ...(figure.bytes === 0 ? ["none counted (see warnings)"]
          : [decimal(fromBytes(figure.bytes)), " ", el("span", { class: "unit" }, unitName())])),
    badge(figure.exactness),
    extra);

  if (!result) {
    $("totals").replaceChildren(...($("model").value ? []
      : [el("p", { class: "hint" }, "Choose a model to see results.")]));
    $("warnings").replaceChildren();
    $("warnings-title").hidden = true;
    $("assumptions").replaceChildren();
    $("assumptions-box").hidden = true;
    $("settings-summary").hidden = true;
    return;
  }
  $("settings-summary").textContent = settingsSummary(result);
  $("settings-summary").hidden = false;
  const names = {
    attention: "attention", mla_latent: "latent cache",
    indexer_keys: "indexer keys", indexer_scales: "indexer scales",
  };
  const parts = result.kv.parts.length > 1
    ? el("p", { class: "hint" }, result.kv.parts
      .map((p) => `${names[p.name] || p.name} ${decimal(fromBytes(p.bytes))} ${unitName()}`).join(", "))
    : null;
  $("totals").replaceChildren(
    box("Total (without overhead)", result.total, null, true),
    box("Weights", result.weights, weightsSource(result.weights.source)),
    box("KV cache", result.kv, parts));

  // Each message arrives from the API tagged "warning" or "assumption"; the page does not
  // judge by wording. The same text under both tags counts as a warning.
  const messages = new Map();
  const collect = (list) => {
    for (const { kind, text } of list) {
      if (messages.get(text) !== "warning") messages.set(text, kind);
    }
  };
  collect([...result.warnings, ...result.weights.warnings, ...result.kv.warnings]);
  for (const row of result.fit) collect([...row.warnings, ...row.decode_ceiling.warnings]);
  const notes = [...messages].filter(([, kind]) => kind === "assumption").map(([text]) => text);
  const real = [...messages].filter(([, kind]) => kind === "warning").map(([text]) => text);
  $("warnings").replaceChildren(...real.map((text) => el("li", null, text)));
  $("warnings-title").hidden = real.length === 0;
  $("assumptions").replaceChildren(...notes.map((text) => el("li", null, text)));
  $("assumptions-title").textContent = `Assumptions (${notes.length})`;
  $("assumptions-box").hidden = notes.length === 0;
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
  writeUrl();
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
// The track is one card's memory. The white fill is the memory used, up to the usable
// limit (the tick); what lies beyond the tick is orange. A figure above the card's memory
// stretches the scale so it still fits the track.
function usageBar(row, entry) {
  const share = entry.used_gib / entry.budget_gib;
  const scale = Math.max(row.memory_gib, entry.used_gib);
  const at = (gib) => `${(gib / scale) * 100}%`;
  const over = entry.used_gib > entry.budget_gib;
  const fill = el("span", { class: over ? "fill" : "fill whole" });
  fill.style.width = at(Math.min(entry.used_gib, entry.budget_gib));
  const parts = [fill];
  if (over) {
    const overflow = el("span", { class: "overflow" });
    overflow.style.left = at(entry.budget_gib);
    overflow.style.width = at(entry.used_gib - entry.budget_gib);
    parts.push(overflow);
  }
  const tick = el("span", { class: "tick", title: "usable limit" });
  tick.style.left = at(entry.budget_gib);
  parts.push(tick);
  const where = row.status === "fits" ? "" : ` on ${entry.count}`;
  return el("div", null,
    el("div", { class: "bar", role: "img",
      "aria-label": `${Math.round(share * 100)}% of usable memory; the tick marks the usable limit` }, ...parts),
    el("div", null, `${size(entry.used_gib)} of ${size(entry.budget_gib)} ${unitName()}${where} (${Math.round(share * 100)}%)`),
    badge(row.exactness));
}

// A figure's label as plain text. The row's one pill sits in its usage cell.
function labelText(exactness) {
  return el("div", { class: "hint label-text" }, BADGES[exactness] || "unavailable");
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
      ? el("ul", { class: "hint" }, ...row.max_context.warnings.map((w) => el("li", null, w.text)))
      : null);
  return node;
}

// The headline is the context you can use as the model is published: what fits, up to the
// model's stated (not extended) limit. When memory allows more, that comes below it.
function contextCell(row) {
  const context = row.max_context;
  if (context.tokens === null) return el("span", { class: "reason" }, `Unavailable: ${context.reason}`);
  const bounded = context.lower_limit !== null;
  const usable = bounded ? context.lower_tokens : context.tokens;
  const name = context.lower_kind === "default" ? "default limit" : context.lower_kind;
  let below = null;
  if (bounded && context.tokens > usable) {
    below = el("div", { class: "hint" },
      `memory allows ${whole(context.tokens)}${context.tokens === context.limit ? " (the model's highest limit)" : ""}, beyond the ${name} of ${whole(context.lower_limit)}`);
  } else if (bounded && usable === context.lower_limit) {
    below = el("div", { class: "hint" }, `the ${name}, and all of it fits`);
  } else if (!bounded && context.tokens === context.limit) {
    below = el("div", { class: "hint" }, "the model's limit, and all of it fits");
  }
  return el("div", null, el("div", { class: "number" }, whole(usable)), below, labelText(context.exactness));
}

function speedCell(row) {
  const speed = row.decode_ceiling;
  if (speed.tokens_per_second === null) return el("span", { class: "reason" }, `Unavailable: ${speed.reason}`);
  return el("div", null,
    el("div", { class: "number" }, `≤ ${decimal(speed.tokens_per_second)}`), labelText(speed.exactness));
}

function tableRow(row, open, mine) {
  const cell = (label, content, attributes) => el("td", { "data-label": label, ...attributes }, content);
  const cells = [
    cell("GPU", el("div", null,
      el("div", { class: "gpu-name" }, el("b", null, row.name), mine ? el("span", { class: "pill fits mine-tag" }, "My GPU") : null, statusPill(row.status)),
      details(row, open))),
    cell("Memory", `${size(row.memory_gib)} ${unitName()}`),
  ];
  if (row.status === "fits") {
    cells.push(
      cell("GPUs needed", el("div", { class: "number" }, String(row.count))),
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
      cell("GPUs needed", el("div", { class: "reason" }, row.message)),
      cell("Per-GPU usage", entry ? usageBar(row, entry)
        : el("span", { class: "reason" }, "Unavailable: no valid GPU count")),
      cell("Max context and speed",
        el("span", { class: "reason" }, `No GPU count fits at ${tokens} tokens, so neither is shown.`),
        { colspan: 2 }));
  }
  const classes = [row.status === "fits" ? null : "off", mine ? "mine" : null].filter(Boolean).join(" ");
  return el("tr", { class: classes || null, "data-gpu": row.gpu_id }, ...cells);
}

function renderGpuFilters() {
  const rows = app.result ? app.result.fit : [];
  const inGroup = (row, cat) => cat === "all" || CATEGORY_GROUP[row.category] === cat;
  const chips = GPU_CATEGORIES.map(([cat, label]) => chipButton(label, app.gpuCategory === cat && !false, () => {
    app.gpuCategory = cat;
    writeUrl();
    renderGpuFilters();
    renderTable();
  }, rows.filter((r) => inGroup(r, cat)).length));
  const fits = chipButton("Fits only", app.fitsOnly, () => {
    app.fitsOnly = !app.fitsOnly;
    writeUrl();
    renderGpuFilters();
    renderTable();
  });
  fits.classList.add("fits-chip");
  $("gpu-filters").replaceChildren(...chips, fits);
}

function visibleRows() {
  const inGroup = (row) => app.gpuCategory === "all" || CATEGORY_GROUP[row.category] === app.gpuCategory;
  const mineId = app.mine ? app.mine.gpu_id : null;
  const rest = app.result.fit.filter((r) => r.gpu_id !== mineId && inGroup(r) && (!app.fitsOnly || r.status === "fits"));
  return { mine: app.mine, rows: sortedRows(rest) };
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
  const { mine, rows } = visibleRows();
  const trs = rows.map((row) => tableRow(row, open.has(row.gpu_id), false));
  if (mine) trs.unshift(tableRow(mine, open.has(mine.gpu_id), true));
  if (!trs.length) {
    trs.push(el("tr", null, el("td", { colspan: 6 },
      app.fitsOnly ? "No GPU in this group fits at these settings. Turn off “Fits only” to see why." : "No GPUs in this group.")));
  }
  body.replaceChildren(...trs);
}

// ------------------------------------------------------------ go

start();
