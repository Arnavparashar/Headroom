// The data files the page reads (web/data, written by `python -m scripts.export_web`).
// Nothing here calls a server: they are static files, so the site runs from any static host.

const cache = new Map();

async function getJson(path) {
  if (!cache.has(path)) {
    cache.set(path, fetch(path).then((response) => {
      if (!response.ok) throw new Error(`${path}: ${response.status}`);
      return response.json();
    }));
    // A failed read is not kept, so a retry can succeed.
    cache.get(path).catch(() => cache.delete(path));
  }
  return cache.get(path);
}

const encodeRepo = (repo) => repo.split("/").map(encodeURIComponent).join("/");

/** One compact entry per model: what the search and its filters need. {count, models}. */
export const loadIndex = () => getJson("/data/index.json");

/** The GPU list. */
export const loadGpus = () => getJson("/data/gpus.json").then((d) => d.gpus);

/** The full record of one model (what the engine reads). Rejects when there is none. */
export const loadRecord = (repo) => getJson(`/data/models/${encodeRepo(repo)}.json`);
