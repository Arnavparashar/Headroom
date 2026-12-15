"use strict";

// Fuzzy model search, filters and grouping for the calculator. Pure functions, no DOM.
// A query is split into words; every word must match the repository id (letters in order, with
// a limit on how far apart they may be) or, less strongly, the model type or format.

(function (root) {
  const SIZES = [
    ["s", "<3B", (n) => n < 3e9],
    ["m", "3–15B", (n) => n >= 3e9 && n < 15e9],
    ["l", "15–70B", (n) => n >= 15e9 && n < 70e9],
    ["xl", "70B+", (n) => n >= 70e9],
  ];
  const ARCHS = [["dense", "Dense"], ["moe", "MoE"], ["vision", "Vision"], ["hybrid", "Hybrid"]];
  const FORMATS = [["bf16", "BF16"], ["fp8", "FP8"], ["4bit", "4-bit"], ["gguf", "GGUF"]];

  const wordStart = (hay, i) => i === 0 || /[\/\-_. ]/.test(hay[i - 1]);

  // {score, ranges} or null. Ranges are [start, end) positions in `hay`.
  function matchToken(hay, token) {
    let at = hay.indexOf(token);
    if (at >= 0) {
      let best = at;
      for (let j = at; j >= 0; j = hay.indexOf(token, j + 1)) { if (wordStart(hay, j)) { best = j; break; } }
      return {
        score: 100 + token.length * 3 - best * 0.4 + (wordStart(hay, best) ? 25 : 0),
        ranges: [[best, best + token.length]],
      };
    }
    if (token.length < 3) return null;
    let found = null;
    for (let s = hay.indexOf(token[0]); s >= 0; s = hay.indexOf(token[0], s + 1)) {
      const positions = [s];
      let pos = s;
      for (let k = 1; k < token.length; k++) {
        pos = hay.indexOf(token[k], pos + 1);
        if (pos < 0) break;
        positions.push(pos);
      }
      if (positions.length < token.length) break;           // no later start can complete either
      const span = pos - s + 1;
      if (span > token.length * 2) continue;
      const score = 50 - (span - token.length) * 3 + (wordStart(hay, s) ? 10 : 0);
      if (!found || score > found.score) found = { score, positions };
    }
    if (!found) return null;
    const ranges = [];
    for (const p of found.positions) {
      const last = ranges[ranges.length - 1];
      if (last && last[1] === p) last[1] = p + 1; else ranges.push([p, p + 1]);
    }
    return { score: found.score, ranges };
  }

  function formatClass(model) {
    const f = model.native_format, q = (model.quant_method || "").toLowerCase();
    if (f === "BF16" || f === "FP16" || f === "FP32") return "bf16";
    if (f === "FP8" || f === "INT8" || q === "fp8") return "fp8";
    if (f === "MXFP4" || q === "awq" || q === "gptq") return "4bit";
    return "other";
  }

  function build(models) {
    return models.map((model) => {
      const slash = model.repo_id.indexOf("/");
      return {
        model, repo: model.repo_id, lower: model.repo_id.toLowerCase(),
        org: slash < 0 ? "" : model.repo_id.slice(0, slash), nameStart: slash + 1,
        format: formatClass(model),
        meta: `${model.model_type || ""} ${model.native_format || ""} ${model.quant_method || ""}`.toLowerCase(),
      };
    });
  }

  // `details` maps repo id -> the full record (a model record from web/data/models) once it has been loaded.
  function architecture(entry, details) {
    const d = details && details[entry.repo];
    const m = entry.model;
    const moe = d ? d.moe != null : m.is_moe;
    const hybrid = d ? (d.attention_layers || []).some((l) => l.type === "linear_or_recurrent" || l.type === "full_with_state") : m.is_hybrid;
    const vision = d ? Boolean(d.multimodal) : m.multimodal;
    if (moe === undefined && !d) return null;               // not known yet
    return { moe: Boolean(moe), hybrid: Boolean(hybrid), vision: Boolean(vision), dense: !moe && !hybrid };
  }

  function hasGguf(entry, details) {
    const d = details && details[entry.repo];
    if (d) return Object.keys(d.gguf_files || {}).length > 0;
    return entry.model.has_gguf === undefined ? null : Boolean(entry.model.has_gguf);
  }

  // filters: {orgs:Set, sizes:Set, archs:Set, formats:Set}; groups combine with AND, values within one with OR.
  function passes(entry, filters, details, skip) {
    if (!filters) return true;
    if (skip !== "orgs" && filters.orgs && filters.orgs.size && !filters.orgs.has(entry.org)) return false;
    if (skip !== "sizes" && filters.sizes && filters.sizes.size) {
      const n = entry.model.param_count;
      if (!n || ![...filters.sizes].some((id) => SIZES.find((s) => s[0] === id)[2](n))) return false;
    }
    if (skip !== "archs" && filters.archs && filters.archs.size) {
      const a = architecture(entry, details);
      if (!a || ![...filters.archs].some((id) => a[id])) return false;
    }
    if (skip !== "formats" && filters.formats && filters.formats.size) {
      const ok = [...filters.formats].some((id) => {
        if (id === "gguf") return hasGguf(entry, details) === true;
        return entry.format === id;
      });
      if (!ok) return false;
    }
    return true;
  }

  // Ranked matches: [{entry, score, ranges}] with ranges relative to the whole repo id.
  function query(entries, text, filters, details) {
    const tokens = text.toLowerCase().split(/\s+/).filter(Boolean);
    const out = [];
    for (const entry of entries) {
      if (!passes(entry, filters, details)) continue;
      let score = 0;
      const ranges = [];
      let ok = true;
      for (const token of tokens) {
        const r = matchToken(entry.lower, token);
        if (r) { score += r.score; ranges.push(...r.ranges); continue; }
        const m = matchToken(entry.meta, token) || tagMatch(entry, token, details);
        if (m) { score += m.score * 0.4; continue; }
        ok = false;
        break;
      }
      if (!ok) continue;
      if (tokens.length) {
        const name = entry.lower.slice(entry.nameStart);
        const joined = tokens.join("-");
        if (name === joined || name === tokens.join("")) score += 200;
        else if (name.startsWith(joined)) score += 40;
      }
      out.push({ entry, score, ranges: mergeRanges(ranges) });
    }
    const downloads = (r) => r.entry.model.downloads || 0;
    out.sort((a, b) => b.score - a.score || downloads(b) - downloads(a) || a.entry.repo.localeCompare(b.entry.repo));
    return out;
  }

  // Words like "moe" or "vision" match the architecture of a model, with no highlight.
  function tagMatch(entry, token, details) {
    const a = architecture(entry, details);
    if (!a) return null;
    const tags = { moe: a.moe, vision: a.vision, multimodal: a.vision, hybrid: a.hybrid, dense: a.dense };
    return Object.keys(tags).some((t) => tags[t] && t.startsWith(token)) ? { score: 60, ranges: [] } : null;
  }

  function mergeRanges(ranges) {
    const sorted = ranges.slice().sort((a, b) => a[0] - b[0]);
    const out = [];
    for (const r of sorted) {
      const last = out[out.length - 1];
      if (last && r[0] <= last[1]) last[1] = Math.max(last[1], r[1]); else out.push(r.slice());
    }
    return out;
  }

  // Text cut into [{text, hit}] by ranges, for the part [from, to) of `full`.
  function highlight(full, ranges, from, to) {
    const parts = [];
    let at = from;
    for (const [a, b] of ranges) {
      const s = Math.max(a, from), e = Math.min(b, to);
      if (e <= s) continue;
      if (s > at) parts.push({ text: full.slice(at, s), hit: false });
      parts.push({ text: full.slice(s, e), hit: true });
      at = e;
    }
    if (at < to) parts.push({ text: full.slice(at, to), hit: false });
    return parts;
  }

  // Rank used to pick the model a family row stands for: the plain one first, then instruct, base, quantized.
  const PRIMARY_ORDER = { 1: 0, 2: 1, 0: 2, 3: 3 };

  // Groups ranked matches into families. Needs Grouping.describe (grouping.js).
  function group(results, describe) {
    const groups = new Map();
    for (const r of results) {
      const d = describe(r.entry.repo);
      const key = `${d.org}/${d.family}`;
      if (!groups.has(key)) groups.set(key, { key, org: d.org, family: d.family, items: [], score: r.score });
      const g = groups.get(key);
      g.items.push({ ...r, label: d.label, rank: d.rank });
      g.score = Math.max(g.score, r.score);
    }
    const downloads = (i) => i.entry.model.downloads || 0;
    const list = [...groups.values()];
    for (const g of list) {
      g.items.sort((a, b) => PRIMARY_ORDER[a.rank] - PRIMARY_ORDER[b.rank] || downloads(b) - downloads(a) || a.entry.repo.localeCompare(b.entry.repo));
      g.primary = g.items[0];
      g.downloads = g.items.reduce((n, i) => n + downloads(i), 0);
    }
    list.sort((a, b) => b.score - a.score || b.downloads - a.downloads || a.family.localeCompare(b.family));
    return list;
  }

  // Popular: the most downloaded model of each of the most downloaded families.
  function popular(entries, describe, count) {
    const seen = new Set(), out = [];
    const sorted = entries.slice().sort((a, b) => (b.model.downloads || 0) - (a.model.downloads || 0));
    for (const entry of sorted) {
      const d = describe(entry.repo);
      if (seen.has(`${d.org}/${d.family}`) || d.rank === 3) continue;
      seen.add(`${d.org}/${d.family}`);
      out.push({ entry, name: d.name });
      if (out.length >= count) break;
    }
    return out;
  }

  // Counts per value of one filter group, with the other groups applied.
  function facetCounts(entries, group, filters, details, valueOf) {
    const counts = new Map();
    for (const entry of entries) {
      if (!passes(entry, filters, details, group)) continue;
      for (const v of valueOf(entry)) counts.set(v, (counts.get(v) || 0) + 1);
    }
    return counts;
  }

  const api = {
    SIZES, ARCHS, FORMATS, matchToken, build, query, group, popular, highlight, passes, architecture,
    hasGguf, facetCounts, formatClass,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Search = api;
})(typeof window !== "undefined" ? window : globalThis);
