"use strict";

// Groups the model list for display: by organisation, and within one, variants of the
// same model (base, instruct, quantized) together. Pure functions, no DOM.

(function (root) {
  const BASE = new Set(["base", "pt"]);
  const INSTRUCT = new Set(["instruct", "it", "chat", "thinking"]);
  // Precision and quantization words that belong to a variant, not to the model's name.
  const PRECISION = new Set(["bf16", "fp16", "f16", "fp32"]);
  const QUANT = /^(fp[48]|nvfp[48]|mxfp[48]|int[48]|awq|gptq|gguf|mlx|qat|dynamic|bnb|\d+bit|w\d+a\d+|q\d(_[0-9a-z]+)*)$/i;

  const lower = (word) => word.toLowerCase();

  function variantKind(word) {
    const w = lower(word);
    if (BASE.has(w)) return "base";
    if (INSTRUCT.has(w)) return "instruct";
    if (PRECISION.has(w)) return "precision";
    if (QUANT.test(w)) return "quantized";
    return null;
  }

  // "Qwen3-4B-Instruct-2507-FP8" -> family "Qwen3-4B-2507", label "Instruct · FP8".
  function describe(repoId) {
    const slash = repoId.indexOf("/");
    const org = slash < 0 ? "" : repoId.slice(0, slash);
    const name = slash < 0 ? repoId : repoId.slice(slash + 1);
    const kept = [], variant = [], kinds = new Set();
    for (const word of name.split("-")) {
      const kind = variantKind(word);
      if (kind) { variant.push(word); kinds.add(kind); } else kept.push(word);
    }
    // A name made only of variant words (rare) keeps itself as its own family.
    const family = kept.length ? kept.join("-") : name;
    const rank = kinds.has("quantized") ? 3 : kinds.has("instruct") ? 2 : kinds.has("base") ? 0 : 1;
    return { org, name, family, label: variant.length ? variant.join(" · ") : "default", rank };
  }

  function formatLabel(model) {
    return model.native_format || (model.quant_method ? model.quant_method.toUpperCase() : "—");
  }

  // Every word of the query must appear in the repo id, model type or format.
  function matches(model, query) {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean);
    const text = `${model.repo_id} ${model.model_type || ""} ${formatLabel(model)}`.toLowerCase();
    return words.every((w) => text.includes(w));
  }

  const natural = (a, b) => a.localeCompare(b, "en", { numeric: true, sensitivity: "base" });

  // [{org, count, families: [{family, params, variants: [{model, label, rank}]}]}]
  function group(models) {
    const orgs = new Map();
    for (const model of models) {
      const d = describe(model.repo_id);
      if (!orgs.has(d.org)) orgs.set(d.org, new Map());
      const families = orgs.get(d.org);
      if (!families.has(d.family)) families.set(d.family, []);
      families.get(d.family).push({ model, label: d.label, rank: d.rank, name: d.name });
    }
    return [...orgs.keys()].sort(natural).map((org) => {
      const families = [...orgs.get(org)].map(([family, variants]) => ({
        family,
        params: variants.map((v) => v.model.param_count).find((n) => n) || null,
        variants: variants.sort((a, b) => a.rank - b.rank || natural(a.name, b.name)),
      })).sort((a, b) => natural(a.family, b.family));
      return { org, count: families.reduce((n, f) => n + f.variants.length, 0), families };
    });
  }

  const api = { describe, formatLabel, matches, group };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Grouping = api;
})(typeof window !== "undefined" ? window : globalThis);
