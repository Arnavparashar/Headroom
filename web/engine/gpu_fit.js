// Does a model fit on 1..N of a GPU under tensor parallelism? (port of engine/gpu_fit.py)
//
// All memory is in bytes; GPU memory and overhead are given in GiB (2^30).
//     per-GPU weights + per-GPU KV + overhead <= memory_gib x 2^30 x usable_fraction

import { ceiling, contextLimits } from "./context.js";
import {
  SHARED_PARTS, kvBytes, kvElements, kvHeadCounts, modelWeightBytes, partBytes, partShare,
} from "./memory.js";
import { formatG, thousands } from "./pyfmt.js";
import { APPROXIMATE, assumption, isAvailable, merge, result, unavailable } from "./results.js";
import { GIB, withSettings } from "./settings.js";

export const FITS = "fits";
export const DOES_NOT_FIT = "does_not_fit";
export const UNAVAILABLE = "unavailable";

export const SHARED_NOTE = assumption(
  "MLA latent cache (and any indexer keys) is not split by tensor parallelism: " +
  "each GPU holds the full cache.",
);

function countFit(count, valid, reason = null, fields = {}) {
  return {
    count, valid, reason, weights: null, kv: null, overhead: null, used: null,
    budget: null, headroom: null, fits: false, ...fields,
  };
}

function fitReport(status, message, count = null, perCount = [], exactness = null, warnings = []) {
  return { status, message, count, per_count: perCount, exactness, warnings };
}

export function usableBudget(gpu, settings) {
  let fraction = settings.usable_fraction;
  if (fraction === null || fraction === undefined) fraction = gpu.usable_fraction ?? null;
  if (fraction === null) return unavailable(`usable_fraction for ${gpu.id} is not confirmed (null)`);
  return result(gpu.memory_gib * GIB * fraction, APPROXIMATE);
}

/** Why `count` GPUs cannot be used, or null if they can. */
export function tensorParallelProblem(model, count) {
  const heads = model.num_attention_heads, kvHeads = model.num_kv_heads;
  if (count === 1) return null;
  if (!heads || !kvHeads) return "head counts unknown";
  if (heads % count) return `${heads} attention heads are not divisible by ${count}`;
  for (const each of [...kvHeadCounts(model)].sort((a, b) => a - b)) {
    if (each % count && count % each) {
      return `${each} KV heads can be neither split across nor replicated over ${count} GPUs`;
    }
  }
  return null;
}

/** [budget, weights, kv elements] or the reason the fit is unavailable. */
function inputs(model, settings, gpu) {
  const budget = usableBudget(gpu, settings);
  if (!isAvailable(budget)) return [null, budget.reason];
  const weights = modelWeightBytes(model, settings.fmt, settings.include_mtp);
  if (!isAvailable(weights)) return [null, weights.reason];
  const elements = kvElements(model, settings.context_tokens);
  if (!isAvailable(elements)) return [null, elements.reason];
  return [[budget, weights, elements], null];
}

function kvPerGpu(model, settings, elements, count) {
  let total = 0.0;
  for (const p of elements.parts) {
    total += partBytes(p, settings.batch, settings.kv_bits) * partShare(model, p, count);
  }
  return total;
}

function countFitFor(model, settings, budget, weights, elements, count) {
  const problem = tensorParallelProblem(model, count);
  if (problem) return countFit(count, false, problem);
  const perWeights = weights.value / count;
  const perKv = kvPerGpu(model, settings, elements, count);
  const overhead = settings.overhead_gib_per_gpu * GIB;
  const used = perWeights + perKv + overhead;
  return countFit(count, true, null, {
    weights: perWeights, kv: perKv, overhead, used, budget: budget.value,
    headroom: budget.value - used, fits: used <= budget.value,
  });
}

export function fit(model, settings, gpu) {
  const [found, reason] = inputs(model, settings, gpu);
  if (found === null) return fitReport(UNAVAILABLE, reason);
  const [budget, weights, elements] = found;

  const perCount = gpu.allowed_counts.map((t) => countFitFor(model, settings, budget, weights, elements, t));
  const kv = kvBytes(elements, settings.batch, settings.kv_bits);
  const warnings = [...merge(weights.warnings, kv.warnings)];
  if (elements.parts.some((p) => SHARED_PARTS.includes(p.name))) warnings.push(SHARED_NOTE);
  if (Math.max(...gpu.allowed_counts) > 1) {
    warnings.push(assumption("Per-GPU weights are total / count; replicated embeddings and norms are ignored."));
  }
  warnings.push(assumption(`Runtime overhead of ${formatG(settings.overhead_gib_per_gpu)} GiB per GPU is approximate.`));

  const best = perCount.find((c) => c.fits);
  const bestCount = best ? best.count : null;
  let status, message;
  if (bestCount !== null) {
    [status, message] = [FITS, `fits on ${bestCount} x ${gpu.name}`];
  } else if (gpu.allowed_counts.length === 2 && gpu.allowed_counts[0] === 1 && gpu.allowed_counts[1] === 2) {
    [status, message] = [DOES_NOT_FIT, "does not fit on 2 GPUs"];
  } else if (gpu.multi_gpu) {
    [status, message] = [DOES_NOT_FIT, `does not fit on one node of ${Math.max(...gpu.allowed_counts)}`];
  } else {
    [status, message] = [DOES_NOT_FIT, "does not fit"];
  }
  return fitReport(status, message, bestCount, perCount, APPROXIMATE, merge(warnings));
}

function maxContextResult(value, exactness, warnings, reason, fields = {}) {
  return {
    ...result(value, exactness, warnings, reason),
    limit: null, lower_limit: null, lower_value: null, lower_kind: null, ...fields,
  };
}

function noContext(reason) {
  return maxContextResult(null, null, [], reason);
}

/**
 * Largest context that fits on `count` GPUs, up to the model's highest limit. value is capped at
 * `limit`, the highest context the model can be set to. lower_value is the same figure capped at
 * a lower limit below `limit`, if any; lower_kind says what that limit is:
 *   "default"  max_position_embeddings, where a model card says going past it needs setup
 *              (Qwen3 and YaRN)
 *   "pre-YaRN length" / "pre-scaling length"
 *              the original length, where config rope_scaling already extends it
 */
export function maxContext(model, settings, gpu, count) {
  const limits = contextLimits(model);
  const limit = ceiling(limits);
  if (!limit) return noContext("max_position_embeddings unknown");
  if (!gpu.allowed_counts.includes(count)) return noContext(`${count} is not an allowed count for ${gpu.id}`);
  const [found, reason] = inputs(model, withSettings(settings, { context_tokens: 0 }), gpu);
  if (found === null) return noContext(reason);
  const [budget, weights] = found;

  const fitsAt = (tokens) => countFitFor(model, settings, budget, weights, kvElements(model, tokens), count);

  const empty = fitsAt(0);
  if (!empty.valid) return noContext(empty.reason);
  if (!empty.fits) return noContext("weights and overhead alone exceed the usable budget");

  // Binary search: capped layers make KV size nonlinear in the context.
  let low = 0, high = limit;
  while (low < high) {
    const middle = Math.floor((low + high + 1) / 2);
    if (fitsAt(middle).fits) low = middle;
    else high = middle - 1;
  }

  let warnings = low === limit ? [assumption(`Capped at the model's limit of ${thousands(limit)}.`)] : [];
  warnings = [...warnings, ...kvElements(model, low).warnings];
  let lower = limits.native, kind = limits.native_label;
  if (model.card_context) [lower, kind] = [limits.declared, "default"];
  if (!lower || lower >= limit) lower = kind = null;
  return maxContextResult(low, APPROXIMATE, merge(warnings), null, {
    limit, lower_limit: lower, lower_value: lower === null ? null : Math.min(low, lower), lower_kind: kind,
  });
}
