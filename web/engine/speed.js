// Decode speed CEILING. It is an upper bound, never a prediction (port of engine/speed.py).
//
// Under tensor parallelism over `count` GPUs, each GPU reads:
//     per-GPU bytes = active_params x bpw / 8 / count + its share of the KV cache
//     step time     = per-GPU bytes / per-GPU bandwidth
//     tokens/s      = B / step time          (all B sequences together)
//
// The KV share is the GPU's KV heads for normal attention (each layer group at its own
// head count), and the whole cache for MLA, which is not split. With DeepSeek Sparse
// Attention one step reads:
//     latent cache  min(context, index_topk) tokens, in every layer
//     indexer keys  all context tokens, in the layers that hold them
// Memory still stores all context tokens for both.
//
// Bandwidth is decimal (GB/s x 1e9). Perfect bandwidth use and free
// communication are assumed. There is no prefill estimate.

import { tensorParallelProblem } from "./gpu_fit.js";
import { MLA_LATENT, activeWeightBytes, kvElements, partBytes, partShare } from "./memory.js";
import { thousands } from "./pyfmt.js";
import { UPPER_BOUND, assumption, isAvailable, merge, result, unavailable } from "./results.js";

/** What a decode step reads under DeepSeek Sparse Attention, else null. */
export function sparseAttentionNote(model) {
  const mla = model.mla || {};
  if (!mla.index_head_dim || !mla.index_topk) return null;
  return assumption(
    `Sparse attention, per step: the latent cache read covers min(T, ${thousands(mla.index_topk)}) ` +
    "tokens and the indexer keys read cover all T tokens. Memory stores all T for both.",
  );
}

/**
 * KV bytes one of `count` GPUs reads in one decode step. Usually all the cache it holds. With
 * DeepSeek Sparse Attention the index keys are all scanned, but the latent cache is read only
 * for the index_topk selected tokens. Counting more than is read would break the upper bound.
 *
 * GLM-5 layers marked "shared" have no indexer and hold no indexer keys, but they do not attend
 * over every cached token: they reuse the top-k indices of the previous full layer
 * (modeling_glm_moe_dsa.py:504-507, `topk_indices = prev_topk_indices`), build the mask from
 * them (:509-514, masking_utils.py:1593-1618) and pass them to the attention
 * (`indices=topk_indices`, :527). So every layer reads min(T, index_topk) latent entries, and
 * only the layers with an indexer also scan indexer keys.
 */
export function kvBytesRead(model, settings, count = 1) {
  const elements = kvElements(model, settings.context_tokens);
  if (!isAvailable(elements)) return unavailable(elements.reason);

  const warnings = [...elements.warnings];
  let total = 0.0;
  for (const p of elements.parts) {
    let size = partBytes(p, settings.batch, settings.kv_bits) * partShare(model, p, count);
    if (p.name === MLA_LATENT && model.mla.index_head_dim) {
      const topK = model.mla.index_topk;
      if (!topK) return unavailable("record has no index_topk, so the bytes read are unknown");
      if (settings.context_tokens > topK) size *= topK / settings.context_tokens;
      warnings.push(sparseAttentionNote(model));
    }
    total += size;
  }
  return result(total, UPPER_BOUND, merge(warnings));
}

/** Tokens per second (all sequences together) that cannot be exceeded. */
export function decodeCeiling(model, settings, gpu, count = 1) {
  const weights = activeWeightBytes(model, settings.fmt);
  if (!isAvailable(weights)) return weights;
  if (!gpu.allowed_counts.includes(count)) return unavailable(`${count} is not an allowed count for ${gpu.id}`);
  const problem = tensorParallelProblem(model, count);
  if (problem) return unavailable(problem);
  const kv = kvBytesRead(model, settings, count);
  if (!isAvailable(kv)) return kv;

  const perGpu = weights.value / count + kv.value;
  if (perGpu <= 0) return unavailable("nothing is read per step");
  const tokensPerSecond = settings.batch * gpu.memory_bandwidth_gbps * 1e9 / perGpu;

  const warnings = [assumption("Ceiling only: assumes perfect bandwidth use and no communication cost.")];
  warnings.push(...kv.warnings);
  if (model.active_params_estimated) warnings.push("Active parameter count is an estimate.");
  if (model.moe && settings.batch > 1) {
    warnings.push(
      "Batched MoE: different tokens use different experts, so active parameters " +
      "are a lower bound on the weights read.",
    );
  }
  return result(tokensPerSecond, UPPER_BOUND, merge(warnings));
}
