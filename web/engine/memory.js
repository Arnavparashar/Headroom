// Weight and KV-cache memory (port of engine/memory.py). `model` is one record from the data.

import { contextWarning } from "./context.js";
import { intDivide, intProduct, thousands, formatG } from "./pyfmt.js";
import {
  APPROXIMATE, EXACT, UPPER_BOUND, assumption, combine, isAvailable, merge, result, unavailable,
} from "./results.js";
import { KV_BITS } from "./settings.js";

export { KV_BITS };

// DeepSeek's inference code stores the sparse-attention index keys as FP8 with
// one float32 scale per block of 128 values, whatever the KV precision:
// https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/inference/model.py
export const INDEX_KEY_BITS = 8;
export const INDEX_SCALE_BITS = 32;
export const INDEX_SCALE_BLOCK = 128;

// How a record's indexer keys are stored (mla.index_keys).
export const INDEX_KEYS_FP8 = "fp8_scaled";       // DeepSeek V3.2, as above
export const INDEX_KEYS_AT_KV = "kv_precision";   // GLM-5: the transformers cache stores the model dtype

// Parts of a KV cache.
export const ATTENTION = "attention";            // per KV head: splits under tensor parallelism
export const MLA_LATENT = "mla_latent";          // shared by all heads: every GPU holds it all
export const INDEX_KEYS = "indexer_keys";        // likewise
export const INDEX_SCALES = "indexer_scales";    // likewise
export const SHARED_PARTS = [MLA_LATENT, INDEX_KEYS, INDEX_SCALES];

const get = (object, key, fallback = null) => (object && object[key] !== undefined ? object[key] : fallback);
// How Python's str() shows a value in an f-string.
const pyStr = (value) => (value === null || value === undefined ? "None" : String(value));
const truthy = (value) => value !== null && value !== undefined && value !== 0 && value !== false && value !== "";

export function part(name, elements, bits = null, kv_heads = null) {
  return { name, elements, bits, kv_heads };
}

/** Cached elements for one sequence. value is the sum of the parts. */
function kvElementsResult(value, exactness, warnings, reason, parts) {
  return { ...result(value, exactness, warnings, reason), parts };
}

export function weightBytes(paramCount, fmt) {
  return paramCount * fmt.bpw / 8;
}

// Bits for the tensors an MXFP4 checkpoint leaves unquantized.
const UNPACKED_BITS = { BF16: 16, F16: 16, F32: 32 };
const MXFP4_VALUES = "U8";

function mxfp4CheckpointBytes(model, fmt) {
  const dtypes = model.safetensors_dtypes || {};
  if (model.quant_method !== "mxfp4" || !(MXFP4_VALUES in dtypes)) {
    return unavailable(`${fmt.label} applies only to checkpoints published in MXFP4`);
  }
  const rest = Object.fromEntries(Object.entries(dtypes).filter(([name]) => name !== MXFP4_VALUES));
  const unknown = Object.keys(rest).filter((name) => !(name in UNPACKED_BITS)).sort();
  if (unknown.length) {
    return unavailable(`the checkpoint also holds dtypes with no known size here: ${unknown.join(", ")}`);
  }
  const packed = dtypes[MXFP4_VALUES];
  let others = 0;
  for (const [name, n] of Object.entries(rest)) others += intProduct(n, UNPACKED_BITS[name]) / 8;
  const total = weightBytes(packed, fmt) + others;
  const restCount = Object.values(rest).reduce((a, b) => a + b, 0);
  const note = assumption(
    `MXFP4 native: ${thousands(packed)} parameters at ${formatG(fmt.bpw)} bits and ` +
    `${thousands(restCount)} at their stored precision.`,
  );
  return result(total, fmt.exactness, [note]);
}

/** The real GGUF file for this format, if the scraper found one. */
function ggufFile(model, fmt) {
  return fmt.gguf ? get(model.gguf_files || {}, fmt.id) : null;
}

/** Weight bytes read per decode step. */
export function activeWeightBytes(model, fmt) {
  const active = get(model, "active_params");
  if (active === null) {
    return unavailable(`active parameters unknown: ${pyStr(get(model, "active_params_reason"))}`);
  }
  if (!fmt.native_only) {
    const file = ggufFile(model, fmt);
    if (file && truthy(model.param_count)) {
      // The file holds every expert; a decode step reads the active share of it. The file is
      // the text model only, so the share is of the parameters outside the vision encoder.
      const vision = model.vision_params || 0;
      const what = vision ? "active / language-model parameters" : "active / total parameters";
      return result(
        intDivide(BigInt(file.bytes) * BigInt(active), model.param_count - vision), APPROXIMATE,
        [assumption(`Active share of the size of ${file.file}: ${what}.`)],
      );
    }
    return result(weightBytes(active, fmt), fmt.exactness);
  }

  const whole = mxfp4CheckpointBytes(model, fmt);
  if (!isAvailable(whole)) return whole;
  if ((model.num_nextn_predict_layers || 0) > 0) {
    return unavailable("MTP weights cannot be separated by dtype in an MXFP4 checkpoint");
  }
  // What a step skips: inactive experts (MXFP4) and the untied input embedding (stored as is).
  const embedding = model.input_embedding_params || 0;
  if (truthy(model.vision_params)) {
    return unavailable("a vision encoder inside an MXFP4 checkpoint is not modelled");
  }
  const embeddingBits = get(UNPACKED_BITS, model.input_embedding_dtype);
  if (embedding && embeddingBits === null) {
    return unavailable(`input embedding stored as ${pyStr(model.input_embedding_dtype)} has no known size here`);
  }
  const inactive = model.param_count - active - embedding;
  if (!(0 <= inactive && inactive <= model.safetensors_dtypes[MXFP4_VALUES])) {
    return unavailable("inactive weights do not fit inside the MXFP4 part");
  }
  const skipped = weightBytes(inactive, fmt) + (embedding ? intProduct(embedding, embeddingBits) / 8 : 0);
  return result(whole.value - skipped, fmt.exactness, whole.warnings);
}

/** Weight memory for a model record, or why it cannot be computed. */
export function modelWeightBytes(model, fmt, includeMtp = true) {
  let total = get(model, "param_count");
  if (total === null) return unavailable(`parameter count unknown: ${pyStr(get(model, "param_count_reason"))}`);
  if (model.param_count_reliable !== true) {
    return unavailable(`parameter count is not reliable: ${pyStr(get(model, "param_count_reason"))}`);
  }

  const file = ggufFile(model, fmt);
  if (file) {
    // A cited real file. Its size is exact for the file, but loading it adds a few runtime
    // buffers and the file also holds the header and the tokenizer, so it is approximate.
    const note = assumption(
      `Real size of ${file.file} in ${file.repo}` +
      `${file.shards > 1 ? " (" + file.shards + " parts)" : ""}: ` +
      "the text model only. Vision encoders and MTP weights are separate files and are not counted; " +
      "the multi-token-prediction switch has no effect.",
    );
    return result(file.bytes, APPROXIMATE, [note], null, { ...file });
  }

  const warnings = [...(model.warnings || [])];
  let exactness = fmt.exactness;
  const mtp = get(model, "mtp_params");
  if (fmt.gguf) {
    warnings.push(
      `No ${fmt.label} file of this model was found on Hugging Face, so the size is the format's ` +
      `average of ${formatG(fmt.bpw)} bits per weight. Measured GGUF files were all larger, by up to about ` +
      "15% for hybrid and large-vocabulary models.",
    );
  }

  if (!includeMtp && get(model, "num_nextn_predict_layers") === null) {
    // Excluding could only lower the figure.
    exactness = combine(exactness, UPPER_BOUND);
    warnings.push(
      "It is unknown whether this architecture has MTP weights; " +
      "include_mtp=false was not applied.",
    );
  }
  if ((model.num_nextn_predict_layers || 0) > 0 && mtp !== 0) {  // 0: none are stored
    if (includeMtp) {
      const size = truthy(mtp) ? `${thousands(mtp)} ` : "";
      warnings.push(assumption(`Weight memory includes ${size}MTP weights.`));
    } else if (mtp === null) {
      return unavailable("MTP weights could not be measured, so they cannot be excluded");
    } else {
      total -= mtp;
      warnings.push(assumption(`Weight memory excludes ${thousands(mtp)} MTP weights.`));
    }
  }

  // A native FP8 checkpoint keeps some tensors at higher precision.
  const dtypes = model.safetensors_dtypes || {};
  if (fmt.id === "FP8" && model.quant_method === "fp8") {
    let higher = 0;
    for (const [name, n] of Object.entries(dtypes)) if (!name.startsWith("F8")) higher += n;
    if (higher) {
      exactness = APPROXIMATE;
      warnings.push(
        `The checkpoint stores ${thousands(higher)} parameters above 8 bits; ` +
        "a uniform 8 bits is assumed here.",
      );
    }
  }

  if (fmt.native_only) {
    if (total !== model.param_count) {
      return unavailable("MTP weights cannot be separated by dtype in an MXFP4 checkpoint");
    }
    const mixed = mxfp4CheckpointBytes(model, fmt);
    if (!isAvailable(mixed)) return mixed;
    return result(mixed.value, combine(exactness, mixed.exactness), merge(warnings, mixed.warnings));
  }

  return result(weightBytes(total, fmt), exactness, merge(warnings));
}

export const FIXED_STATE_NOTE = "Linear-attention/recurrent layers have a fixed-size state that is not included.";

export const INDEX_AT_KV_NOTE = assumption(
  "Indexer keys are sized at the KV precision, as the transformers cache stores them; " +
  "a serving engine may store them in FP8, so this is an upper bound.",
);

function noKv(reason) {
  return kvElementsResult(null, null, [], reason, []);
}

/** Total cached elements for one sequence, summed layer by layer. */
export function kvElements(model, contextTokens) {
  if (contextTokens < 0) throw new Error("context_tokens must not be negative");
  const layers = get(model, "attention_layers");
  if (layers === null) return noKv("attention layout unavailable: the record has none");

  const attention = new Map();  // KV head count -> cached elements
  let latent = 0, indexKeys = 0, indexScales = 0;
  let indexBits = null;  // null: the indexer keys follow the KV precision
  let exactness = EXACT;
  const warnings = [];

  for (let number = 0; number < layers.length; number++) {
    const layer = layers[number];
    const kind = layer.type;
    if (["full", "sliding", "chunked", "full_with_state"].includes(kind)) {
      // Layers may override the model's head count and size (Gemma 4 full layers).
      const heads = get(layer, "num_kv_heads", model.num_kv_heads);
      const headsDim = heads * get(layer, "head_dim", model.head_dim);
      let tokens = contextTokens;
      if (kind === "sliding") {
        tokens = Math.min(tokens, layer.window_size);
      } else if (kind === "chunked") {
        tokens = Math.min(tokens, layer.chunk_size);
        exactness = APPROXIMATE;
        warnings.push(assumption("Chunked-attention layers are approximated as capped at the chunk size."));
      }
      attention.set(heads, (attention.get(heads) || 0) + intProduct(2, headsDim, tokens));  // keys and values
      if (kind === "full_with_state") {
        // Falcon-H1: full attention plus a Mamba mixer in the same layer. The KV part is
        // exact for the layer, but the fixed state is left out, as for Granite 4.0-H.
        exactness = APPROXIMATE;
        warnings.push(FIXED_STATE_NOTE);
      }
    } else if (kind === "mla") {
      const mla = get(model, "mla");
      if (!mla) return noKv(`layer ${number} is MLA but the record has no MLA sizes`);
      latent += (mla.kv_lora_rank + mla.qk_rope_head_dim) * contextTokens;
      if (truthy(mla.index_head_dim) && get(layer, "has_indexer", true)) {
        const style = get(mla, "index_keys");
        if (style !== INDEX_KEYS_FP8 && style !== INDEX_KEYS_AT_KV) {
          return noKv(`layer ${number} has indexer keys but the record does not say how they are stored`);
        }
        indexKeys += mla.index_head_dim * contextTokens;
        if (style === INDEX_KEYS_FP8) {
          indexBits = INDEX_KEY_BITS;
          indexScales += Math.floor(mla.index_head_dim / INDEX_SCALE_BLOCK) * contextTokens;
        } else {
          exactness = combine(exactness, UPPER_BOUND);
          warnings.push(INDEX_AT_KV_NOTE);
        }
      }
    } else if (kind === "no_cache") {
      continue;  // a layer with no attention state (Nemotron-H MoE/MLP, Gemma 4 KV reuse)
    } else if (kind === "linear_or_recurrent") {
      exactness = APPROXIMATE;
      warnings.push(FIXED_STATE_NOTE);
    } else {
      return noKv(`layer ${number} has unknown attention type: ${pyStr(get(layer, "reason"))}`);
    }
  }

  const over = contextWarning(model, contextTokens);
  if (over) warnings.push(over);

  const parts = [
    ...[...attention.entries()].sort((a, b) => a[0] - b[0]).map(([heads, elements]) => part(ATTENTION, elements, null, heads)),
    part(MLA_LATENT, latent),
    part(INDEX_KEYS, indexKeys, indexBits),
    part(INDEX_SCALES, indexScales, INDEX_SCALE_BITS),
  ].filter((p) => p.elements);
  return kvElementsResult(parts.reduce((sum, p) => sum + p.elements, 0), exactness, merge(warnings), null, parts);
}

/**
 * Fraction of a per-head KV cache one of `count` GPUs holds: kv_heads / count heads each, and
 * at least one when heads are replicated. kvHeads is the part's own head count; the model's if
 * not given.
 */
export function headShare(model, count, kvHeads = null) {
  kvHeads = truthy(kvHeads) ? kvHeads : model.num_kv_heads;
  return Math.max(1, kvHeads / count) / kvHeads;
}

/** Every KV head count the model's attention layers use. */
export function kvHeadCounts(model) {
  const counts = new Set([model.num_kv_heads]);
  for (const layer of model.attention_layers || []) {
    if (truthy(layer.num_kv_heads)) counts.add(layer.num_kv_heads);
  }
  return counts;
}

/** Fraction of `part` one of `count` GPUs holds: heads split, shared parts whole. */
export function partShare(model, p, count) {
  if (SHARED_PARTS.includes(p.name)) return 1.0;
  return headShare(model, count, p.kv_heads);
}

export function partBytes(p, batch, kvBits) {
  return intProduct(p.elements, batch, truthy(p.bits) ? p.bits : kvBits) / 8;
}

export function kvBytes(elements, batch = 1, kvBits = 16) {
  if (batch < 1) throw new Error("batch must be at least 1");
  if (!KV_BITS.includes(kvBits)) throw new Error(`kv_bits must be one of (${KV_BITS.join(", ")})`);
  if (!isAvailable(elements)) return unavailable(elements.reason, elements.warnings);

  let exactness = elements.exactness, warnings = elements.warnings;
  if (kvBits < 16) {
    exactness = combine(exactness, APPROXIMATE);
    warnings = merge(warnings, ["Scale/zero-point overhead of a quantized KV cache is not modeled."]);
  }
  const total = elements.parts.reduce((sum, p) => sum + partBytes(p, batch, kvBits), 0);
  return result(total, exactness, warnings);
}
