// Turn an estimate request into a response (port of api/estimate.py and the request checks of
// api/schemas.py). All calculation is in the other modules of this folder.
//
// The response has the same shape the API sent, so the page reads it unchanged.

import { ceiling, contextLimits, contextWarning } from "./context.js";
import { EMBEDDING_NOTE, FORMAT_LIST, FORMATS, nativeFormat } from "./formats.js";
import { DOES_NOT_FIT, FITS, UNAVAILABLE, fit, maxContext } from "./gpu_fit.js";
import { kvBytes, kvElements, modelWeightBytes, partBytes } from "./memory.js";
import { thousands } from "./pyfmt.js";
import { combine, isAvailable, merge, result, unavailable } from "./results.js";
import { DEFAULT_OVERHEAD_GIB, GIB, KV_BITS, makeSettings } from "./settings.js";
import { decodeCeiling, sparseAttentionNote } from "./speed.js";

export const INVALID_COUNT = "invalid_count";

const REQUEST_FIELDS = [
  "model_id", "context_tokens", "batch", "weight_format", "kv_bits", "overhead_gib_per_gpu",
  "gpu_id", "gpu_count", "usable_fraction", "include_mtp",
];

/**
 * A request the engine refuses. `problems` lists "field: reason" strings. `status` is what the
 * API answered: 422 for a request that is not valid, 404 for a model or GPU that does not exist.
 */
export class RequestError extends Error {
  constructor(problems, status = 422) {
    super(problems.join("; "));
    this.name = "RequestError";
    this.problems = problems;
    this.status = status;
  }
}

const isInteger = (v) => typeof v === "number" && Number.isInteger(v);
const isNumber = (v) => typeof v === "number" && Number.isFinite(v);

/** The checks of the API's EstimateRequest. Returns the request with its defaults filled in. */
export function normalizeRequest(body) {
  const problems = [];
  for (const key of Object.keys(body || {})) {
    if (!REQUEST_FIELDS.includes(key)) problems.push(`${key}: unknown field`);
  }
  const r = {
    model_id: body.model_id,
    context_tokens: body.context_tokens,
    batch: body.batch === undefined ? 1 : body.batch,
    weight_format: body.weight_format,
    kv_bits: body.kv_bits === undefined ? 16 : body.kv_bits,
    overhead_gib_per_gpu: body.overhead_gib_per_gpu === undefined ? DEFAULT_OVERHEAD_GIB : body.overhead_gib_per_gpu,
    gpu_id: body.gpu_id === undefined ? null : body.gpu_id,
    gpu_count: body.gpu_count === undefined ? null : body.gpu_count,
    usable_fraction: body.usable_fraction === undefined ? null : body.usable_fraction,
    include_mtp: body.include_mtp === undefined ? true : body.include_mtp,
  };
  if (typeof r.model_id !== "string") problems.push("model_id: must be a string");
  if (!isInteger(r.context_tokens) || r.context_tokens < 0 || r.context_tokens > 1_000_000_000) {
    problems.push("context_tokens: must be a whole number from 0 to 1,000,000,000");
  }
  if (!isInteger(r.batch) || r.batch < 1 || r.batch > 1_000_000) {
    problems.push("batch: must be a whole number from 1 to 1,000,000");
  }
  if (typeof r.weight_format !== "string" || !Object.prototype.hasOwnProperty.call(FORMATS, r.weight_format)) {
    problems.push(`weight_format: unknown weight format; use one of ${FORMAT_LIST.map((f) => f.id).join(", ")}`);
  }
  if (!KV_BITS.includes(r.kv_bits)) problems.push(`kv_bits: must be one of ${KV_BITS.join(", ")}`);
  if (!isNumber(r.overhead_gib_per_gpu) || r.overhead_gib_per_gpu < 0 || r.overhead_gib_per_gpu > 1_000_000) {
    problems.push("overhead_gib_per_gpu: must be a number from 0 to 1,000,000");
  }
  if (r.gpu_id !== null && typeof r.gpu_id !== "string") problems.push("gpu_id: must be a string");
  if (r.gpu_count !== null && (!isInteger(r.gpu_count) || r.gpu_count < 1)) {
    problems.push("gpu_count: must be a whole number of at least 1");
  }
  if (r.usable_fraction !== null && (!isNumber(r.usable_fraction) || !(r.usable_fraction > 0 && r.usable_fraction <= 1))) {
    problems.push("usable_fraction: must be above 0 and at most 1");
  }
  if (typeof r.include_mtp !== "boolean") problems.push("include_mtp: must be true or false");
  for (const key of ["gpu_count", "usable_fraction"]) {
    if (r[key] !== null && r.gpu_id === null) problems.push(`${key}: needs gpu_id`);
  }
  if (problems.length) throw new RequestError(problems);
  return r;
}

/** The context limits of a model, in the shape of the API's ContextLimits. */
export function limitsFor(model) {
  const l = contextLimits(model);
  return {
    native: l.native ? { tokens: l.native, source_url: l.source_url, label: l.native_label } : null,
    default: l.declared ? { tokens: l.declared, source_url: l.declared_url } : null,
    extended: l.extended ? { tokens: l.extended, source_url: l.source_url, method: l.method } : null,
  };
}

/** A model record with what the API added to it: context_limits and native_format. */
export function modelDetail(record) {
  return { ...record, context_limits: limitsFor(record), native_format: nativeFormat(record) };
}

/** The formats the page offers, as the API listed them. */
export function formatsInfo() {
  return {
    formats: FORMAT_LIST.map((f) => ({
      id: f.id, label: f.label, bpw: f.bpw, exactness: f.exactness, native_only: f.native_only,
    })),
    kv_bits: [...KV_BITS],
    default_kv_bits: 16,
    default_overhead_gib_per_gpu: DEFAULT_OVERHEAD_GIB,
    embedding_note: EMBEDDING_NOTE,
  };
}

const labels = (r) => ({ exactness: r.exactness, warnings: r.warnings, reason: r.reason });
const sizeFigure = (r) => ({ bytes: r.value, ...labels(r) });
const gib = (value) => (value === null ? null : value / GIB);

function usage(entry) {
  return {
    count: entry.count, valid: entry.valid, reason: entry.reason, fits: entry.fits,
    weights_gib: gib(entry.weights), kv_gib: gib(entry.kv), overhead_gib: gib(entry.overhead),
    used_gib: gib(entry.used), budget_gib: gib(entry.budget), headroom_gib: gib(entry.headroom),
  };
}

/** One row. `chosen` is the requested GPU count, already known to be allowed. */
function gpuFit(model, settings, gpu, chosen) {
  const report = fit(model, settings, gpu);
  let { status, message } = report;
  let usages = report.per_count.map(usage);

  const count = chosen || report.count;
  const found = usages.find((u) => u.count === count) || null;
  if (chosen !== null) {
    usages = found ? [found] : [];
    if (report.status !== UNAVAILABLE) {
      if (!found.valid) [status, message] = [INVALID_COUNT, found.reason];
      else if (found.fits) [status, message] = [FITS, `fits on ${chosen} x ${gpu.name}`];
      else [status, message] = [DOES_NOT_FIT, `does not fit on ${chosen} x ${gpu.name}`];
    }
  }

  let context = null, noContext, speed;
  if (report.status === UNAVAILABLE) {
    noContext = speed = unavailable(report.message);
  } else if (count === null) {
    noContext = unavailable(
      `no GPU count fits at ${thousands(settings.context_tokens)} tokens; send gpu_id and ` +
      "gpu_count to get the largest context for a given count",
    );
    speed = unavailable("not computed: the model does not fit");
  } else {
    context = maxContext(model, settings, gpu, count);
    speed = found.fits
      ? decodeCeiling(model, settings, gpu, count)
      : unavailable("not computed: the model does not fit at this count");
  }

  const fraction = settings.usable_fraction;
  const figure = context || noContext;
  return {
    gpu_id: gpu.id,
    name: gpu.name,
    category: gpu.category,
    memory_gib: gpu.memory_gib,
    memory_bandwidth_gbps: gpu.memory_bandwidth_gbps,
    usable_fraction: fraction === null ? gpu.usable_fraction : fraction,
    status,
    message,
    exactness: report.exactness,
    warnings: report.warnings,
    min_count: report.count,
    count,
    usage: found,
    counts: usages,
    max_context: {
      tokens: context ? context.value : null,
      limit: context ? context.limit : null,
      lower_limit: context ? context.lower_limit : null,
      lower_tokens: context ? context.lower_value : null,
      lower_kind: context ? context.lower_kind : null,
      ...labels(figure),
    },
    decode_ceiling: { tokens_per_second: speed.value, ...labels(speed) },
  };
}

/**
 * The estimate for one model on the given GPUs. `request` is the output of normalizeRequest.
 * Returns the API's EstimateResponse.
 */
export function estimate(model, gpus, request) {
  const settings = makeSettings({
    format_id: request.weight_format,
    context_tokens: request.context_tokens,
    batch: request.batch,
    kv_bits: request.kv_bits,
    overhead_gib_per_gpu: request.overhead_gib_per_gpu,
    usable_fraction: request.usable_fraction,
    include_mtp: request.include_mtp,
  });
  const weights = modelWeightBytes(model, settings.fmt, settings.include_mtp);
  const elements = kvElements(model, settings.context_tokens);
  const kv = kvBytes(elements, settings.batch, settings.kv_bits);

  const missing = [["weights", weights], ["KV cache", kv]]
    .filter(([, r]) => !isAvailable(r))
    .map(([name, r]) => `${name}: ${r.reason}`);
  const total = missing.length
    ? unavailable(missing.join("; "))
    : result(weights.value + kv.value, combine(weights.exactness, kv.exactness), merge(weights.warnings, kv.warnings));

  const over = contextWarning(model, settings.context_tokens);
  const notes = [over, sparseAttentionNote(model)].filter((n) => n);
  const parts = isAvailable(kv) ? elements.parts : [];
  return {
    model_id: model.repo_id,
    settings: request,
    context: { ...limitsFor(model), requested: settings.context_tokens, warning: over },
    warnings: merge(notes, model.warnings),
    weights: { bytes: weights.value, source: weights.source, ...labels(weights) },
    kv: {
      bytes: kv.value,
      ...labels(kv),
      parts: parts.map((p) => ({
        name: p.name,
        elements_per_sequence: p.elements,
        bits: p.bits || settings.kv_bits,
        bytes: partBytes(p, settings.batch, settings.kv_bits),
      })),
    },
    total: sizeFigure(total),
    fit: gpus.map((gpu) => gpuFit(model, settings, gpu, request.gpu_count)),
  };
}

/**
 * What the API's POST /api/estimate did: check the request, find the GPU, answer for it or for
 * every GPU in `gpus` (a list of GPU records). `model` is the model's record, or null when there
 * is none (a 404).
 */
export function estimateRequest(model, gpus, body) {
  const request = normalizeRequest(body);
  if (!model) throw new RequestError([`unknown model ${JSON.stringify(request.model_id)}`], 404);
  let chosen = gpus;
  if (request.gpu_id !== null) {
    const found = gpus.find((g) => g.id === request.gpu_id);
    if (!found) throw new RequestError([`unknown GPU '${request.gpu_id}'`], 404);
    chosen = [found];
    if (request.gpu_count !== null && !found.allowed_counts.includes(request.gpu_count)) {
      throw new RequestError([`gpu_count for ${request.gpu_id} must be one of [${found.allowed_counts.join(", ")}]`]);
    }
  }
  return estimate(model, chosen, request);
}
