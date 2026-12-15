// User-adjustable inputs shared by the fit and speed calculations (port of engine/settings.py).

import { getFormat } from "./formats.js";

export const KV_BITS = [32, 16, 8, 4];
export const GIB = 2 ** 30;
export const DEFAULT_OVERHEAD_GIB = 1.0; // approximate

/** Settings with the Python defaults; throws an Error with the Python message when invalid. */
export function makeSettings(fields = {}) {
  const s = {
    format_id: "BF16",
    context_tokens: 4096,
    batch: 1,
    kv_bits: 16,
    overhead_gib_per_gpu: DEFAULT_OVERHEAD_GIB,
    // null means "use the GPU entry's default".
    usable_fraction: null,
    include_mtp: true,
    ...fields,
  };
  getFormat(s.format_id);
  if (s.context_tokens < 0) throw new Error("context_tokens must not be negative");
  if (s.batch < 1) throw new Error("batch must be at least 1");
  if (!KV_BITS.includes(s.kv_bits)) throw new Error(`kv_bits must be one of (${KV_BITS.join(", ")})`);
  if (s.overhead_gib_per_gpu < 0) throw new Error("overhead must not be negative");
  if (s.usable_fraction !== null && !(0 < s.usable_fraction && s.usable_fraction <= 1)) {
    throw new Error("usable_fraction must be in (0, 1]");
  }
  return Object.freeze({ ...s, fmt: getFormat(s.format_id) });
}

/** A copy with some fields changed (Python's dataclasses.replace); it is validated again. */
export function withSettings(settings, changes) {
  const { fmt, ...fields } = settings;
  return makeSettings({ ...fields, ...changes });
}
