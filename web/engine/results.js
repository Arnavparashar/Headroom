// The value objects every engine function returns (port of engine/results.py).
//
// Field names are the Python ones (snake_case) on purpose: tests/vectors.json holds the Python
// engine's output and the JavaScript output is compared with it field by field.

export const EXACT = "exact";
export const APPROXIMATE = "approximate";
export const UPPER_BOUND = "upper_bound";
// A table-based GGUF weight size when no real file is known. The measured files were all larger
// than the table figure, but five samples do not make it a guaranteed bound.
export const LOWER_ESTIMATE = "lower_estimate";

// What a message is for. A warning says a figure may be off or needs action; an assumption
// says how the figure was worked out. The engine tags every message it writes; a plain string
// (such as a note stored in a model record) is a warning.
export const WARNING = "warning";
export const ASSUMPTION = "assumption";

/** A message: {text, kind}. */
export function message(text, kind = WARNING) {
  return { text, kind };
}

export function assumption(text) {
  return message(text, ASSUMPTION);
}

/** A plain string (a note from a model record) is a warning; a message is returned as it is. */
export function asMessage(item) {
  return typeof item === "string" ? message(item, WARNING) : item;
}

/**
 * A number with its exactness and caveats. value is null when the figure is unavailable;
 * `reason` then says why. `source` is where a figure comes from, when it is a cited file.
 */
export function result(value, exactness = null, warnings = [], reason = null, source = null) {
  return { value, exactness, warnings: warnings.map(asMessage), reason, source };
}

export const isAvailable = (r) => r.value !== null && r.value !== undefined;

export function unavailable(reason, warnings = []) {
  return result(null, null, warnings, reason);
}

/**
 * A figure built from several is only exact if all of them are. Approximate wins. A lower
 * estimate and an upper bound together say nothing about the direction, so they are approximate;
 * either alone stays, and both beat exact.
 */
export function combine(...exactness) {
  if (exactness.includes(APPROXIMATE) || (exactness.includes(LOWER_ESTIMATE) && exactness.includes(UPPER_BOUND))) {
    return APPROXIMATE;
  }
  for (const label of [LOWER_ESTIMATE, UPPER_BOUND]) {
    if (exactness.includes(label)) return label;
  }
  return EXACT;
}

/** Concatenate message groups, dropping repeats (by text, first kept) and keeping order. */
export function merge(...groups) {
  const seen = new Map();
  for (const group of groups) {
    for (const item of group) {
      const m = asMessage(item);
      if (!seen.has(m.text)) seen.set(m.text, m);
    }
  }
  return [...seen.values()];
}
