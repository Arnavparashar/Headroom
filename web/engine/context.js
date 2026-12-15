// The context lengths a model declares, supports natively and can be extended to
// (port of engine/context.py).
//
// Sources, in order:
//   1. A model-card statement from data/context_limits.json (record.card_context).
//      Qwen3 needs this: its config has no rope_scaling, and its
//      max_position_embeddings (40,960) is above the native 32,768.
//   2. config rope_scaling with original_max_position_embeddings. There the
//      original length is the native limit and max_position_embeddings is already
//      the extended one. For YaRN, original x factor gives that figure; for the
//      llama3 type the factor is not a length multiplier.

import { formatG, fixedHalfEven, thousands } from "./pyfmt.js";

const orNull = (value) => (value === undefined ? null : value);

function limits(declared, fields = {}) {
  return {
    declared,
    native: null,
    native_label: null,
    extended: null,
    method: null,
    source: null,
    source_url: null,
    declared_url: null,
    setup: null,
    caveat: null,
    ...fields,
  };
}

/** The highest context this model can be set to. */
export function ceiling(l) {
  const known = [l.declared, l.extended].filter((n) => n);
  return known.length ? Math.max(...known) : null;
}

/** Where max_position_embeddings was read from. */
function declaredUrl(model) {
  const sources = model.sources || {};
  const defaulted = (model.warnings || []).some((w) => w.includes("max_position_embeddings="));
  return orNull(sources[defaulted ? "transformers_defaults" : "config"]);
}

export function contextLimits(model) {
  const declared = orNull(model.max_position_embeddings);
  const declaredFrom = declared ? declaredUrl(model) : null;

  const card = model.card_context;
  if (card) {
    const extended = orNull(card.extended_context);
    let method = null, setup = null;
    if (extended) {
      method = `${card.extension} factor ${formatG(card.factor)}`;
      setup =
        `${card.extension} must be enabled: rope_scaling with rope_type ` +
        `${card.extension.toLowerCase()}, factor ${fixedHalfEven(card.factor, 1)}, ` +
        `original_max_position_embeddings ${card.native_context}`;
    }
    return limits(declared, {
      native: card.native_context, native_label: "native limit", extended, method,
      source: `model card, ${card.source_url}`, source_url: card.source_url, declared_url: declaredFrom,
      setup, caveat: orNull(card.extension_caveat),
    });
  }

  const rope = model.rope_scaling || {};
  const kind = orNull(rope.type);
  const original = orNull(rope.original_max_position_embeddings);
  if (!["yarn", "llama3"].includes(kind) || !original || !declared || original >= declared) {
    return limits(declared, { declared_url: declaredFrom });
  }

  const factor = orNull(rope.factor);
  const label = kind === "llama3" ? "pre-scaling length" : "pre-YaRN length";
  let method;
  if (kind === "llama3") method = "llama3 rope scaling";
  else if (factor && original * factor === declared) method = `YaRN factor ${formatG(factor)}`;
  else method = "YaRN";
  const configUrl = orNull((model.sources || {}).config);
  return limits(declared, {
    native: original, native_label: label, extended: declared, method,
    source: "config rope_scaling", source_url: configUrl, declared_url: declaredFrom,
  });
}

/** A warning for a context above max_position_embeddings, else null. */
export function contextWarning(model, contextTokens) {
  const l = contextLimits(model);
  if (!l.declared || contextTokens <= l.declared) return null;

  if (l.setup) {
    // max_position_embeddings is the default limit; going past it takes setup.
    let text =
      `Context ${thousands(contextTokens)} exceeds the default limit of ${thousands(l.declared)} ` +
      `(max_position_embeddings). ${l.setup}.`;
    if (l.caveat) text += ` The model card says ${l.caveat}.`;
    if (contextTokens > l.extended) {
      text += " The context is above the extended limit too, so these settings are not enough.";
    }
    return text +
      ` Native ${thousands(l.native)} and extended ${thousands(l.extended)} are from the ` +
      `${l.source}`;
  }

  let text = `Context ${thousands(contextTokens)} exceeds max_position_embeddings ${thousands(l.declared)}.`;
  if (!l.native) return text;
  text += ` ${l.native_label[0].toUpperCase()}${l.native_label.slice(1)} ${thousands(l.native)}`;
  if (l.extended) {
    text += `; extended limit ${thousands(l.extended)} with ${l.method}`;
    if (l.extended > l.declared) text += ", which must be switched on";
  } else {
    text += "; no extended limit is stated";
  }
  text += ` (${l.source}).`;
  if (l.extended && contextTokens > l.extended) text += " The context is above the extended limit too.";
  return text;
}
