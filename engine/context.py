"""The context lengths a model declares, supports natively and can be extended to.

Sources, in order:
  1. A model-card statement from data/context_limits.json (record["card_context"]).
     Qwen3 needs this: its config has no rope_scaling, and its
     max_position_embeddings (40,960) is above the native 32,768.
  2. config rope_scaling with original_max_position_embeddings. There the
     original length is the native limit and max_position_embeddings is already
     the extended one. For YaRN, original x factor gives that figure; for the
     llama3 type the factor is not a length multiplier.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ContextLimits:
    declared: int | None           # max_position_embeddings
    native: int | None = None
    # "native limit" when a model card states it; "pre-YaRN length" or
    # "pre-scaling length" when it is the original length in config rope_scaling.
    native_label: str | None = None
    extended: int | None = None
    method: str | None = None      # how `extended` is reached
    source: str | None = None      # where native and extended come from
    source_url: str | None = None  # the same, as a bare URL
    declared_url: str | None = None
    # Set only where a model card gives settings that must be switched on.
    setup: str | None = None
    caveat: str | None = None

    @property
    def ceiling(self) -> int | None:
        """The highest context this model can be set to."""
        return max(filter(None, (self.declared, self.extended)), default=None)


def _declared_url(model: dict) -> str | None:
    """Where max_position_embeddings was read from."""
    sources = model.get("sources") or {}
    defaulted = any("max_position_embeddings=" in w for w in model.get("warnings") or [])
    return sources.get("transformers_defaults" if defaulted else "config")


def context_limits(model: dict) -> ContextLimits:
    declared = model.get("max_position_embeddings")
    declared_url = _declared_url(model) if declared else None

    card = model.get("card_context")
    if card:
        extended = card.get("extended_context")
        method = setup = None
        if extended:
            method = f"{card['extension']} factor {card['factor']:g}"
            setup = (
                f"{card['extension']} must be enabled: rope_scaling with rope_type "
                f"{card['extension'].lower()}, factor {card['factor']:.1f}, "
                f"original_max_position_embeddings {card['native_context']}"
            )
        return ContextLimits(
            declared, card["native_context"], "native limit", extended, method,
            f"model card, {card['source_url']}", card["source_url"], declared_url,
            setup, card.get("extension_caveat"),
        )

    rope = model.get("rope_scaling") or {}
    kind = rope.get("type")
    original = rope.get("original_max_position_embeddings")
    if kind not in ("yarn", "llama3") or not original or not declared or original >= declared:
        return ContextLimits(declared, declared_url=declared_url)

    factor = rope.get("factor")
    label = "pre-scaling length" if kind == "llama3" else "pre-YaRN length"
    if kind == "llama3":
        method = "llama3 rope scaling"
    elif factor and original * factor == declared:
        method = f"YaRN factor {factor:g}"
    else:
        method = "YaRN"
    config_url = (model.get("sources") or {}).get("config")
    return ContextLimits(
        declared, original, label, declared, method, "config rope_scaling", config_url, declared_url,
    )


def context_warning(model: dict, context_tokens: int) -> str | None:
    """A warning for a context above max_position_embeddings, else None."""
    limits = context_limits(model)
    if not limits.declared or context_tokens <= limits.declared:
        return None

    if limits.setup:
        # max_position_embeddings is the default limit; going past it takes setup.
        text = (
            f"Context {context_tokens:,} exceeds the default limit of {limits.declared:,} "
            f"(max_position_embeddings). {limits.setup}."
        )
        if limits.caveat:
            text += f" The model card says {limits.caveat}."
        if context_tokens > limits.extended:
            text += " The context is above the extended limit too, so these settings are not enough."
        return text + (
            f" Native {limits.native:,} and extended {limits.extended:,} are from the "
            f"{limits.source}"
        )

    text = f"Context {context_tokens:,} exceeds max_position_embeddings {limits.declared:,}."
    if not limits.native:
        return text
    text += f" {limits.native_label[0].upper()}{limits.native_label[1:]} {limits.native:,}"
    if limits.extended:
        text += f"; extended limit {limits.extended:,} with {limits.method}"
        if limits.extended > limits.declared:
            text += ", which must be switched on"
    else:
        text += "; no extended limit is stated"
    text += f" ({limits.source})."
    if limits.extended and context_tokens > limits.extended:
        text += " The context is above the extended limit too."
    return text
