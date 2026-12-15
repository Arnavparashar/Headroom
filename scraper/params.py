"""Parameter-count reliability and the active-parameter estimate. No network access."""

import math
import re

# The Hub's safetensors.total already counts logical (unpacked) parameters for
# these. Checked 2026-12-14: an AWQ and a GPTQ repo matched their unquantized
# originals exactly, and gpt-oss-20b (mxfp4) matched its expert weight shapes.
HUB_UNPACKS = {"awq", "gptq", "mxfp4"}
# compressed-tensors formats that store one value per element.
UNPACKED_CT_FORMATS = {"float-quantized", "naive-quantized", "int-quantized"}
# Warn when the estimate and an "A3B"-style name differ by more than this.
NAME_TOLERANCE = 0.15


def quantization_info(config: dict) -> tuple[str | None, bool, str | None]:
    """Return (quant_method, is the Hub parameter count reliable, warning)."""
    quant = config.get("quantization_config")
    if not quant:
        if config.get("quantization"):  # MLX-style packed checkpoints
            return "mlx", False, "Packed 'quantization' block in config: parameter count not verified."
        return None, True, None

    method = str(quant.get("quant_method") or "unspecified").lower()
    if method == "fp8":
        return method, True, None
    if method == "compressed-tensors":
        fmt = str(quant.get("format") or "unspecified").lower()
        if fmt in UNPACKED_CT_FORMATS:
            return method, True, None
        return method, False, f"compressed-tensors format {fmt!r}: parameter count not verified."
    if method in HUB_UNPACKS:
        return method, True, (
            f"{method} checkpoint: parameter count is the Hub's unpacked total, "
            "derived by Hugging Face rather than read from tensor shapes."
        )
    if method == "bitsandbytes":
        return method, False, (
            "bitsandbytes checkpoint: the Hub total also scales up quantization "
            "metadata tensors and overcounts."
        )
    return method, False, f"Quantization method {method!r}: parameter count not verified."


_LM_HEAD = re.compile(r"(^|\.)lm_head\.weight$")
_INPUT_EMBEDDING = re.compile(r"(^|\.)(embed_tokens|wte|word_embeddings)\.weight$")
# GPT-2 causal-mask buffers. transformers 5.27.1 lists them in
# GPT2PreTrainedModel._keys_to_ignore_on_load_unexpected, so they are never loaded.
_GPT2_MASK = re.compile(r"\.(attn|crossattention)\.(bias|masked_bias)$")


def needs_tensor_headers(model_type: str | None, tie: bool | None) -> bool:
    """Whether the Hub's parameter total could include tensors that are never loaded."""
    return model_type == "gpt2" or tie is not False


def unloaded_tensors(model_type: str | None, tie: bool | None, tensors: dict) -> tuple[dict, list[str]]:
    """Tensors counted in the safetensors total that are not loaded as weights.

    tensors maps name -> (dtype, shape). tie is config.json's tie_word_embeddings,
    None if the config does not say. Returns ({dtype: element count}, warnings).
    """
    excluded: dict[str, int] = {}
    warnings: list[str] = []

    def drop(name: str) -> int:
        dtype, shape = tensors[name]
        excluded[dtype] = excluded.get(dtype, 0) + math.prod(shape)
        return math.prod(shape)

    if model_type == "gpt2":
        dropped = sum(drop(name) for name in tensors if _GPT2_MASK.search(name))
        if dropped:
            warnings.append(
                f"{dropped:,} values in the checkpoint are causal-mask buffers that are "
                "not loaded; they are not counted."
            )

    head = next((n for n in tensors if _LM_HEAD.search(n)), None)
    embedding = next((n for n in tensors if _INPUT_EMBEDDING.search(n)), None)
    if head and embedding and list(tensors[head][1]) == list(tensors[embedding][1]):
        if tie is True:
            warnings.append(
                f"The checkpoint stores lm_head.weight ({drop(head):,} values) but the config "
                "ties it to the input embedding; it is counted once."
            )
        elif tie is None:
            warnings.append(
                "The checkpoint stores lm_head.weight at the embedding's shape and config.json "
                "does not say whether they are tied; both are counted."
            )
    return excluded, warnings


def active_params(
    total: int | None,
    reliable: bool | None,
    fields: dict | None,
    mtp_params: int | None,
) -> tuple[int | None, bool, str | None]:
    """Return (active parameters, is it an estimate, reason when null).

    active = (total - MTP params)
             - (experts - experts_per_token)
               * 3 * hidden_size * expert_intermediate_size * moe_layers
    The 3 is the gate, up and down projections.
    """
    if total is None:
        return None, False, "parameter count unknown"
    if fields is None:
        return None, False, "config not available or not understood, so MoE status is unknown"
    if reliable is not True:
        return None, False, "parameter count is not reliable"

    base, estimated = total, False
    if fields["num_nextn_predict_layers"] > 0:
        if mtp_params is None:
            return None, False, "MTP weights could not be measured"
        base, estimated = total - mtp_params, True

    moe = fields["moe"]
    if moe is None:
        return base, estimated, None

    inactive = (
        (moe["num_experts"] - moe["experts_per_token"])
        * 3
        * fields["hidden_size"]
        * moe["expert_intermediate_size"]
        * moe["num_moe_layers"]
    )
    if inactive >= base:
        return None, False, "formula gives a non-positive result for this config"
    return base - inactive, True, None


def name_check(repo_id: str, active: int | None) -> str | None:
    """Warn if a name like 'Qwen3-30B-A3B' disagrees with the estimate."""
    match = re.search(r"(?<![A-Za-z0-9.])A(\d+(?:\.\d+)?)B(?![A-Za-z0-9])", repo_id.split("/")[-1])
    if not match or active is None:
        return None
    named = float(match.group(1)) * 1e9
    if not named or abs(active - named) / named <= NAME_TOLERANCE:
        return None
    return (
        f"Estimated active parameters ({active / 1e9:.2f}B) differ by more than "
        f"{NAME_TOLERANCE:.0%} from the {match.group(0)} in the model name."
    )
