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
        # DeepSeek V4 keeps its experts in a packed 4-bit dtype inside int8 tensors
        # (config.json "expert_dtype": "fp4"), so the Hub's element count is not a
        # parameter count. transformers moves the key into quantization_config.
        experts = str(config.get("expert_dtype") or quant.get("expert_dtype") or "fp8").lower()
        if experts != "fp8":
            return method, False, (
                f"fp8 checkpoint with expert_dtype {experts!r}: experts are stored packed, "
                "so the Hub's tensor element count is not a parameter count."
            )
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
# Names the active-parameter rule looks for (found in the 1,047 repositories of data/models.json).
# Nemotron-H calls its input embedding backbone.embeddings.weight. A "layers.N." tensor belongs to
# a multi-token-prediction layer, which has its own count (mtp_params).
_DECODE_EMBEDDING = re.compile(r"(^|\.)(embed_tokens|wte|word_embeddings|embeddings)\.weight$")
# GPT-2 causal-mask buffers. transformers 5.27.1 lists them in
# GPT2PreTrainedModel._keys_to_ignore_on_load_unexpected, so they are never loaded.
_GPT2_MASK = re.compile(r"\.(attn|crossattention)\.(bias|masked_bias)$")


def _gemma4_shared_layers(text: dict) -> range:
    """Layers whose k/v projections transformers drops on load (modeling_gemma4.py, Gemma4TextModel)."""
    layers = text.get("num_hidden_layers") or 0
    shared = text.get("num_kv_shared_layers") or 0
    return range(layers - shared, layers) if isinstance(shared, int) and shared > 0 else range(0)


def needs_tensor_headers(model_type: str | None, tie: bool | None, text: dict | None = None) -> bool:
    """Whether the Hub's parameter total could include tensors that are never loaded."""
    if model_type == "gemma4_text" and text and len(_gemma4_shared_layers(text)):
        return True
    return model_type == "gpt2" or tie is not False


def unloaded_tensors(
    model_type: str | None, tie: bool | None, tensors: dict, text: dict | None = None
) -> tuple[dict, list[str]]:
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

    if model_type == "gemma4_text" and text:
        # "layers.{i}.self_attn.{k_proj,v_proj,k_norm,v_norm}" of KV-reusing layers are in
        # _keys_to_ignore_on_load_unexpected (modeling_gemma4.py, Gemma4TextModel.__init__).
        names = {
            f"layers.{i}.self_attn.{part}" for i in _gemma4_shared_layers(text)
            for part in ("k_proj", "v_proj", "k_norm", "v_norm")
        }
        dropped = sum(
            drop(name) for name in tensors
            if any(name.split(".weight")[0].endswith(stem) for stem in names)
        )
        if dropped:
            warnings.append(
                f"{dropped:,} values belong to k/v projections of KV-sharing layers that "
                "transformers does not load; they are not counted."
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


# Tensors of the vision side of a vision-language model: the image encoder and whatever carries
# its output into the language model. They run once per image during prefill and never in a
# decode step, so they stay in the weight memory but not in the active parameters. The names are
# those found in the 191 multimodal repositories of data/models.json (tensor names from their
# safetensors indexes); a tensor outside this list counts as language-model weight.
VISION_PREFIXES = (
    "visual", "model.visual",
    "vision_tower", "model.vision_tower",
    "vision_model", "model.vision_model",
    "vision", "model.vision", "model.vision3d",
    "multi_modal_projector", "model.multi_modal_projector",
    "vision_projector", "projector", "model.connector", "connector", "mlp1", "aligner",
    "model.layerwise_projectors", "model.spatial_projectors",
    "model.embed_vision", "image_newline", "model.image_newline", "view_seperator",
)
# A tensor of a packed quantization holds several values per element, so its shape is not its
# parameter count.
PACKED_SUFFIXES = (".qweight", ".qzeros", ".weight_packed", ".weight_zero_point")


def is_vision_tensor(name: str) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in VISION_PREFIXES)


def is_packed_tensor(name: str) -> bool:
    return name.endswith(PACKED_SUFFIXES)


def _language_tensor(name: str) -> bool:
    return not is_vision_tensor(name) and not re.search(r"(^|\.)(layers\.\d+|mtp)\.", name)


def is_input_embedding(name: str) -> bool:
    return bool(_DECODE_EMBEDDING.search(name)) and _language_tensor(name)


def is_output_head(name: str) -> bool:
    return bool(_LM_HEAD.search(name)) and _language_tensor(name)


def input_embedding_excluded(
    tie: bool | None, embeddings: dict, heads: dict
) -> tuple[int | None, str | None, str | None]:
    """(parameters of the input embedding a decode step does not read, its dtype, reason if unknown).

    embeddings and heads map tensor name -> (dtype, shape) for the language model's input embedding
    and lm_head tensors. A decode step reads one row of the input embedding but all of lm_head.
    With tied embeddings there is one matrix, counted once as the output layer, so nothing is left
    out. With a separate lm_head tensor the input embedding is left out of the active count.
    """
    if len(embeddings) != 1:
        return None, None, (
            "no input embedding tensor found" if not embeddings
            else f"{len(embeddings)} input embedding tensors found: {', '.join(sorted(embeddings))}"
        )
    (name, (dtype, shape)), = embeddings.items()
    count = math.prod(shape)
    if not heads:
        return 0, dtype, None           # tied: the one matrix serves as lm_head
    if len(heads) > 1:
        return None, None, f"{len(heads)} lm_head tensors found"
    (_, (_, head_shape)), = heads.items()
    if tie is True and list(head_shape) == list(shape):
        return 0, dtype, None           # stored twice, counted once (unloaded_tensors)
    return count, dtype, None


def active_params_blocker(model_type: str | None, text: dict, architectures: tuple | list = ()) -> str | None:
    """Why the active-parameter estimate cannot be made for this config, or None.

    Gemma 4 per-layer input embeddings are a lookup table of
    vocab_size_per_layer_input x (layers x hidden_size_per_layer_input) values of which
    one row is read per token; counting the table as read would understate the speed
    ceiling, so no estimate is made.
    """
    if model_type == "gemma4_text" and (text.get("hidden_size_per_layer_input") or 0) > 0:
        return "per-layer input embeddings are a lookup table that is not read in full; not modelled"
    if any("TwoTower" in a for a in architectures):
        # The checkpoint holds two towers (context and denoiser) under one tower's config; the
        # model card gives "~3B per tower" and does not say which runs per decode step.
        return "two-tower architecture: which tower runs in a decode step is not modelled"
    return None


def active_params(
    total: int | None,
    reliable: bool | None,
    fields: dict | None,
    mtp_params: int | None,
    vision_params: int | None = None,
    input_embedding_params: int | None = 0,
) -> tuple[int | None, bool, str | None]:
    """Return (active parameters, is it an estimate, reason when null).

    active = (total - MTP params - vision-encoder params - untied input embedding)
             - (experts - experts_per_token)
               * matrices * expert_input_size * expert_intermediate_size * moe_layers
    matrices is 3 (gate, up, down) for gated experts and 2 for Nemotron-H, whose
    experts have no gate; expert_input_size is hidden_size unless a latent width is used.
    A decode step reads one row of an untied input embedding but all of lm_head, so the input
    embedding is left out of the active count (input_embedding_params, 0 when tied: the single
    matrix is counted once as the output layer); None means it could not be identified, and the
    count then still includes it and is marked an estimate.
    The vision encoder (vision_params, measured from tensor headers) runs only while an image
    is prefilled, so a multimodal model without a measurement has no active count.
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

    if fields.get("multimodal"):
        if vision_params is None:
            return None, False, "vision encoder size could not be measured"
        base -= vision_params

    if input_embedding_params is None:
        estimated = True
    else:
        base -= input_embedding_params

    moe = fields["moe"]
    if moe is None:
        return base, estimated, None

    inactive = (
        (moe["num_experts"] - moe["experts_per_token"])
        * moe.get("matrices_per_expert", 3)
        * (moe.get("expert_input_size") or fields["hidden_size"])
        * moe["expert_intermediate_size"]
        * moe["num_moe_layers"]
    )
    if inactive >= base:
        return None, False, "formula gives a non-positive result for this config"
    return base - inactive, True, None


def name_check(repo_id: str, active: int | None, stated: dict | None = None) -> str | None:
    """Warn if the estimate disagrees with the model card's stated active count, or, when the
    card states none, with a name like 'Qwen3-30B-A3B'. `stated` is an entry of
    data/stated_active_params.json."""
    if stated and active is not None:
        figure = stated["billions"] * 1e9
        if abs(active - figure) / figure <= NAME_TOLERANCE:
            return None
        return (
            f"Estimated active parameters ({active / 1e9:.2f}B) differ by more than "
            f"{NAME_TOLERANCE:.0%} from the {stated['billions']:g}B active the model card states "
            f"(\"{stated['as_written']}\", https://huggingface.co/{stated['card']})."
        )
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
