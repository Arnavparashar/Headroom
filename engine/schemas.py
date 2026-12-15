"""Request and response models of the estimate (the contract web/engine/estimate.js follows).

Units: GPU memory figures are in GiB (2^30 bytes) and their names end in _gib.
Model-level weight, KV and total sizes are in bytes. Bandwidth is decimal GB/s.

The record models forbid unknown keys, so a field added to the data files fails
at startup instead of being dropped from responses.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from .formats import FORMATS
from .results import kind_of
from .settings import DEFAULT_OVERHEAD_GIB

Exactness = Literal["exact", "approximate", "upper_bound", "lower_estimate"]


class Note(BaseModel):
    """A message from the engine. kind says what it is for: a "warning" says the figure may be
    off or needs action; an "assumption" says how the figure was worked out."""

    kind: Literal["assumption", "warning"]
    text: str


def _tagged(messages) -> list[dict]:
    """The engine's Message strings carry their kind; a plain string is a warning."""
    return [{"kind": kind_of(m), "text": str(m)} for m in messages]


Notes = Annotated[list[Note], BeforeValidator(_tagged)]


# ------------------------------------------------------------------ data records

class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AttentionLayer(Record):
    type: str
    window_size: int | None = None
    chunk_size: int | None = None
    reason: str | None = None
    num_kv_heads: int | None = None     # full/sliding layers whose head count differs from the model's
    head_dim: int | None = None         # likewise for the head size
    has_indexer: bool | None = None     # mla layers: whether the layer holds indexer keys


class Mla(Record):
    kv_lora_rank: int
    qk_rope_head_dim: int
    index_head_dim: int | None = None
    index_topk: int | None = None
    index_keys: str | None = None       # "fp8_scaled" or "kv_precision"


class Moe(Record):
    num_experts: int
    experts_per_token: int
    num_shared_experts: int
    shared_expert_intermediate_size: int | None
    expert_intermediate_size: int
    matrices_per_expert: int = 3        # gate, up, down; 2 where there is no gate
    expert_input_size: int | None = None  # width the experts read; hidden_size if null
    num_moe_layers: int
    moe_layer_indices: list[int]
    dense_layer_indices: list[int]


class RopeScaling(Record):
    type: str
    factor: float | None = None
    original_max_position_embeddings: int | None = None


class CardContext(Record):
    repo_id: str
    native_context: int
    extended_context: int | None
    extension: str | None
    factor: float | None
    extension_caveat: str | None
    source_url: str


class GgufFile(Record):
    """A real GGUF file of the model on Hugging Face (data/gguf_files.json)."""

    quant: str
    file: str
    bytes: int
    shards: int
    repo: str
    selected_by: str       # "lab", "ggml-org" or "most downloaded"
    url: str


class ModelRecord(Record):
    repo_id: str
    model_type: str | None
    status: Literal["ok"]               # the scraper writes only usable models
    status_reason: str | None
    downloads: int | None
    param_count: int | None
    param_count_reliable: bool | None
    param_count_reason: str | None
    safetensors_dtypes: dict[str, int] | None
    quant_method: str | None
    mtp_params: int | None
    input_embedding_params: int | None = None   # untied input embedding: in the weights, not read per token
    input_embedding_dtype: str | None = None
    input_embedding_reason: str | None = None
    stated_active_params: int | None = None     # active count on the model card, when it states one
    stated_active_source: str | None = None
    vision_params: int | None = None        # vision-encoder parameters, in the weights but not read per token
    vision_params_reason: str | None = None
    unloaded_params: int | None = None
    active_params: int | None
    active_params_estimated: bool
    active_params_reason: str | None
    text_model_type: str | None
    num_layers: int | None
    num_attention_heads: int | None
    num_kv_heads: int | None
    hidden_size: int | None
    head_dim: int | None
    max_position_embeddings: int | None
    rope_scaling: RopeScaling | None
    attention_layers: list[AttentionLayer] | None
    mla: Mla | None
    moe: Moe | None
    multimodal: bool | None
    num_nextn_predict_layers: int | None
    warnings: list[str]
    sources: dict[str, str]
    card_context: CardContext | None = None
    gguf_files: dict[str, GgufFile] | None = None   # weight format id -> real file


class ContextLimit(BaseModel):
    tokens: int
    source_url: str | None


class NativeLimit(ContextLimit):
    label: str          # "native limit", "pre-YaRN length" or "pre-scaling length"


class ExtendedLimit(ContextLimit):
    method: str


class ContextLimits(BaseModel):
    """A limit is null when nothing states it; it is never inferred."""

    native: NativeLimit | None
    default: ContextLimit | None      # max_position_embeddings
    extended: ExtendedLimit | None


class ModelDetail(ModelRecord):
    context_limits: ContextLimits
    native_format: str | None         # published weight format, when clear


class GpuRecord(Record):
    id: str
    name: str
    vendor: str
    category: str
    memory_gib: float
    memory_bandwidth_gbps: float
    multi_gpu: bool
    allowed_counts: list[int]
    usable_fraction: float | None
    source_url: str
    notes: str | None = None


# ------------------------------------------------------------------ list endpoints

class ModelSummary(BaseModel):
    repo_id: str
    model_type: str | None
    downloads: int | None
    param_count: int | None
    param_count_reliable: bool | None
    max_position_embeddings: int | None
    native_format: str | None   # as in ModelDetail; None for AWQ, GPTQ and other quantizations
    quant_method: str | None


class ModelList(BaseModel):
    count: int
    models: list[ModelSummary]


class GpuList(BaseModel):
    gpus: list[GpuRecord]


class FormatInfo(BaseModel):
    id: str
    label: str
    bpw: float
    exactness: Exactness
    native_only: bool


class FormatList(BaseModel):
    formats: list[FormatInfo]
    kv_bits: list[int]
    default_kv_bits: int
    default_overhead_gib_per_gpu: float
    embedding_note: str


class ErrorItem(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class ErrorResponse(BaseModel):
    detail: str | list[ErrorItem]


# ------------------------------------------------------------------ estimate

class EstimateRequest(BaseModel):
    # Unknown fields are rejected: a misspelled setting must not be ignored.
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_id: str
    context_tokens: int = Field(ge=0, le=1_000_000_000)
    batch: int = Field(1, ge=1, le=1_000_000)
    weight_format: str
    kv_bits: Literal[32, 16, 8, 4] = 16
    overhead_gib_per_gpu: float = Field(DEFAULT_OVERHEAD_GIB, ge=0, le=1_000_000, allow_inf_nan=False)
    gpu_id: str | None = None
    gpu_count: int | None = Field(None, ge=1)
    # Overrides the chosen GPU's own value; needs gpu_id.
    usable_fraction: float | None = Field(None, gt=0, le=1, allow_inf_nan=False)
    include_mtp: bool = True  # only affects models with MTP weights

    @field_validator("weight_format")
    @classmethod
    def known_format(cls, value: str) -> str:
        if value not in FORMATS:
            raise ValueError(f"unknown weight format; use one of {', '.join(FORMATS)}")
        return value

    @model_validator(mode="after")
    def gpu_specific_fields_need_a_gpu(self):
        for name in ("gpu_count", "usable_fraction"):
            if getattr(self, name) is not None and self.gpu_id is None:
                raise ValueError(f"{name} needs gpu_id")
        return self


class Figure(BaseModel):
    """The number is null when unavailable; reason then says why."""

    exactness: Exactness | None
    warnings: Notes
    reason: str | None


class SizeFigure(Figure):
    bytes: float | None


class WeightsFigure(SizeFigure):
    source: GgufFile | None = None   # the cited file when the size is a real GGUF file


class KVPart(BaseModel):
    name: str
    elements_per_sequence: int
    bits: int
    bytes: float


class KVFigure(SizeFigure):
    parts: list[KVPart]


class SpeedFigure(Figure):
    tokens_per_second: float | None


class MaxContextFigure(Figure):
    tokens: int | None
    limit: int | None
    lower_limit: int | None
    lower_tokens: int | None
    lower_kind: Literal["default", "pre-YaRN length", "pre-scaling length"] | None


class RequestContext(ContextLimits):
    requested: int
    warning: str | None               # set when above the default limit


class CountUsage(BaseModel):
    """Per-GPU memory at one GPU count."""

    count: int
    valid: bool
    reason: str | None
    weights_gib: float | None
    kv_gib: float | None
    overhead_gib: float | None
    used_gib: float | None
    budget_gib: float | None
    headroom_gib: float | None
    fits: bool


class GpuFit(BaseModel):
    gpu_id: str
    name: str
    category: str
    memory_gib: float
    memory_bandwidth_gbps: float
    usable_fraction: float | None
    status: Literal["fits", "does_not_fit", "invalid_count", "unavailable"]
    message: str
    exactness: Exactness | None
    warnings: Notes
    min_count: int | None
    count: int | None          # what usage, max_context and decode_ceiling refer to
    usage: CountUsage | None
    counts: list[CountUsage]
    max_context: MaxContextFigure
    decode_ceiling: SpeedFigure


class EstimateResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    settings: EstimateRequest
    context: RequestContext
    warnings: Notes
    weights: WeightsFigure
    kv: KVFigure
    total: SizeFigure          # weights + KV; per-GPU overhead is not included
    fit: list[GpuFit]
