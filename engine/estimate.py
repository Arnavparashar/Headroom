"""Turn an estimate request into a response: the Python reference for web/engine/estimate.js.

The site calculates in the browser; this module is what tests/vectors.json is made from. The response
shape (engine/schemas.py) is the one the page reads."""

from .context import context_limits, context_warning
from .gpu_fit import DOES_NOT_FIT, FITS, UNAVAILABLE, CountFit, fit, max_context
from .memory import kv_bytes, kv_elements, model_weight_bytes, part_bytes
from .results import Result, combine, merge, unavailable
from .settings import GIB, Settings
from .speed import decode_ceiling, sparse_attention_note

from pydantic import ValidationError

from .schemas import (
    ContextLimit, ContextLimits, CountUsage, EstimateRequest, EstimateResponse,
    ExtendedLimit, GpuFit, KVFigure, KVPart, MaxContextFigure, NativeLimit,
    RequestContext, SizeFigure, SpeedFigure, WeightsFigure,
)

INVALID_COUNT = "invalid_count"


def limits_for(model: dict) -> ContextLimits:
    limits = context_limits(model)
    return ContextLimits(
        native=NativeLimit(tokens=limits.native, source_url=limits.source_url, label=limits.native_label)
        if limits.native else None,
        default=ContextLimit(tokens=limits.declared, source_url=limits.declared_url)
        if limits.declared else None,
        extended=ExtendedLimit(tokens=limits.extended, source_url=limits.source_url, method=limits.method)
        if limits.extended else None,
    )


def estimate(model: dict, gpus: list[dict], request: EstimateRequest) -> EstimateResponse:
    settings = Settings(
        format_id=request.weight_format,
        context_tokens=request.context_tokens,
        batch=request.batch,
        kv_bits=request.kv_bits,
        overhead_gib_per_gpu=request.overhead_gib_per_gpu,
        usable_fraction=request.usable_fraction,
        include_mtp=request.include_mtp,
    )
    weights = model_weight_bytes(model, settings.fmt, settings.include_mtp)
    elements = kv_elements(model, settings.context_tokens)
    kv = kv_bytes(elements, settings.batch, settings.kv_bits)

    missing = [
        f"{name}: {result.reason}"
        for name, result in (("weights", weights), ("KV cache", kv))
        if not result.available
    ]
    if missing:
        total = unavailable("; ".join(missing))
    else:
        total = Result(
            weights.value + kv.value,
            combine(weights.exactness, kv.exactness),
            merge(weights.warnings, kv.warnings),
        )

    over = context_warning(model, settings.context_tokens)
    notes = (over, sparse_attention_note(model))
    parts = elements.parts if kv.available else ()
    return EstimateResponse(
        model_id=model["repo_id"],
        settings=request,
        context=RequestContext(
            requested=settings.context_tokens, warning=over, **dict(limits_for(model))
        ),
        warnings=list(merge([n for n in notes if n], model["warnings"])),
        weights=WeightsFigure(bytes=weights.value, source=weights.source, **_labels(weights)),
        kv=KVFigure(
            bytes=kv.value,
            **_labels(kv),
            parts=[
                KVPart(
                    name=p.name,
                    elements_per_sequence=p.elements,
                    bits=p.bits or settings.kv_bits,
                    bytes=part_bytes(p, settings.batch, settings.kv_bits),
                )
                for p in parts
            ],
        ),
        total=_size(total),
        fit=[_gpu_fit(model, settings, gpu, request.gpu_count) for gpu in gpus],
    )


def _labels(result: Result) -> dict:
    return {
        "exactness": result.exactness,
        "warnings": list(result.warnings),
        "reason": result.reason,
    }


def _size(result: Result) -> SizeFigure:
    return SizeFigure(bytes=result.value, **_labels(result))


def _usage(entry: CountFit) -> CountUsage:
    def gib(value):
        return None if value is None else value / GIB

    return CountUsage(
        count=entry.count, valid=entry.valid, reason=entry.reason, fits=entry.fits,
        weights_gib=gib(entry.weights), kv_gib=gib(entry.kv), overhead_gib=gib(entry.overhead),
        used_gib=gib(entry.used), budget_gib=gib(entry.budget), headroom_gib=gib(entry.headroom),
    )


def _gpu_fit(model: dict, settings: Settings, gpu: dict, chosen: int | None) -> GpuFit:
    """One row. `chosen` is the requested GPU count, already known to be allowed."""
    report = fit(model, settings, gpu)
    status, message = report.status, report.message
    usages = [_usage(entry) for entry in report.per_count]

    count = chosen or report.count
    usage = next((u for u in usages if u.count == count), None)
    if chosen is not None:
        usages = [usage] if usage else []
        if report.status != UNAVAILABLE:
            if not usage.valid:
                status, message = INVALID_COUNT, usage.reason
            elif usage.fits:
                status, message = FITS, f"fits on {chosen} x {gpu['name']}"
            else:
                status, message = DOES_NOT_FIT, f"does not fit on {chosen} x {gpu['name']}"

    context = None
    if report.status == UNAVAILABLE:
        no_context = speed = unavailable(report.message)
    elif count is None:
        no_context = unavailable(
            f"no GPU count fits at {settings.context_tokens:,} tokens; send gpu_id and "
            "gpu_count to get the largest context for a given count"
        )
        speed = unavailable("not computed: the model does not fit")
    else:
        context = max_context(model, settings, gpu, count)
        speed = (
            decode_ceiling(model, settings, gpu, count) if usage.fits
            else unavailable("not computed: the model does not fit at this count")
        )

    fraction = settings.usable_fraction
    return GpuFit(
        gpu_id=gpu["id"],
        name=gpu["name"],
        category=gpu["category"],
        memory_gib=gpu["memory_gib"],
        memory_bandwidth_gbps=gpu["memory_bandwidth_gbps"],
        usable_fraction=gpu["usable_fraction"] if fraction is None else fraction,
        status=status,
        message=message,
        exactness=report.exactness,
        warnings=list(report.warnings),
        min_count=report.count,
        count=count,
        usage=usage,
        counts=usages,
        max_context=MaxContextFigure(
            tokens=context.value if context else None,
            limit=context.limit if context else None,
            lower_limit=context.lower_limit if context else None,
            lower_tokens=context.lower_value if context else None,
            lower_kind=context.lower_kind if context else None,
            **_labels(context or no_context),
        ),
        decode_ceiling=SpeedFigure(tokens_per_second=speed.value, **_labels(speed)),
    )


def estimate_request(models: dict[str, dict], gpus: dict[str, dict], body: dict) -> tuple[int, dict]:
    """Check a request, find the model and the GPU, and answer: (status, JSON body).

    422 for a request that is not valid, 404 for an unknown model or GPU, 200 with the response
    otherwise. The same steps, in the same order, as estimateRequest in web/engine/estimate.js.
    """
    try:
        request = EstimateRequest.model_validate(body)
    except ValidationError as error:
        detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in error.errors()]
        return 422, {"detail": detail}
    if request.model_id not in models:
        return 404, {"detail": f"unknown model {request.model_id!r}"}
    chosen = list(gpus.values())
    if request.gpu_id is not None:
        if request.gpu_id not in gpus:
            return 404, {"detail": f"unknown GPU {request.gpu_id!r}"}
        chosen = [gpus[request.gpu_id]]
        if request.gpu_count is not None and request.gpu_count not in chosen[0]["allowed_counts"]:
            return 422, {"detail": f"gpu_count for {request.gpu_id} must be one of {chosen[0]['allowed_counts']}"}
    return 200, estimate(models[request.model_id], chosen, request).model_dump(mode="json")
