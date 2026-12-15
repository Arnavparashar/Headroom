"""Assemble one data/models.json record per repository."""

import json
import math
from collections import Counter
from pathlib import Path

from .defaults import source_url
from .hub import Hub, classify_error
from .normalize import MTP_IN_CHECKPOINT, UnsupportedArchitecture, find_text_config, normalize
from .params import (
    active_params,
    active_params_blocker,
    name_check,
    input_embedding_excluded,
    needs_tensor_headers,
    quantization_info,
    unloaded_tensors,
)

NORMALIZED_KEYS = (
    "text_model_type", "num_layers", "num_attention_heads", "num_kv_heads",
    "hidden_size", "head_dim", "max_position_embeddings", "rope_scaling",
    "attention_layers",
    "mla", "moe", "multimodal", "num_nextn_predict_layers",
)


def build_record(hub: Hub, repo_id: str, downloads: int | None, raw_dir: Path, refresh: bool) -> dict:
    """Never raises for a problem with one repository; records it instead."""
    record = {
        "repo_id": repo_id,
        "model_type": None,
        "status": "ok",
        "status_reason": None,
        "downloads": downloads,
        "param_count": None,
        "param_count_reliable": None,
        "param_count_reason": None,
        "safetensors_dtypes": None,
        "quant_method": None,
        "mtp_params": None,
        "unloaded_params": None,
        "input_embedding_params": None,
        "input_embedding_dtype": None,
        "input_embedding_reason": None,
        "vision_params": None,
        "vision_params_reason": None,
        "stated_active_params": None,
        "stated_active_source": None,
        "active_params": None,
        "active_params_estimated": False,
        "active_params_reason": None,
        **{key: None for key in NORMALIZED_KEYS},
        "warnings": [],
        "sources": {
            "model_page": f"https://huggingface.co/{repo_id}",
            "config": f"https://huggingface.co/{repo_id}/resolve/main/config.json",
            "safetensors_metadata": f"https://huggingface.co/api/models/{repo_id}?expand[]=safetensors",
        },
    }

    _add_param_count(hub, record)

    config = {}
    try:
        config = hub.config(repo_id, raw_dir, refresh)
    except Exception as error:
        record["status"], record["status_reason"] = classify_error(error)
        if record["param_count"] is not None:
            record["param_count_reason"] = "config unavailable: cannot check for packed quantization"
    else:
        _add_config(hub, record, config)

    active, estimated, reason = active_params(
        record["param_count"],
        record["param_count_reliable"],
        record if record["status"] == "ok" else None,
        record["mtp_params"],
        record["vision_params"],
        record["input_embedding_params"],
    )
    if active is not None and record["status"] == "ok":
        blocked = active_params_blocker(
            record["text_model_type"], find_text_config(config)[0], config.get("architectures") or ())
        if blocked:
            active, estimated, reason = None, False, blocked
    record["active_params"] = active
    record["active_params_estimated"] = estimated
    record["active_params_reason"] = reason
    stated = _stated_active(raw_dir).get(repo_id)
    if stated:
        record["stated_active_params"] = round(stated["billions"] * 1e9)
        record["stated_active_source"] = f"https://huggingface.co/{stated['card']}"
    warning = name_check(repo_id, active, stated)
    if warning:
        record["warnings"].append(warning)
    return record


def _stated_active(raw_dir: Path) -> dict:
    """data/stated_active_params.json: figures read off model cards (next to the raw configs)."""
    path = raw_dir.parent / "stated_active_params.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))["entries"]


def _add_param_count(hub: Hub, record: dict) -> None:
    try:
        info = hub.model_info(record["repo_id"])
    except Exception as error:
        record["param_count_reason"] = f"metadata request failed: {classify_error(error)[1]}"
        record["warnings"].append(f"Parameter count unknown: {record['param_count_reason']}")
        return
    if record["downloads"] is None:
        record["downloads"] = info.downloads
    if info.safetensors is None:
        record["param_count_reason"] = "repository has no safetensors metadata"
        return
    total, per_dtype = info.safetensors.total, dict(info.safetensors.parameters)
    if sum(per_dtype.values()) != total:
        # Seen on ornith-ai/Ornith-1.0-9B (total 1,469,680 against 9,409,813,744 in its one
        # dtype) and Nemotron-3-Super (total leaves out its F32 tensors). The headers decide.
        try:
            counted: Counter = Counter()
            for dtype, shape in hub.tensors(record["repo_id"]).values():
                counted[dtype] += math.prod(shape)
        except Exception as error:
            record["param_count_reason"] = (
                f"the Hub's safetensors total ({total:,}) disagrees with its per-dtype counts "
                f"and the tensor headers could not be read: {classify_error(error)[1]}"
            )
            record["warnings"].append(f"Parameter count unknown: {record['param_count_reason']}")
            return
        per_dtype = dict(counted)
        record["warnings"].append(
            f"The Hub's safetensors total ({total:,}) disagrees with its per-dtype counts; "
            f"{sum(per_dtype.values()):,} was counted from the tensor headers."
        )
        total = sum(per_dtype.values())
    record["param_count"] = total
    record["safetensors_dtypes"] = per_dtype


def _add_config(hub: Hub, record: dict, config: dict) -> None:
    try:
        text, _, _ = find_text_config(config)
        record["model_type"] = config.get("model_type")
        method, reliable, quant_warning = quantization_info(config)
        record["quant_method"] = method
        if record["param_count"] is not None:
            record["param_count_reliable"] = reliable
            if quant_warning:
                record["warnings"].append(quant_warning)
            if not reliable:
                record["param_count_reason"] = quant_warning
            else:
                _drop_unloaded(hub, record, config, text)

        fields, warnings = normalize(config)
    except UnsupportedArchitecture as error:
        record["status"], record["status_reason"] = "unsupported_architecture", str(error)
        return
    except Exception as error:
        record["status"] = "error"
        record["status_reason"] = f"could not process config: {type(error).__name__}: {error}"
        return

    record.update(fields)
    record["warnings"].extend(warnings)
    if warnings and any("transformers" in w for w in warnings):
        record["sources"]["transformers_defaults"] = source_url(fields["text_model_type"])
    if fields["multimodal"] and record["param_count"] is not None:
        record["warnings"].append(
            "Multimodal model: parameter count includes vision/audio encoder weights."
        )
    if fields["multimodal"] and record["param_count"] is not None and record["param_count_reliable"]:
        _add_vision(hub, record)
    if record["param_count"] is not None and record["param_count_reliable"]:
        _add_embedding(hub, record, config, text)
    if (record["text_model_type"] in MTP_IN_CHECKPOINT and record["param_count"] is not None
            and not record["num_nextn_predict_layers"]):
        _count_stored_mtp_layers(hub, record)
    if record["num_nextn_predict_layers"] > 0 and record["param_count"] is not None:
        _add_mtp(hub, record, text)


def _add_embedding(hub: Hub, record: dict, config: dict, text: dict) -> None:
    """Find the input embedding, which a decode step does not read in full (see input_embedding_excluded)."""
    try:
        embeddings, heads = hub.embedding_tensors(record["repo_id"])
    except Exception as error:
        record["input_embedding_reason"] = f"tensor headers could not be read: {classify_error(error)[1]}"
    else:
        tie = text.get("tie_word_embeddings", config.get("tie_word_embeddings"))
        count, dtype, reason = input_embedding_excluded(tie, embeddings, heads)
        record["input_embedding_params"] = count
        record["input_embedding_dtype"] = dtype
        record["input_embedding_reason"] = reason
    if record["input_embedding_params"] is None:
        record["warnings"].append(
            f"Input embedding not separated ({record['input_embedding_reason']}): "
            "it is counted as read in every decode step, so the speed ceiling is a little low."
        )


def _add_vision(hub: Hub, record: dict) -> None:
    """Measure the vision-side parameters, which stay in weight memory but are not read per token."""
    try:
        count, packed = hub.vision_params(record["repo_id"])
    except Exception as error:
        record["vision_params_reason"] = f"tensor headers could not be read: {classify_error(error)[1]}"
        record["warnings"].append(f"Vision encoder size not measured: {record['vision_params_reason']}")
        return
    if packed:
        record["vision_params_reason"] = "vision tensors are stored in a packed quantization"
        record["warnings"].append(
            "Vision encoder size not measured: its tensors are packed, so their shapes are not parameter counts."
        )
        return
    record["vision_params"] = count


def _drop_unloaded(hub: Hub, record: dict, config: dict, text: dict) -> None:
    """Take tensors that are never loaded out of the parameter and dtype counts."""
    model_type = text.get("model_type") or record["model_type"]
    tie = text.get("tie_word_embeddings", config.get("tie_word_embeddings"))
    if not needs_tensor_headers(model_type, tie, text):
        return
    try:
        tensors = hub.tensors(record["repo_id"])
    except Exception as error:
        reason = (
            "could not read tensor headers to rule out a tied copy or mask buffers: "
            f"{classify_error(error)[1]}"
        )
        record["param_count_reliable"], record["param_count_reason"] = False, reason
        record["warnings"].append(f"Parameter count not verified: {reason}")
        return
    excluded, warnings = unloaded_tensors(model_type, tie, tensors, text)
    record["warnings"].extend(warnings)
    total = sum(excluded.values())
    if not total:
        return
    record["unloaded_params"] = total
    record["param_count"] -= total
    for dtype, count in excluded.items():
        record["safetensors_dtypes"][dtype] -= count


def _count_stored_mtp_layers(hub: Hub, record: dict) -> None:
    try:
        layers = hub.mtp_layers(record["repo_id"])
    except Exception as error:
        record["warnings"].append(
            f"Could not read tensor names to look for MTP layers the config does not declare: {classify_error(error)[1]}"
        )
        return
    if layers:
        record["num_nextn_predict_layers"] = layers
        record["warnings"].append(
            f"config.json declares no MTP layers but the checkpoint stores {layers} (mtp.* tensors); "
            "transformers ignores them on load. They are counted like declared MTP layers."
        )


def _add_mtp(hub: Hub, record: dict, text: dict) -> None:
    measured = None
    if record["quant_method"] in (None, "fp8"):
        try:
            measured = hub.mtp_params(record["repo_id"], record["num_layers"])
        except Exception as error:
            record["warnings"].append(f"Could not read MTP tensor headers: {classify_error(error)[1]}")
    record["mtp_params"] = measured
    if measured == 0:
        record["warnings"].append(
            "The config declares multi-token-prediction (MTP) layers but the checkpoint "
            "stores no MTP tensors, so there is nothing to include or exclude."
        )
        return
    size = f"{measured:,} " if measured else "an unmeasured number of "
    record["warnings"].append(
        f"Parameter count includes {size}multi-token-prediction (MTP) weights."
    )
