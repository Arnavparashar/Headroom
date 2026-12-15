"""All Hugging Face network access."""

import json
import math
import re
import time
from pathlib import Path

import httpx2
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RemoteEntryNotFoundError,
)

from .params import is_input_embedding, is_output_head, is_packed_tensor, is_vision_tensor

ATTEMPTS = 6
BACKOFF_SECONDS = 2.0
MAX_WAIT_SECONDS = 30.0


def _chain(error: BaseException):
    """The error and everything it was raised from."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        yield error
        error = error.__cause__ or error.__context__


def _status_code(error: BaseException) -> int | None:
    response = getattr(error, "response", None)
    return getattr(response, "status_code", None)


def is_transient(error: BaseException) -> bool:
    """Connection trouble, rate limiting or a server error."""
    for e in _chain(error):
        if isinstance(e, httpx2.TransportError):
            return True
        if isinstance(e, HfHubHTTPError):
            code = _status_code(e)
            return code == 429 or (code is not None and code >= 500)
    return False


def with_retry(call, sleep=time.sleep):
    for attempt in range(ATTEMPTS):
        try:
            return call()
        except Exception as error:
            if attempt == ATTEMPTS - 1 or not is_transient(error):
                raise
            sleep(min(BACKOFF_SECONDS * 2**attempt, MAX_WAIT_SECONDS))


def classify_error(error: BaseException) -> tuple[str, str]:
    """Map a config download failure to (status, reason)."""
    message = str(error).strip().split("\n\n")[0][:300]
    for e in _chain(error):
        code = _status_code(e)
        if isinstance(e, GatedRepoError) or code in (401, 403):
            return "gated", (
                f"access denied (HTTP {code}): set HF_TOKEN to a token from an account "
                "with access to this repository"
            )
        if isinstance(e, RemoteEntryNotFoundError):
            return "no_config", "repository has no config.json"
    if isinstance(error, EntryNotFoundError) and not isinstance(error, LocalEntryNotFoundError):
        return "no_config", "repository has no config.json"
    code = next((c for c in map(_status_code, _chain(error)) if c is not None), None)
    where = f" (HTTP {code})" if code is not None else ""
    return "error", f"{type(error).__name__}{where}: {message}"


def raw_path(raw_dir: Path, repo_id: str) -> Path:
    return raw_dir / (repo_id.replace("/", "__") + ".json")


class Hub:
    def __init__(self, token: str | None):
        # False stops the library from silently using a saved login.
        self.token = token or False
        self.api = HfApi(token=self.token)

    def org_models(self, org: str, pipeline_tags: tuple[str, ...]) -> list:
        """Every repo whose author is `org` under any of the pipeline tags, each once."""
        found = {}
        for tag in pipeline_tags:
            listed = with_retry(
                lambda: list(self.api.list_models(author=org, pipeline_tag=tag, limit=None))
            )
            for model in listed:
                found.setdefault(model.id, model)
        return list(found.values())

    def model_info(self, repo_id: str):
        return with_retry(
            lambda: self.api.model_info(repo_id, expand=["safetensors", "downloads"])
        )

    def config(self, repo_id: str, raw_dir: Path, refresh: bool) -> dict:
        """Return the parsed config.json, from data/raw/ unless refresh is set."""
        cached = raw_path(raw_dir, repo_id)
        if refresh or not cached.exists():
            source = with_retry(
                lambda: hf_hub_download(
                    repo_id, "config.json", token=self.token, force_download=refresh
                )
            )
            raw_dir.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(Path(source).read_bytes())
        config = json.loads(cached.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("config.json is not a JSON object")
        return config

    def gguf_candidates(self, repo_id: str) -> list:
        """Repositories that declare themselves a GGUF quantization of `repo_id`, most downloaded first."""
        return with_retry(lambda: list(self.api.list_models(
            filter=[f"base_model:quantized:{repo_id}", "gguf"], sort="downloads", limit=50)))

    def gguf_info(self, repo_id: str):
        """model_info with file sizes (no download) and the GGUF header summary."""
        return with_retry(lambda: self.api.model_info(repo_id, files_metadata=True))

    def tensors(self, repo_id: str) -> dict:
        """{tensor name: (dtype, shape)} for every safetensors file, from the headers only."""
        metadata = with_retry(lambda: self.api.get_safetensors_metadata(repo_id))
        return {
            name: (info.dtype, info.shape)
            for file in metadata.files_metadata.values()
            for name, info in file.tensors.items()
        }

    def vision_params(self, repo_id: str) -> tuple[int, bool]:
        """(parameters in vision-side tensors, whether any of them is packed) from the headers.

        Names follow scraper.params.VISION_PREFIXES. Raises if the headers cannot be read;
        returns (0, False) when the checkpoint holds no such tensor.
        """
        try:
            index = with_retry(
                lambda: hf_hub_download(repo_id, "model.safetensors.index.json", token=self.token)
            )
        except RemoteEntryNotFoundError:
            files = ["model.safetensors"]
        else:
            weight_map = json.loads(Path(index).read_text(encoding="utf-8"))["weight_map"]
            files = sorted({f for name, f in weight_map.items() if is_vision_tensor(name)})

        total, packed = 0, False
        for filename in files:
            header = with_retry(
                lambda: self.api.parse_safetensors_file_metadata(repo_id, filename)
            )
            for name, tensor in header.tensors.items():
                if is_vision_tensor(name):
                    total += math.prod(tensor.shape)
                    packed = packed or is_packed_tensor(name)
        return total, packed

    def embedding_tensors(self, repo_id: str) -> tuple[dict, dict]:
        """({name: (dtype, shape)} of the input embedding, same for lm_head), from the headers."""
        try:
            index = with_retry(
                lambda: hf_hub_download(repo_id, "model.safetensors.index.json", token=self.token)
            )
        except RemoteEntryNotFoundError:
            files = ["model.safetensors"]
        else:
            weight_map = json.loads(Path(index).read_text(encoding="utf-8"))["weight_map"]
            files = sorted({f for n, f in weight_map.items() if is_input_embedding(n) or is_output_head(n)})
        embeddings, heads = {}, {}
        for filename in files:
            header = with_retry(
                lambda: self.api.parse_safetensors_file_metadata(repo_id, filename)
            )
            for name, tensor in header.tensors.items():
                if is_input_embedding(name):
                    embeddings[name] = (tensor.dtype, tensor.shape)
                elif is_output_head(name):
                    heads[name] = (tensor.dtype, tensor.shape)
        return embeddings, heads

    def mtp_layers(self, repo_id: str) -> int:
        """Number of distinct `mtp.layers.N` indices stored in the checkpoint (0 if none)."""
        pattern = re.compile(r"(?:^|\.)mtp\.layers\.(\d+)\.")
        try:
            index = with_retry(
                lambda: hf_hub_download(repo_id, "model.safetensors.index.json", token=self.token)
            )
        except RemoteEntryNotFoundError:
            names = list(with_retry(
                lambda: self.api.parse_safetensors_file_metadata(repo_id, "model.safetensors")).tensors)
        else:
            names = json.loads(Path(index).read_text(encoding="utf-8"))["weight_map"]
        return len({m.group(1) for n in names if (m := pattern.search(n))})

    def mtp_params(self, repo_id: str, num_layers: int) -> int:
        """Parameters stored in layers past num_hidden_layers, or under an `mtp.` prefix.

        From safetensors headers. Only valid for unpacked checkpoints. Returns 0 when the
        headers were read and hold no such tensor (a config can declare MTP layers whose
        weights were never uploaded); raises if they cannot be read. The prefix form is how Qwen3.5, Nemotron-H and DeepSeek
        V4 store their MTP layers; DeepSeek V3, GLM-4.7 and GLM-5 use layer indices.
        """
        layer = re.compile(r"^(?:model\.)?layers\.(\d+)\.")
        prefixed = re.compile(r"(^|\.)mtp\.")

        def is_extra(name: str) -> bool:
            if prefixed.search(name):
                return True
            match = layer.match(name)
            return bool(match) and int(match.group(1)) >= num_layers

        try:
            index = with_retry(
                lambda: hf_hub_download(repo_id, "model.safetensors.index.json", token=self.token)
            )
        except RemoteEntryNotFoundError:
            files = ["model.safetensors"]
        else:
            weight_map = json.loads(Path(index).read_text(encoding="utf-8"))["weight_map"]
            files = sorted({f for name, f in weight_map.items() if is_extra(name)})

        total = 0
        for filename in files:
            header = with_retry(
                lambda: self.api.parse_safetensors_file_metadata(repo_id, filename)
            )
            total += sum(math.prod(t.shape) for n, t in header.tensors.items() if is_extra(n))
        return total
