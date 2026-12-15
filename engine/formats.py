"""Weight formats and their effective bits per weight (bpw).

GGUF block layouts come from llama.cpp v1.1.1:
https://github.com/ggml-org/llama.cpp/blob/v1.1.1/ggml/src/ggml-common.h
(bytes per block x 8 / weights per block; QK8_0 = QK4_0 = 32, QK_K = 256).

Q4_K_M and Q5_K_M mix tensor types, so their average depends on the model. The
values used are llama.cpp's measurements on Llama-3.1-8B:
https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/quantize/README.md
"""

from dataclasses import dataclass

from .results import APPROXIMATE, EXACT

# The UI must show this next to the format selector.
EMBEDDING_NOTE = (
    "Some runtimes keep embeddings and lm_head at higher precision than the "
    "selected format. This is not modeled."
)


@dataclass(frozen=True)
class WeightFormat:
    id: str
    label: str
    bpw: float
    exactness: str


# 4-bit weights, plus an fp16 scale and a 4-bit zero point per group of 128.
_GROUPED_4BIT = 4 + 16 / 128 + 4 / 128

FORMATS = {
    f.id: f
    for f in (
        WeightFormat("FP32", "FP32", 32, EXACT),
        WeightFormat("BF16", "BF16", 16, EXACT),
        WeightFormat("FP16", "FP16", 16, EXACT),
        WeightFormat("FP8", "FP8", 8, EXACT),
        WeightFormat("INT8", "INT8", 8, EXACT),
        # block_q8_0: 2-byte scale + 32 x int8 = 34 bytes / 32 weights
        WeightFormat("Q8_0", "GGUF Q8_0", 34 * 8 / 32, EXACT),
        # block_q6_K: 128 + 64 + 16 + 2 = 210 bytes / 256 weights
        WeightFormat("Q6_K", "GGUF Q6_K", 210 * 8 / 256, EXACT),
        # block_q5_K: 2x2 + 12 + 128 + 32 = 176 bytes / 256 weights
        WeightFormat("Q5_K", "GGUF Q5_K", 176 * 8 / 256, EXACT),
        # block_q4_K: 2x2 + 12 + 128 = 144 bytes / 256 weights
        WeightFormat("Q4_K", "GGUF Q4_K", 144 * 8 / 256, EXACT),
        # block_q4_0: 2-byte scale + 16 = 18 bytes / 32 weights
        WeightFormat("Q4_0", "GGUF Q4_0", 18 * 8 / 32, EXACT),
        WeightFormat("Q5_K_M", "GGUF Q5_K_M", 5.7036, APPROXIMATE),
        WeightFormat("Q4_K_M", "GGUF Q4_K_M", 4.8944, APPROXIMATE),
        WeightFormat("AWQ_4BIT", "AWQ 4-bit (group 128)", _GROUPED_4BIT, APPROXIMATE),
        WeightFormat("GPTQ_4BIT", "GPTQ 4-bit (group 128)", _GROUPED_4BIT, APPROXIMATE),
    )
}


def native_format(model: dict) -> str | None:
    """The published weight format, if the record's dtypes make it clear.

    None for other quantizations (their dtypes do not describe the layout).
    """
    if model.get("quant_method") == "fp8":
        return "FP8"
    dtypes = model.get("safetensors_dtypes") or {}
    if model.get("quant_method") is None and dtypes:
        main = max(dtypes, key=dtypes.get)
        return {"BF16": "BF16", "F16": "FP16", "F32": "FP32"}.get(main)
    return None


def get_format(format_id: str) -> WeightFormat:
    try:
        return FORMATS[format_id]
    except KeyError:
        raise ValueError(f"unknown weight format {format_id!r}") from None
