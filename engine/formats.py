"""Weight formats and their effective bits per weight (bpw).

GGUF block layouts come from llama.cpp v1.1.1:
https://github.com/ggml-org/llama.cpp/blob/v1.1.1/ggml/src/ggml-common.h
(bytes per block x 8 / weights per block; QK8_0 = QK4_0 = 32, QK_K = 256).

Every GGUF format is a LOWER ESTIMATE when no real file is known, even Q8_0 and Q6_K. The
block sizes are exact, but a GGUF file is not made of one block type: it adds a header and the
tokenizer and keeps some tensors at higher precision. Measured against real files
(validation/weights.py, data/validation.json) all 16 files measured came out larger than the table
figure, by 0.1% to 15%, but that is a handful of files and not a guaranteed bound. When a GGUF
repository of the model exists on Hugging Face its real file size is used instead
(data/gguf_files.json, scraper/gguf.py), labelled approximate and citing the file.

Q4_K_M and Q5_K_M mix tensor types, so their average depends on the model. The
values used are llama.cpp's measurements on Llama-3.1-8B:
https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/quantize/README.md

MXFP4 is 4-bit (E2M1) values with one 8-bit scale per block of 32, so 4.25 bits
(OCP MX specification v1.1, page 10):
https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf
The tensor headers of openai/gpt-oss-20b (revision
6cee5e81ee83917806bbde320786a8fb61efebee) agree: 10,152,345,600 packed bytes for
19,110,297,600 values. Only part of such a checkpoint is MXFP4, so this format
is sized from the checkpoint's own per-dtype counts and applies to no other.
"""

from dataclasses import dataclass

from .results import APPROXIMATE, EXACT, LOWER_ESTIMATE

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
    # Only for checkpoints published in it; bpw then covers the packed part.
    native_only: bool = False
    # A GGUF quantization: the size comes from a real file when one is known (memory.py).
    gguf: bool = False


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
        WeightFormat("Q8_0", "GGUF Q8_0", 34 * 8 / 32, LOWER_ESTIMATE, gguf=True),
        # block_q6_K: 128 + 64 + 16 + 2 = 210 bytes / 256 weights
        WeightFormat("Q6_K", "GGUF Q6_K", 210 * 8 / 256, LOWER_ESTIMATE, gguf=True),
        # block_q5_K: 2x2 + 12 + 128 + 32 = 176 bytes / 256 weights
        WeightFormat("Q5_K", "GGUF Q5_K", 176 * 8 / 256, LOWER_ESTIMATE, gguf=True),
        # block_q4_K: 2x2 + 12 + 128 = 144 bytes / 256 weights
        WeightFormat("Q4_K", "GGUF Q4_K", 144 * 8 / 256, LOWER_ESTIMATE, gguf=True),
        # block_q4_0: 2-byte scale + 16 = 18 bytes / 32 weights
        WeightFormat("Q4_0", "GGUF Q4_0", 18 * 8 / 32, LOWER_ESTIMATE, gguf=True),
        WeightFormat("Q5_K_M", "GGUF Q5_K_M", 5.7036, LOWER_ESTIMATE, gguf=True),
        WeightFormat("Q4_K_M", "GGUF Q4_K_M", 4.8944, LOWER_ESTIMATE, gguf=True),
        WeightFormat("AWQ_4BIT", "AWQ 4-bit (group 128)", _GROUPED_4BIT, APPROXIMATE),
        WeightFormat("GPTQ_4BIT", "GPTQ 4-bit (group 128)", _GROUPED_4BIT, APPROXIMATE),
        WeightFormat("MXFP4", "MXFP4 native (mixed)", 4 + 8 / 32, APPROXIMATE, native_only=True),
    )
}


# GGUF file-name quantization (lower case, as scraper.gguf.quant_of returns it) -> our format id.
GGUF_QUANT_TO_FORMAT = {
    "q8_0": "Q8_0", "q6_k": "Q6_K", "q5_k_m": "Q5_K_M", "q4_k_m": "Q4_K_M",
    "q4_0": "Q4_0", "q5_k": "Q5_K", "q4_k": "Q4_K",
}


def native_format(model: dict) -> str | None:
    """The published weight format, if the record's dtypes make it clear.

    None for other quantizations (their dtypes do not describe the layout).
    """
    if model.get("quant_method") == "fp8":
        return "FP8"
    dtypes = model.get("safetensors_dtypes") or {}
    # The Hub reports the MXFP4 values as U8, counted unpacked.
    if model.get("quant_method") == "mxfp4" and "U8" in dtypes:
        return "MXFP4"
    if model.get("quant_method") is None and dtypes:
        main = max(dtypes, key=dtypes.get)
        return {"BF16": "BF16", "F16": "FP16", "F32": "FP32"}.get(main)
    return None


def get_format(format_id: str) -> WeightFormat:
    try:
        return FORMATS[format_id]
    except KeyError:
        raise ValueError(f"unknown weight format {format_id!r}") from None
