# llm-memcalc

LLM inference memory and GPU calculator: a scraper, a GPU table, a calculation
engine, an API and a web page.

## Run it

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe -m uvicorn api.main:app

Then open http://127.0.0.1:8000. The first two lines are only needed once.

## Web page

`web/` is plain HTML, CSS and JavaScript, with no build step. All calculation is
done by the API. Every input is kept in the address bar, so a link restores the
same view. "Max" fills the model's default limit (`max_position_embeddings`).

## API

Interactive docs are at http://127.0.0.1:8000/docs. The data files are read once
at startup, and nothing contacts Hugging Face while serving. `web/` is served at
`/`.

| Endpoint | Returns |
|---|---|
| `GET /api/models?q=&include_unsupported=false` | models, most downloaded first |
| `GET /api/models/{repo_id}` | the full record plus native, default and extended context limits, each with its source URL |
| `GET /api/gpus` | the GPU table |
| `GET /api/formats` | weight formats and KV precisions |
| `POST /api/estimate` | weight, KV and total size, and a fit row per GPU |

`POST /api/estimate` takes `model_id`, `context_tokens` and `weight_format`, and
optionally `batch` (1), `kv_bits` (16), `overhead_gib_per_gpu` (1.0),
`usable_fraction`, `include_mtp` (true), `gpu_id` and `gpu_count` (needs
`gpu_id`). Unknown fields are rejected.

- GPU memory fields end in `_gib` (2^30 bytes). Model-level sizes are `bytes`.
  Bandwidth is decimal GB/s.
- `usable_fraction` replaces the GPU entry's value on every row evaluated. With
  neither, the fit is `unavailable`.
- `include_mtp` only affects models with MTP weights.
- An unsupported or gated model returns 200, with null figures and reasons. An
  unknown model or GPU id returns 404.
- A context above the model's limit is computed and warned about, not blocked.

## Engine

`engine/` is pure Python over `data/models.json` and `data/gpus.json`. To print a
breakdown for models in `models.json`:

    .venv\Scripts\python.exe -m engine.report Qwen/Qwen3-8B --gpu h100-80gb-sxm

- Every figure is returned as exact, approximate or an upper bound, or as
  unavailable with a reason.
- MTP weights count toward weight memory by default (`include_mtp`).
- A context above `max_position_embeddings` is computed, with a warning that
  gives the native and extended limits when they are known. `max_context`
  reports a figure for each.
- Context limits come from the config's `rope_scaling`, or from
  `data/context_limits.json` (hand-kept, one model card URL per entry) where
  the config has none, as with Qwen3.
- Qwen3 (4B, 8B, 14B, 32B): 32,768 native and 131,072 with YaRN come from the
  [Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B) and its
  siblings. 40,960 is the default limit (32,768 output + 8,192 prompt), so
  nothing is warned up to it. Above it, YaRN must be enabled (`rope_type` yarn,
  `factor` 4.0, `original_max_position_embeddings` 32768), and the card says
  static YaRN may hurt quality on shorter texts.
- The decode speed is a ceiling, not a prediction. Under tensor parallelism:

      tokens/s = batch x per-GPU bandwidth / per-GPU bytes read per step
      per-GPU bytes = active weight bytes / t + that GPU's KV read

  The KV read is the GPU's KV heads for normal attention, and the whole cache
  for MLA.
- DeepSeek Sparse Attention (V3.2), per decode step at context T:
  - latent cache read: `min(T, index_topk)` tokens
  - indexer keys read: all T tokens
  - memory still stores all T tokens for both
- DeepSeek V3 is outside the top 20, so add it when rescraping:
  `--include deepseek-ai/DeepSeek-V3`.

## Scraper

    .venv\Scripts\python.exe -m scraper --top-n 20

Gated models need a Hugging Face token from an account that has been granted
access to them. Put it in a `.env` file in this folder (ignored by git):

    HF_TOKEN=your_token_here

A `HF_TOKEN` environment variable, if set, takes precedence over the file.

## Units

- **GPU and Apple memory** (`memory_gib` in `data/gpus.json`) is binary GiB
  (1 GiB = 1,073,741,824 bytes), although vendors write "GB".
- **Memory bandwidth** (`memory_bandwidth_gbps`) is decimal GB/s.
- The driver-reserved gap is not modelled separately. For example, an A100 40GB
  reports 40,537 of 40,960 MiB
  ([NVIDIA MIG user guide](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/getting-started-with-mig.html)).
  `usable_fraction` covers it.

## Usable memory

A model fits when:

    weights + KV cache + overhead <= memory_gib x usable_fraction

Runtime overhead (activations, CUDA context) is inside the usable budget, the
way vLLM accounts for it. The default `overhead_gib_per_gpu` is 1.0 GiB and is
approximate.

| GPUs | Default `usable_fraction` | Basis |
|---|---|---|
| NVIDIA, AMD | 0.92 | [vLLM default through v0.33](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/config/cache.py). It is unset from v0.34. |
| Apple, above 36 GiB | 0.75 | Community-reported, not documented by Apple |
| Apple, 36 GiB and below | 0.67 | Community-reported, not documented by Apple |

On a Mac, the real limit can be read from `recommendedMaxWorkingSetSize`
(llama.cpp prints it at startup), and it can be raised with
`sudo sysctl iogpu.wired_limit_mb=N`.

`usable_fraction` and the overhead are to be editable in the UI.
