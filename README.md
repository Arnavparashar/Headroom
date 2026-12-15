# llm-memcalc

How much memory an LLM needs for inference, which GPUs it fits on, and the
fastest it could decode there. A scraper, a hand-kept GPU table, a calculation
engine (Python, and a JavaScript port that runs in the browser) and a web page
that needs no server: the site is static files.

Live: https://headroom.arnavparashar.workers.dev (Cloudflare Workers, static assets from `web/`;
see `wrangler.jsonc`). The address is set once, in `site.config.json`.

Every figure is labelled **exact**, **approximate**, an **upper bound** or a
**lower estimate**, or is reported as unavailable with a reason.

## Setup and run (Windows PowerShell)

Needs Python 3.11 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the site, then open http://127.0.0.1:8000. It is only files: the pages call the JavaScript
engine and read `web/data`. `scripts/serve.py` is a plain static server that adds what Python's own
`http.server` lacks (the right type for `.js` files, which Windows can get wrong, no caching so edits
show on a refresh, and the headers and Content-Security-Policy of `web/_headers`):

```powershell
.\.venv\Scripts\python.exe -m scripts.serve          # http://127.0.0.1:8000
```

Refresh the model data, then regenerate what the page reads:

```powershell
.\.venv\Scripts\python.exe -m scraper
.\.venv\Scripts\python.exe -m scripts.export_web
```

The list is built from **organisations, not download rank**. `data/orgs.txt` has
one Hugging Face organisation per line (`#` starts a comment). For each, the
scraper lists every repository with the `text-generation` or `image-text-to-text`
tag whose author is that organisation, however few downloads it has. (Many
current models, such as Qwen3.5 and Gemma 4, carry the second tag. Only their
text model is modelled.) Only models the calculator can use are kept in
`data/models.json` (status `ok` with a reliable parameter count). Every other
repository is written to `data/dropped.json` with its status and the reason: no
`config.json` (GGUF-only repositories), an unsupported architecture, a gated
repository, no safetensors metadata, or a parameter count that cannot be
trusted (NVFP4, MLX and packed FP4 checkpoints). The run summary prints the
counts. `--orgs` reads another file, `--workers` sets how many repositories are
processed at once (default 8). `--include` adds repositories; quote a list, because PowerShell splits on
commas: `--include "org/a,org/b"`. `--refresh` re-downloads configs that are
already cached in `data/raw/`.

`data/include.txt` lists official repositories that are always scraped even though their
organisation is not in `orgs.txt` (the Mistral instruct and base models, Yi, GPT-2, SOLAR,
Sarvam-M). It was approved by the project owner and each entry was checked to build a usable record.
`python -m scraper --recheck gated,falcon_h1` rebuilds only the dropped entries whose status or
model type is listed (and any `include.txt` repo not yet seen) and merges them into the existing
files: the quick way to pick up a newly supported architecture or newly granted access.
`python -m scraper.gguf --only a/b,c/d` looks up GGUF files for just those models.

Tests, and a printed breakdown for one model:

```powershell
.\.venv\Scripts\python.exe -m pytest
node --test tests/js/engine.test.mjs
.\.venv\Scripts\python.exe -m engine.report Qwen/Qwen3-8B --gpu h100-80gb-sxm
```

Some tests use configs of gated models and are skipped until
`tests/fetch_fixtures.py` can download them.

### Gated models

Put a Hugging Face token in a `.env` file in this folder (ignored by git). The
token's account must have accepted each model's licence on its page.

    HF_TOKEN=your_token_here

A `HF_TOKEN` environment variable, if set, takes precedence over the file.

## Data sources

| Data | Source | File |
|---|---|---|
| Model list, parameter counts, dtypes, tensor names | Hugging Face Hub API and safetensors headers | `data/models.json` (usable models), `data/dropped.json` (the rest, with reasons) |
| Architecture | each repository's `config.json`; missing fields come from transformers 5.27.1 defaults, with a warning and URL | `data/models.json` |
| GPU memory and bandwidth | vendor spec pages and datasheets, one `source_url` per entry | `data/gpus.json` |
| Native and extended context where the config is silent | model cards at pinned revisions | `data/context_limits.json` |
| Real GGUF file sizes | Hugging Face API (file sizes only, nothing downloaded) | `data/gguf_files.json` |

`data/models.json` is generated. **The GPU table and the context table are
maintained by hand**: each entry needs a `source_url` that states the figure,
and `tests/test_gpus_schema.py` checks the GPU table's shape.

Model types with layer rules: `llama`, `mistral`, `mixtral`, `qwen2`, `qwen3`,
`qwen3_moe`, `qwen3_next`, `qwen3_5_text`, `qwen3_5_moe_text`, `gemma3_text`,
`gemma4_text`, `llama4_text`, `gpt_oss`, `deepseek_v3`, `deepseek_v32`,
`deepseek_v4`, `glm4_moe_lite`, `glm_moe_dsa`, `nemotron_h`, `jamba`, `opt`,
`gpt2`, `lfm2`, `lfm2_moe` and the plain decoder LLMs `granite`, `granitemoe`,
`olmo`, `olmo2`, `olmo3`, `olmoe`, `flex_olmo`, `phi`, `phi3`, `phimoe`,
`qwen2_moe`, `glm`, `glm4`, `glm4_moe`, `deepseek_v2` (MLA, latent cache),
`falcon` (one KV head with `multi_query`, else `num_kv_heads`), `smollm3`,
`lfm3` and, added in Tier B, the text decoders of the vision-language models
`qwen2_vl`, `qwen2_5_vl` (flat hub configs), `qwen3_vl` and `qwen3_vl_moe`,
`granitemoehybrid` (Granite 4.0-H: Mamba layers keep a fixed state, only the few attention
layers grow), `falcon_h1` (every layer is attention plus a Mamba mixer: layer type
`full_with_state`, KV counted like a full layer, labelled approximate with the same
"fixed-size state is not included" warning as Granite 4.0-H) and Llama-Nemotron's `nemotron-nas` (per-layer KV heads, layers without attention
have no cache; the rules come from the repository's own modeling code at a pinned
revision, cited in `scraper/normalize.py`). For the vision-language models the weights are
the whole checkpoint (the vision encoder is loaded by servers) and the KV cache comes from the
text decoder only. Each rule is read from the transformers 5.27.1 modeling code, and the
comments in `scraper/normalize.py` cite the file and lines. Anything else
(`gemma2` and `bloom` among them) is not supported and goes to
`data/dropped.json`. Other vision wrappers (`glm4v`, ...),
hybrids with state-space layers beyond those above (`falcon_mamba`, `olmo_hybrid`)
and other models that need custom code are not supported yet.

A plain family whose `config.json` sets `sliding_window` or
`attention_chunk_size` although its attention class ignores them is not guessed:
transformers would still build a sliding cache from the leftover attribute, so
the layers are marked unknown and the KV figure is unavailable.

**Coverage of the 2026-12-15 scrape** (it changes whenever the scraper is rerun): 1,036 models
(Qwen 297, nvidia 170, allenai 112, ibm-granite 97, microsoft 65, LiquidAI 62, deepseek-ai 58,
tiiuae 54, zai-org 40, HuggingFaceTB 32, meta-llama 13, mistralai 13, google 8, openai 4,
moonshotai 3, MiniMaxAI 3, and one to two each from openai-community, 01-ai, upstage and sarvamai
through `data/include.txt`). 1,365 repositories are dropped: 314 unsupported architecture (93 model
types, the largest being `qwen` 20, `nemotron_labs_sigma` 14 and `glm4v` 8), 416 gated,
344 with no usable weights (for example no safetensors metadata, or an unverified quantization),
182 without a `config.json` and 109 excluded by name.
Every dropped repository and its reason is in `data/dropped.json`.

**Excluded by name.** `scraper/exclude.py` drops repositories that are not text
LLMs to size, before any network call, and `data/dropped.json` lists them with
status `excluded` and the reason: the Dayhoff protein language models
(`microsoft/Dayhoff-*`), `microsoft/chatbench-distilgpt2`, and the
speculative-decoding draft models (`nvidia/*-Eagle3`, `nvidia/*-Draft`, and any
organisation's `*-DFlash` and `*-DSpark`). The
`nvidia/Eagle2-*` vision-language models are kept.

DeepSeek V4 is understood (weights, MoE) but its compressed attention (CSA and
HCA) is not modelled, so its KV cache is reported unavailable instead of
approximated. In practice the one V4 checkpoint scraped stores its experts as
packed FP4, which makes its parameter count unreliable, so it is dropped
altogether.

The Hub's `safetensors.total` is not trusted when it disagrees with the Hub's
own per-dtype counts (seen on `ornith-ai/Ornith-1.0-9B`, and on a Nemotron
checkpoint that leaves out its F32 tensors). The tensor headers decide, and the
record says so in a warning.

## Web page

`web/` is plain HTML, CSS and JavaScript, with no build step. The site is called
Headroom and has four pages, each a directory index so the links need no routing:

| Page | Files |
|---|---|
| `/` landing page, with the animated pixel scene | `index.html`, `landing.css`, `landing.js`, `hero.js` |
| `/calculator/` | `calculator/index.html`, `calculator.css`, `app.js`, `search.js`, `grouping.js` |
| `/methodology/` | `methodology/index.html`, `methodology.js` |
| `/about/` | `about/index.html` |

`style.css` holds the tokens, fonts, header, footer and components shared by all
of them. Old links of the form `/?model=...` are sent on to `/calculator/`.

The calculator keeps every input in the address bar, so a link restores the view
(`model`, `ctx`, `batch`, `fmt`, `kv`, `overhead`, `gpu`, `uf`, `mtp`, `unit`,
and for the table `sort`, `dir`, `cat`, `fits`). "Max" fills the model's default
limit (`max_position_embeddings`).

Step 1 is a fuzzy search (`search.js`, a pure module tested with Node). Every word
must match the repository id, or the model type, format or architecture; letters
may be missing or swapped within a short span. Filters (organisation, size,
architecture, format) combine with AND between groups and OR inside one. Size
uses the parameter count of the model list. Architecture (MoE, vision, hybrid) and
GGUF come from the model index, `web/data/index.json`, so every filter works at
once. Variants of one model sit under one row. The three
precision buttons pick a format by its bits per weight: Full is the model's own
16-bit or 32-bit format (BF16 if it has none), 8-bit is FP8, 4-bit is Q4_K_M; the
exact format stays under Advanced.

### The browser engine and the data files

The page calculates in the browser. `web/engine/` is a port of `engine/` and of the
estimate code in `engine/estimate.py`, with the same formulas, messages and labels
(plain ES modules; no build step, no dependencies). Result objects keep the Python
field names (`per_count`, `lower_value`, ...) so the two can be compared field by field.
Python integers have no size limit and JavaScript numbers are exact only to 2^53; the
one place that matters (a GGUF file size times the active parameters, about 1e23) is done
in BigInt with Python's correctly rounded division (`web/engine/pyfmt.js`).

`python -m scripts.export_web` writes the data the page reads from `data/`:

| File | Holds |
|---|---|
| `web/data/index.json` | one compact entry per model: size, context, format, active parameters, MoE / vision / hybrid flags, whether a GGUF file exists (about 30 KB gzipped) |
| `web/data/models/<repo id>.json` | the model's full record, read when it is selected |
| `web/data/gpus.json` | the GPU table |

`python -m scripts.make_vectors` writes `tests/vectors.json`: the Python engine's answer for every
engine call the golden tests make (recorded while they run, so their hand-checked values are in
it) and for a seeded sample over all models, formats, contexts, batch sizes, KV precisions and
GPUs, plus the answers to estimate requests (`engine/estimate.py`, whose response shape is in `engine/schemas.py`). `node --test tests/js/engine.test.mjs`
runs each case through the JavaScript engine and requires an identical result. The vectors carry
the records they use, so a data refresh does not change them; a Python test fails when
`engine/` changes after they were written, and another when `web/data` is
out of date. After changing the Python engine, run `make_vectors`, then fix the port until the
Node test passes.

Browser checks live in `tests/browser/` (`python tests/browser/run.py`). They serve `web/` with
`scripts/serve.py` (plain static files, with the headers and Content-Security-Policy of
`web/_headers`) and fail if a page makes a request that is refused or a file is missing. They need
Node, the `playwright-core` package (on `NODE_PATH`) and a Chromium build (set
`CHROMIUM` to its executable).
To check a deployed site instead, run `node tests/browser/ui.js <screenshots-folder>` with `SITE_URL` set to its address.


### Estimate requests and messages

`engine.estimate.estimate_request(models, gpus, body)` is the Python reference for what the page asks
the engine: `model_id`, `context_tokens` and `weight_format` are required; `batch`, `kv_bits`,
`overhead_gib_per_gpu`, `include_mtp` and `gpu_id` are optional; `gpu_count` and `usable_fraction` are
accepted only with a `gpu_id`; unknown fields are refused. GPU memory fields end in `_gib`; model sizes
are in bytes. A model whose KV cache cannot be computed gives null KV figures and a reason.

Every message in a response (`warnings` on the estimate, each figure and each GPU row) is an
object `{"kind", "text"}`. The engine tags it: `"warning"` says a figure may be off or needs
action; `"assumption"` says how it was worked out. The page sorts by the tag, not by the wording.
A note stored in a model record (`warnings` in `web/data/models/<id>.json`) is a plain string and
comes through as a `"warning"`.

### Not in version 1

Loading any Hugging Face repository by name, and a page for each model, are planned for later.
There was a FastAPI server for local development; it was retired when the site became static.

## Formulas

`T` is context tokens, `t` the number of GPUs, `B` the batch size.

### Weights

    weight bytes = parameters x bpw / 8

`parameters` is the Hub's safetensors total (recounted from the tensor headers
when it disagrees with the Hub's per-dtype counts), minus tensors that are never
loaded: a stored `lm_head.weight` when the config ties it to the input
embedding, GPT-2's causal-mask buffers, and the k/v projections of Gemma 4
layers that reuse another layer's KV. With `include_mtp` off, the MTP weights
are subtracted too. They are measured from the headers as tensors in layers
past `num_hidden_layers` (DeepSeek V3, GLM-4.7, GLM-5) or under an `mtp.`
prefix (Qwen3.5, Nemotron-H, DeepSeek V4). If a config declares MTP layers and
the checkpoint stores none, the count is 0 and there is nothing to toggle.

MXFP4 checkpoints (gpt-oss) are only partly quantized, so they are sized from
their own per-dtype counts:

    bytes = MXFP4 values x 4.25 / 8 + the other tensors at their stored precision

### KV cache

Elements per layer for one sequence, summed over all layers:

| Layer type | Elements | Notes |
|---|---|---|
| full | `2 x num_kv_heads x head_dim x T` | keys and values |
| sliding window | `2 x num_kv_heads x head_dim x min(T, window)` | |
| chunked | `2 x num_kv_heads x head_dim x min(T, chunk)` | approximate |
| MLA | `(kv_lora_rank + qk_rope_head_dim) x T` | |
| MLA + indexer, DeepSeek V3.2 | the MLA figure, plus `index_head_dim x T` keys and `index_head_dim / 128 x T` scales | keys are FP8 and scales FP32, whatever the KV precision |
| MLA + indexer, GLM-5 | the MLA figure, plus `index_head_dim x T` keys **only in layers that run an indexer** | keys at the chosen KV precision, as the transformers cache stores them; **upper bound**, because a serving engine may store them as FP8 |
| linear attention / recurrent | 0 | approximate: the fixed state is not counted |
| no cache | 0 | exact: a layer with no attention state (Nemotron-H MoE and MLP layers; Gemma 4 layers that reuse another layer's KV) |
| unknown | the whole KV figure is unavailable | DeepSeek V4's compressed attention is marked this way |

Full and sliding layers may carry their own `num_kv_heads` and `head_dim`, which
replace the model's. Only Gemma 4 sets them: its full layers use
`global_head_dim` (512) and, when `attention_k_eq_v` is true,
`num_global_key_value_heads`. Elements are summed per KV-head count, and each
group is split across GPUs by its own head count. In GLM-5 `indexer_types`
says which layers hold indexer keys (21 of 78 in GLM-5.2; every layer in
GLM-5, whose config has no `indexer_types`).

Hybrid models count only layers with a growing cache: Qwen3.5 and Qwen3-Next
(3 Gated DeltaNet layers, then 1 full), Nemotron-H (Mamba layers keep a fixed
state; attention layers cache K and V). The fixed-state warning stays.

    KV bytes = elements x B x bits / 8

`bits` is 32, 16, 8 or 4 (the indexer's parts keep their own). `head_dim` is
`hidden_size / num_attention_heads` where the config does not give it. The index
key layout follows
[DeepSeek's inference code](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/inference/model.py).

### Fit under tensor parallelism

    per-GPU weights  = weight bytes / t
    per-GPU KV       = per-head KV x max(1, num_kv_heads / t) / num_kv_heads
                       (each head-count group by its own num_kv_heads)
                       + the whole MLA cache and indexer keys (not split)
    per-GPU overhead = overhead_gib_per_gpu x 2^30

    fits if weights + KV + overhead <= memory_gib x 2^30 x usable_fraction

`t > 1` is allowed only if `num_attention_heads` divides by `t`, and the KV
heads can be split (`num_kv_heads % t == 0`) or replicated
(`t % num_kv_heads == 0`). The counts tried are the GPU's `allowed_counts`.

### Max context

The largest `T` that passes the fit at a given GPU count, found by binary
search, capped at the higher of `max_position_embeddings` and the extended
limit. A second figure capped at the native length (or, for models with a model
card entry, the default limit) is given when that is lower.

### Decode speed ceiling

An upper bound on tokens per second over all sequences. It is **not** a
prediction.

    tokens/s = B x per-GPU bandwidth / per-GPU bytes read per step
    per-GPU bytes = active weight bytes / t + that GPU's KV read

- Bandwidth is `memory_bandwidth_gbps x 1e9`.
- Active parameters, for MoE:
  `(total - MTP - vision - untied input embedding) - (experts - experts_per_token) x matrices x expert_input_size x expert_intermediate_size x moe_layers`.
  `matrices` is 3 (gate, up, down), or 2 for Nemotron-H whose experts have no
  gate; `expert_input_size` is `hidden_size`, or `moe_latent_size` for
  Nemotron-H's latent MoE. This is an estimate. Gemma 4 models with per-layer
  input embeddings get no estimate (their lookup table is not read in full).
- Input embedding: a decode step reads one row of it but all of `lm_head`, so with untied
  embeddings the input embedding table is left out of the active parameters (it stays in the
  weight memory). With tied embeddings the one matrix is counted once, as the output layer.
  `input_embedding_params` is measured from the safetensors headers (0 when tied); the 13
  repositories where no single input embedding tensor can be identified (the
  DeepSeek ESFT adapters and an MTP-only Nemotron checkpoint) keep it in the count, are marked approximate and say so. For an
  MXFP4 checkpoint it is skipped at its stored precision (BF16), the inactive experts at
  MXFP4. Position embeddings (GPT-2's `wpe`, OPT's) are not separated. 
  `python -m scraper --rebuild all` re-measures every record.
- MTP layers the config does not declare: Qwen3-Next's checkpoint stores one (`mtp.*`) that
  transformers ignores on load (`modeling_qwen3_next.py:1039`). They are counted from the
  tensor names (`MTP_IN_CHECKPOINT` in `scraper/normalize.py`) and treated like declared MTP
  layers; left in, the layer's 512 experts counted as active and the estimate was 5.21B.
- Checking the estimate: `data/stated_active_params.json` holds the active counts that model
  cards state (read on 2026-12-15, with the card's own wording and rounding). The "differs by
  more than 15%" warning compares with that figure first and with the `A3B` in the name only if
  the card states none. Cards round: Qwen3-Next's "3B activated" against our 3.56B (its lm_head
  alone is 0.31B) and LFM2.5-24B-A2B's "2B" against 2.45B, which is the figure on its MLX
  conversion's card, still warn and quote the card. `Nemotron-Labs-TwoTower` (two towers
  under one tower's config) is unsupported.
- Vision-language models: the vision encoder and the projector into the language model stay
  in the weight memory (servers load them) but are left out of the active parameters,
  because they run only while an image is read, not in a decode step. `vision_params` is
  measured from the safetensors tensor headers (names in `scraper/params.py`
  `VISION_PREFIXES`, taken from the 191 multimodal repositories); if the vision tensors
  are in a packed quantization or the headers cannot be read, the model has no active
  count rather than a guess. A model's real GGUF file is the text model only, so its
  active share is taken of the parameters outside the encoder. Audio encoders are not
  separated out. `python -m scraper --rebuild multimodal` re-measures them.
- The KV read is the GPU's KV heads for normal attention, and the whole cache
  for MLA.
- With DeepSeek Sparse Attention one step reads the latent cache for
  `min(T, index_topk)` tokens and the indexer keys for all `T`. Memory still
  stores all `T` for both.

## Defaults

| Setting | Default | Source or reason |
|---|---|---|
| `usable_fraction`, NVIDIA and AMD | 0.92 | [vLLM through v0.33.0](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/config/cache.py); unset from v0.34 |
| `usable_fraction`, Apple above 36 GiB | 0.75 | community-reported, not documented by Apple |
| `usable_fraction`, Apple 36 GiB and below | 0.67 | community-reported, not documented by Apple |
| `overhead_gib_per_gpu` | 1.0 GiB | approximate; inside the usable budget, the way vLLM accounts for it |
| `include_mtp` | on | the published checkpoint includes the MTP weights |
| `batch` | 1 | |
| `kv_bits` | 16 | |
| Context length (web page) | 4096 | |
| Weight format (web page) | the model's published format, if the record shows it; otherwise you choose | |

On a Mac, the real memory limit can be read from
`recommendedMaxWorkingSetSize` (llama.cpp prints it at startup) and raised with
`sudo sysctl iogpu.wired_limit_mb=N`.

### Bits per weight

| Format | bpw | Exactness |
|---|---|---|
| FP32 | 32 | exact |
| BF16, FP16 | 16 | exact |
| FP8, INT8 | 8 | exact |
| GGUF Q8_0 | 8.5 | lower estimate |
| GGUF Q6_K | 6.5625 | lower estimate |
| GGUF Q5_K | 5.5 | lower estimate |
| GGUF Q4_K, Q4_0 | 4.5 | lower estimate |
| GGUF Q5_K_M | 5.7036 | lower estimate |
| GGUF Q4_K_M | 4.8944 | lower estimate |
| AWQ 4-bit, GPTQ 4-bit (group 128) | 4.15625 | approximate |
| MXFP4 (its quantized part only) | 4.25 | approximate overall |

"Exact" means exact for a tensor stored entirely in that format; real runtimes
may keep some tensors at higher precision. **Every GGUF format is a lower estimate** when
no real file is known, even Q8_0 and Q6_K: the block sizes are exact, but a file also holds a
header and the tokenizer and keeps some tensors at higher precision (see Validation below).

**Real GGUF files.** `python -m scraper.gguf` asks the Hub API (sizes only, nothing is
downloaded) for GGUF repositories that declare themselves a quantization of each model
(`base_model:quantized:<repo>`), reads the size of every quantization file in the one it
picks, and writes `data/gguf_files.json`: repository, file name, quantization, bytes and
URL. The repository is chosen in this order: the model's own organisation, then
`ggml-org`, then the most downloaded. A candidate's name must end with the model's name,
and its GGUF parameter count must be 0.6 to 1.1 times ours (vision encoders and MTP
weights are separate files, so it can be lower). Encoder, draft, adapter and `imatrix`
files are skipped, sharded files are summed, incomplete shard sets are dropped, and a file
whose bits per weight is not within 0.85 to 1.35 times the table figure of its format is
dropped as not being this model's weights. When the selected format is a GGUF quantization
the model has a file for, the weights are that file's size, **approximate** (the page cites
the file; decode reads the active share of it), and the multi-token-prediction switch has
no effect, because the file holds the text model only. Otherwise the table figure is used and
labelled **lower estimate**.

**What "lower estimate" means, and what it does not.** Every one of the 16 files measured in the five
repositories under Validation below came out larger than the table figure, by 0.1% to
15%, so the figure is read as a floor. That rests on 16 measured files from five repositories; it is **not a
guaranteed bound**, and a quantization recipe that stores tensors more cheaply than the
table assumes could break it. A total built from a lower estimate and exact figures is a
lower estimate; with an upper bound it is approximate (the two point in opposite
directions). GGUF block layouts are from
[llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/ggml/src/ggml-common.h),
and the two `_M` mixes are its
[measurements on Llama-3.1-8B](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/tools/quantize/README.md).
MXFP4 is from the
[OCP MX specification v1.1](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf),
page 10.

### Units

- GPU and Apple memory (`memory_gib`) is binary GiB (2^30 bytes), although
  vendors write "GB".
- Memory bandwidth is decimal GB/s.
- The driver-reserved part of memory is not modelled separately;
  `usable_fraction` covers it.

## Context limits

- **Default limit**: `max_position_embeddings` in the config.
- **Native limit**: the trained length, where a model card states it.
- **Pre-YaRN length** (or **pre-scaling length** for llama3 scaling): the
  `original_max_position_embeddings` in the config's `rope_scaling`, used when
  no card states a native limit. It is labelled this way because it comes from
  the scaling settings, not from a statement about training.
- **Extended limit**: what the model reaches with YaRN or another rope scaling.

A context above `max_position_embeddings` is still computed, with a warning that
gives the native and extended limits and their source, where known. Where a
model card says the extension must be switched on, the warning gives the
settings and the card's caveat.

For Qwen3 4B, 8B, 14B and 32B the
[model cards](https://huggingface.co/Qwen/Qwen3-8B) give 32,768 native and
131,072 with YaRN, while the config's default limit is 40,960 (32,768 output +
8,192 prompt). Nothing is warned up to 40,960. Above it, YaRN must be enabled
(`rope_type` yarn, `factor` 4.0, `original_max_position_embeddings` 32768), and
the cards say static YaRN may hurt quality on shorter texts.

## Validation against real files

`data/validation.json` holds what was checked and how. Nothing is downloaded for these checks.

### GGUF weight sizes (done)

`python -m validation.weights` asks the Hugging Face API for the size of every `.gguf` file and for the GGUF's own parameter count (`gguf.total`), and compares `bytes × 8 ÷ parameters` with the bits per weight in `engine/formats.py`.
Five repositories were read: Qwen3-4B, Gemma 3 4B, Qwen3.5-4B, Nemotron-3-Nano-4B and Moonlight-16B-A3B.

| Format | Result | Reading |
|---|---|---|
| FP16, BF16 | within 0.2% | file header and tokenizer only |
| Q8_0 | within 0.3% | the file adds a header and tokenizer; the table figure is a lower estimate |
| Q6_K | 0.2% on Qwen3-4B, 8.3% on Moonlight | a few tensors are kept at higher precision |
| Q4_0 | 1.2% on Moonlight | |
| Q5_K_M, Q4_K_M | 0.8% to 15% below the file | see below |

**Q4_K_M and Q5_K_M are approximate, and the spread is real.** Our 4.8944 and 5.7036 bits per weight were measured on Llama-3.1-8B. Q4_K_M files observed here: 4.97 (Qwen3-4B, our figure 1.5% low), 5.13 (Gemma 3 4B, 4.7% low), 5.28 (Moonlight, 7.3% low), 5.71 (Nemotron-3-Nano-4B, 14.3% low) and 5.77 (Qwen3.5-4B, 15.1% low). The two largest gaps are hybrid models with linear-attention or state-space layers. The cause was not checked (it needs the tensor list inside the file, which means downloading part of it), so treat the explanation as a guess: those layers probably keep tensors at higher precision than Q4_K.
For these architectures the Q4_K_M figure can be 15% too low. That is why the table figure is labelled a lower estimate, and why a real file is used when one exists.

Formats we do not list (Q2_K, Q3_K_*, Q4_K_S, Q5_0, Q5_K_S, IQ*) are recorded with their observed bits per weight and no comparison.

**Parameter counts.** For Qwen3-4B, Nemotron-3-Nano-4B and Moonlight our count equals the GGUF's, to within 1,728 weights. Qwen3.5-4B differs by 333.5 million: our count covers the whole checkpoint, vision tower included (the GGUF keeps that in a separate `mmproj` file of 675.6 MB, about 338 million 16-bit weights), and the 120.6 million MTP weights sit in a separate `mtp` file.
Gemma 3 4B is not in our model list (its configuration is gated), so only the observed figures are recorded for it.

### KV cache (not done yet)

The plan is a cut-down model per layer type, built from the real `config.json` with random weights on CPU, run for T tokens, with the bytes in the transformers cache summed and compared with our engine.
It needs PyTorch. The copy installed in the system Python and a fresh CPU wheel from PyPI in an isolated venv were both blocked by a Windows Application Control policy (WinError 4551), which was not worked around, so **the KV check has not run** and the KV figures are validated only by the hand-computed golden tests in `tests/test_engine.py` and the transformers source citations in `scraper/normalize.py`.

### RTX 3050 6GB Laptop bandwidth

NVIDIA publishes no bandwidth for this part and gives its memory width only as the range "64 - 128-bit" for the whole RTX 3050 Laptop family. `data/gpus.json` holds **168 GB/s, labelled derived**:

    bus width  = 3 GDDR6 chips (6 GiB = 3 x 2 GB) x 32 bits = 96 bits
    data rate  = max memory clock 7001 MHz (nvidia-smi -q -d CLOCK, measured on this machine) x 2 = 14 Gbps
    bandwidth  = 96 x 14 / 8 = 168 GB/s

The doubling is the double-data-rate formula in NVIDIA's blog "How to Implement Performance Metrics in CUDA C/C++" and assumes nvidia-smi reports the same clock. It is a peak figure: laptop power limits can lower real clocks. The derivation is in the entry's notes and in `data/validation.json`.

## Known limitations

- No prefill or activation modelling beyond the fixed overhead.
- Speed is a ceiling, not a prediction.
- Multi-node setups are not modelled.
- Embeddings and `lm_head` kept at higher precision than the chosen format are
  not modelled.
- The fixed state of recurrent and linear-attention layers is excluded.
- Scale and zero-point overhead of an 8-bit or 4-bit KV cache is not modelled.
- Scale tensors stored beside FP8 weights are not counted (for example 166 MB
  on DeepSeek V3.2).
- Sliding-window layers assume the runtime keeps only the window. One that
  allocates the full context uses more.
- Under tensor parallelism, weights are split evenly; replicated embeddings and
  norms are ignored.
- Gated models need `HF_TOKEN` and accepted licences. A gated repository the
  token cannot open is dropped and listed in `data/dropped.json`.
- Models dropped for unusable weights (NVFP4, MLX, packed FP4, no safetensors)
  are not offered at all; they are listed in `data/dropped.json`.
- DeepSeek V4's compressed-attention cache and the Gemma 4 per-layer-embedding
  lookup tables are not modelled.
- Nemotron-H's Mamba state and the Gated DeltaNet state of Qwen3.5 are fixed
  size and excluded; Gemma 4's sliding layers, like all others, count the
  window rather than window minus one token.
- Cost is not included.

## Licence

MIT, copyright 2026 Arnav Parashar: see `LICENSE`. The self-hosted fonts keep their own licences
(SIL Open Font License), published next to them in `web/fonts/`.
