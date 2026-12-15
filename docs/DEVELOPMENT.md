# Development

How to run Headroom locally, where its data comes from, how the page and its JavaScript engine are
built, and how they are tested. How the numbers are calculated is in [METHODOLOGY.md](METHODOLOGY.md).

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

## Deploying

The site is the files in `web/`. `wrangler.jsonc` serves that folder as Cloudflare Workers static
assets, and `web/_headers` sets the security headers and Content-Security-Policy. The site's own
address, the GitHub link and the licence line are written into the pages from `site.config.json` by
`python -m scripts.apply_site`; edit that file, not the HTML.

## Project structure

See the collapsible tree in the [README](../README.md#project-structure).
