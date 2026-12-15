<p align="center">
  <img src="web/favicon.svg" width="88" height="88" alt="Headroom logo">
</p>

<h1 align="center">Headroom</h1>

<p align="center">
  <b>Know if your model fits before you rent the GPU.</b>
</p>

<p align="center">
  <a href="https://headroom.arnavparashar.workers.dev"><img alt="Live site" src="https://img.shields.io/badge/live%20site-open-ff8a3d?style=flat-square"></a>
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-blue?style=flat-square"></a>
  <a href="tests"><img alt="Tests passing" src="https://img.shields.io/badge/tests-passing-brightgreen?style=flat-square"></a>
  <a href="https://headroom.arnavparashar.workers.dev/calculator/"><img alt="1,036 models" src="https://img.shields.io/badge/models-1%2C036-ff8a3d?style=flat-square"></a>
</p>

<p align="center">
  <a href="https://headroom.arnavparashar.workers.dev">
    <img src="docs/assets/landing.png" alt="The Headroom landing page: &quot;Will it fit?&quot;" width="860">
  </a>
</p>

## What it does

Pick an open-weight language model and the context length you want. Headroom tells you how much
memory it needs (weights and KV cache), which GPUs hold it and how many you need, the longest context
that fits, and the fastest it could decode. It reads each model's real configuration and files, and
it says how far to trust every number.

<p align="center">
  <a href="https://headroom.arnavparashar.workers.dev/calculator/?model=Qwen/Qwen3-8B&amp;ctx=32768&amp;gpu=h100-80gb-sxm">
    <img src="docs/assets/calculator.png" alt="The calculator: Qwen3-8B at 32K tokens fits on one H100 80GB with 52.84 GiB to spare" width="860">
  </a>
</p>

## Features

- **1,036 open models** from 20 organisations, read from each model's own configuration and weight files.
- **GPU fit and maximum context** for 24 GPUs (NVIDIA, AMD and Apple), with the number of GPUs needed.
- **Decode speed ceiling** for each GPU: an upper bound, not a prediction.
- **Every number is labelled** exact, approximate, an upper bound or a lower estimate, or shown as
  unavailable with the reason.
- **Runs entirely in the browser.** The site is static files with no backend and no account.
- **Shareable links.** Every setting is kept in the address, so a link restores the view.

## How it works

1. **Pick a model.** Search by name, family or architecture, and filter by organisation, size and format.
2. **Set it up.** Choose the context length, precision, batch size and a GPU.
3. **Read the answer.** Weights plus KV cache plus a fixed overhead are compared with each GPU's
   usable memory. The formulas and their sources are on the
   [Methodology page](https://headroom.arnavparashar.workers.dev/methodology/) and in
   [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Quick start

The site is plain files. You need Python 3.11 or later and nothing else to run it:

```
git clone https://github.com/Arnavparashar/Headroom.git
cd Headroom
python -m scripts.serve
```

Then open http://127.0.0.1:8000.

To run the tests, install the requirements first (`pip install -r requirements.txt`), then
`python -m pytest` and `node --test tests/js/engine.test.mjs`. Refreshing the model data, the scraper,
the browser engine and the browser checks are described in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Project structure

<details>
<summary>Show the folders and what is in them</summary>

```
data/         scraped model records, dropped models with reasons, the hand-kept GPU and context tables
engine/       the calculation engine (Python): memory, KV cache, GPU fit, speed, the estimate request
scraper/      builds data/ from the Hugging Face Hub (configs, safetensors headers, GGUF file sizes)
validation/   checks the weight-size table against real GGUF files
web/          the site: plain HTML, CSS and JavaScript, no build step
  engine/     the same calculation engine in JavaScript, run in the browser
  data/       what the pages read, exported from data/ (an index, one file per model, the GPU table)
  _headers    security headers and Content-Security-Policy
scripts/      serve the site locally, export web/data, write the test vectors, apply site.config.json
tests/        Python tests, the JavaScript engine test, the browser checks, the shared test vectors
docs/         DEVELOPMENT.md, METHODOLOGY.md and the README images
site.config.json  the site's address, GitHub link and licence, written into the pages
wrangler.jsonc    Cloudflare Workers static-assets deployment of web/
```

</details>

## Report a wrong number

If a figure looks wrong, [open an issue](https://github.com/Arnavparashar/Headroom/issues/new). Say which
model and settings you used (the calculator's address bar has a link that restores them), which number
looks wrong, and what it should be and where you checked.

## Documentation

- [docs/METHODOLOGY.md](docs/METHODOLOGY.md): formulas, defaults, context limits, validation and known limitations.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): setup, the scraper and its data sources, the web page and the browser engine, tests.

## Licence

MIT, copyright 2026 Arnav Parashar: see [LICENSE](LICENSE). The self-hosted fonts keep their own
licences (SIL Open Font License), published next to them in `web/fonts/`.
