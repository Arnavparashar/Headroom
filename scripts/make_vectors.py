"""Write tests/vectors.json: what the Python engine answers, for the JavaScript engine to match.

    python -m scripts.make_vectors

The file holds two kinds of case.

  golden  Every call the Python golden tests make to the engine (tests/test_engine.py) and to the
          estimate function (tests/test_api.py), recorded with its arguments and its answer
          while those tests run. Their hand-checked expected values are therefore in here, with
          the synthetic records they use.
  sample  A broad, seeded sample over the real models: every model, many formats, contexts,
          batch sizes, KV precisions, GPU counts and GPUs, through each engine function and
          through the API's estimate endpoint (the HTTP answer itself).

tests/js/engine.test.mjs runs every case through web/engine/ and requires an identical answer:
every number, message and label. The file carries the records and GPUs it uses, so it does not
change when the weekly scrape updates data/. It records a hash of the engine code it was made
from; a Python test fails when that changes, which says to run this again.
"""

import dataclasses
import hashlib
import inspect
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import context, formats, gpu_fit, memory, speed  # noqa: E402
from engine.data import DATA_DIR, load_gpus, load_models  # noqa: E402
from engine.results import kind_of  # noqa: E402
from engine.settings import Settings  # noqa: E402

OUT = ROOT / "tests" / "vectors.json"
SEED = 20261215
VERSION = 1

MODELS = load_models()
GPUS = load_gpus()
FORMAT_IDS = list(formats.FORMATS)


# ---------------------------------------------------------------- hashing what the file depends on

def source_hash() -> str:
    """A hash of the engine and the API's estimate code, the code the vectors are the answers of."""
    digest = hashlib.sha256()
    names = sorted([*(ROOT / "engine").glob("*.py"), ROOT / "api" / "estimate.py", ROOT / "api" / "schemas.py"])
    for path in names:
        digest.update(path.name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


# ---------------------------------------------------------------- encoding arguments and answers

class Table:
    """Records and GPUs that are not the real ones are stored once, under a short key."""

    def __init__(self):
        self.records: dict[str, dict] = {}
        self.used_models: set[str] = set()   # real records the cases refer to; they are embedded
        self.used_gpus: set[str] = set()

    def model(self, record: dict):
        real = MODELS.get(record.get("repo_id"))
        if real is not None and real == record:
            self.used_models.add(record["repo_id"])
            return {"$model": record["repo_id"]}
        text = json.dumps(record, sort_keys=True, default=str)
        key = "r" + hashlib.sha1(text.encode()).hexdigest()[:10]
        self.records.setdefault(key, json.loads(json.dumps(record, default=str)))
        return {"$record": key}

    def gpu(self, gpu: dict):
        real = GPUS.get(gpu.get("id"))
        if real is not None and real == gpu:
            self.used_gpus.add(gpu["id"])
        return {"$gpu": gpu["id"]} if real is not None and real == gpu else {"$gpu_inline": gpu}


def answer(value):
    """An engine result as plain JSON. Messages become {text, kind}."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        out = {}
        for field in dataclasses.fields(value):
            item = getattr(value, field.name)
            if field.name == "warnings":
                out[field.name] = [{"text": str(m), "kind": kind_of(m)} for m in item]
            else:
                out[field.name] = answer(item)
        return out
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, (list, tuple)):
        return [answer(v) for v in value]
    if isinstance(value, dict):
        return {k: answer(v) for k, v in value.items()}
    if isinstance(value, float) and value != value or value in (float("inf"), float("-inf")):
        raise ValueError("a non-finite number cannot be a test vector")
    return value


def encode(table: Table, name: str, value):
    if name == "model":
        return table.model(value)
    if name == "gpu":
        return table.gpu(value)
    if name == "gpus":
        return [table.gpu(g) for g in value]
    if name == "settings":
        return dataclasses.asdict(value)
    if name == "request":
        return value.model_dump(mode="json")
    if name == "fmt":
        return {"$format": value.id} if formats.FORMATS.get(value.id) == value else {"$format_inline": dataclasses.asdict(value)}
    if name == "elements":
        return answer(value)
    if name == "part":
        return dataclasses.asdict(value)
    return value


# What each recorded function is called in the file and which arguments it takes, in order.
FUNCTIONS = {
    "context_limits": (context, "context_limits"),
    "context_warning": (context, "context_warning"),
    "weight_bytes": (memory, "weight_bytes"),
    "active_weight_bytes": (memory, "active_weight_bytes"),
    "model_weight_bytes": (memory, "model_weight_bytes"),
    "kv_elements": (memory, "kv_elements"),
    "kv_bytes": (memory, "kv_bytes"),
    "head_share": (memory, "head_share"),
    "part_share": (memory, "part_share"),
    "part_bytes": (memory, "part_bytes"),
    "usable_budget": (gpu_fit, "usable_budget"),
    "tensor_parallel_problem": (gpu_fit, "tensor_parallel_problem"),
    "fit": (gpu_fit, "fit"),
    "max_context": (gpu_fit, "max_context"),
    "kv_bytes_read": (speed, "kv_bytes_read"),
    "decode_ceiling": (speed, "decode_ceiling"),
    "native_format": (formats, "native_format"),
}


class Cases:
    def __init__(self):
        self.table = Table()
        self.items: list[dict] = []
        self.seen: set[str] = set()

    def add(self, kind: str, fn: str, args: dict, expect: dict):
        case = {"kind": kind, "fn": fn, "args": args, "expect": expect}
        key = json.dumps([fn, args], sort_keys=True)
        if key in self.seen:
            return
        self.seen.add(key)
        self.items.append(case)

    def call(self, kind: str, fn: str, python_fn, **named):
        """Run the Python function and store the call. A ValueError is a recorded answer."""
        args = {k: encode(self.table, k, v) for k, v in named.items()}
        try:
            out = {"value": answer(python_fn(*named.values()))}
        except ValueError as error:
            out = {"error": str(error)}
        self.add(kind, fn, args, out)


# ---------------------------------------------------------------- golden: record the tests' calls

class Recorder:
    """A pytest plugin: wraps the engine functions and notes every call the tests make."""

    def __init__(self, cases: Cases):
        self.cases = cases
        self.depth = 0
        self.count = 0
        self.on = True   # off once the tests are over: later calls are not the tests'

    def wrap(self, name: str, original):
        signature = inspect.signature(original)

        def recorded(*args, **kwargs):
            if self.depth or not self.on:  # a call made by the engine itself, not by a test
                return original(*args, **kwargs)
            self.depth += 1
            try:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                named = dict(bound.arguments)
                try:
                    value = original(*args, **kwargs)
                except ValueError as error:
                    self.store(name, named, {"error": str(error)})
                    raise
                self.store(name, named, {"value": answer(value)})
                return value
            finally:
                self.depth -= 1

        recorded.__wrapped__ = original
        return recorded

    def store(self, name, named, expect):
        try:
            args = {k: encode(self.cases.table, k, v) for k, v in named.items()}
            json.dumps(args)
        except (TypeError, ValueError):
            return  # an argument that is not plain data (a mock or a test double)
        self.cases.add("golden", name, args, expect)
        self.count += 1

    def pytest_collection_finish(self, session):
        import api.estimate
        import api.main

        wrappers = {}
        for name, (module, attr) in FUNCTIONS.items():
            wrappers[getattr(module, attr)] = self.wrap(name, getattr(module, attr))
        original_estimate = api.estimate.estimate
        wrappers[original_estimate] = self.wrap("estimate", original_estimate)
        for module in list(sys.modules.values()):
            name = getattr(module, "__name__", "")
            if not name.startswith(("engine", "api", "tests")):
                continue
            for attr, value in list(vars(module).items()):
                if callable(value) and value in wrappers:
                    setattr(module, attr, wrappers[value])


def record_golden(cases: Cases) -> int:
    recorder = Recorder(cases)
    code = pytest.main(
        ["tests/test_engine.py", "tests/test_api.py", "-q", "-x", "-p", "no:cacheprovider"],
        plugins=[recorder],
    )
    recorder.on = False
    if code != 0:
        sys.exit("the golden tests fail, so no vectors were written")
    return recorder.count


# ---------------------------------------------------------------- sample over the real models

CONTEXTS = [0, 1, 512, 4096, 8192, 32768, 131072, 262144, 1_000_000]
BATCHES = [1, 1, 2, 8, 32, 64, 256]
OVERHEADS = [0, 0.5, 1.0, 1.0, 2.5]
FRACTIONS = [None, None, None, 0.5, 0.85, 1.0]
COUNTS = [2, 3, 4, 5, 6, 8, 16]


def settings_for(rng: random.Random, format_id=None, context_tokens=None) -> Settings:
    return Settings(
        format_id=format_id or rng.choice(FORMAT_IDS),
        context_tokens=rng.choice(CONTEXTS) if context_tokens is None else context_tokens,
        batch=rng.choice(BATCHES),
        kv_bits=rng.choice(memory.KV_BITS),
        overhead_gib_per_gpu=rng.choice(OVERHEADS),
        usable_fraction=rng.choice(FRACTIONS),
        include_mtp=rng.random() < 0.7,
    )


def sample(cases: Cases) -> None:
    rng = random.Random(SEED)
    gpu_list = list(GPUS.values())
    for repo_id in sorted(MODELS):
        model = MODELS[repo_id]
        native = formats.native_format(model)
        gguf = sorted(model.get("gguf_files") or {})

        cases.call("sample", "native_format", formats.native_format, model=model)
        cases.call("sample", "context_limits", context.context_limits, model=model)
        declared = model.get("max_position_embeddings") or 4096
        for tokens in {declared, declared + 1, declared * 2}:
            cases.call("sample", "context_warning", context.context_warning, model=model, context_tokens=tokens)

        # KV cache
        for tokens in {0, 4096, rng.choice(CONTEXTS), min(declared, 131072)}:
            cases.call("sample", "kv_elements", memory.kv_elements, model=model, context_tokens=tokens)
        elements = memory.kv_elements(model, rng.choice(CONTEXTS))
        cases.call("sample", "kv_bytes", memory.kv_bytes, elements=elements,
                   batch=rng.choice(BATCHES), kv_bits=rng.choice(memory.KV_BITS))

        # Weights: the model's own format, one other format, MXFP4 where the checkpoint is one
        # (elsewhere it is unavailable, which a few models show) and any real GGUF file.
        other = rng.choice([f for f in FORMAT_IDS if f != "MXFP4"])
        mxfp4 = ["MXFP4"] if model.get("quant_method") == "mxfp4" or rng.random() < 0.03 else []
        wanted = list(dict.fromkeys([native or "BF16", other, *mxfp4, *gguf]))
        for format_id in wanted:
            for include_mtp in ([True, False] if model.get("num_nextn_predict_layers") is not None or rng.random() < 0.1 else [True]):
                cases.call("sample", "model_weight_bytes", memory.model_weight_bytes,
                           model=model, fmt=formats.FORMATS[format_id], include_mtp=include_mtp)
            cases.call("sample", "active_weight_bytes", memory.active_weight_bytes,
                       model=model, fmt=formats.FORMATS[format_id])

        # Fit, maximum context, decode ceiling
        for _ in range(2 if len(cases.items) % 3 == 0 else 1):
            gpu = rng.choice(gpu_list)
            settings = settings_for(rng, format_id=rng.choice(wanted))
            cases.call("sample", "fit", gpu_fit.fit, model=model, settings=settings, gpu=gpu)
            count = rng.choice(gpu["allowed_counts"])
            cases.call("sample", "max_context", gpu_fit.max_context, model=model, settings=settings, gpu=gpu, count=count)
            cases.call("sample", "kv_bytes_read", speed.kv_bytes_read, model=model, settings=settings, count=count)
            cases.call("sample", "decode_ceiling", speed.decode_ceiling, model=model, settings=settings, gpu=gpu, count=count)
        cases.call("sample", "tensor_parallel_problem", gpu_fit.tensor_parallel_problem,
                   model=model, count=rng.choice(COUNTS))


def sample_budgets(cases: Cases) -> None:
    for gpu in GPUS.values():
        for fraction in (None, 0.5, 1.0):
            cases.call("sample", "usable_budget", gpu_fit.usable_budget, gpu=gpu, settings=Settings(usable_fraction=fraction))
    # A GPU whose usable fraction is not confirmed.
    unknown = {**next(iter(GPUS.values())), "id": "test-null-fraction", "usable_fraction": None}
    cases.call("sample", "usable_budget", gpu_fit.usable_budget, gpu=unknown, settings=Settings())
    cases.call("sample", "usable_budget", gpu_fit.usable_budget, gpu=unknown, settings=Settings(usable_fraction=0.9))


def sample_settings(cases: Cases) -> None:
    """Valid and invalid settings: the JavaScript constructor must refuse what Python refuses."""
    for fields in (
        {}, {"format_id": "Q4_K_M"}, {"format_id": "NOPE"}, {"context_tokens": -1}, {"context_tokens": 0},
        {"batch": 0}, {"batch": 3}, {"kv_bits": 7}, {"kv_bits": 4}, {"overhead_gib_per_gpu": -0.1},
        {"overhead_gib_per_gpu": 0}, {"usable_fraction": 0}, {"usable_fraction": 1.0}, {"usable_fraction": 1.5},
        {"usable_fraction": 0.5, "include_mtp": False},
    ):
        try:
            out = {"value": dataclasses.asdict(Settings(**fields))}
        except ValueError as error:
            out = {"error": str(error)}
        cases.add("sample", "make_settings", {"fields": fields}, out)


# ---------------------------------------------------------------- the API's estimate, over HTTP

def sample_estimates(cases: Cases) -> None:
    from fastapi.testclient import TestClient

    from api.main import app

    client = TestClient(app)
    rng = random.Random(SEED + 1)
    gpu_ids = list(GPUS)

    def post(body: dict):
        response = client.post("/api/estimate", json=body)
        if body["model_id"] in MODELS:
            cases.table.used_models.add(body["model_id"])
        out = {"status": response.status_code}
        if response.status_code == 200:
            out["body"] = response.json()
        cases.add("estimate", "estimate_request", {"body": body}, out)

    for repo_id in sorted(MODELS):
        model = MODELS[repo_id]
        base = {
            "model_id": repo_id,
            "context_tokens": rng.choice(CONTEXTS),
            "weight_format": rng.choice(FORMAT_IDS + [formats.native_format(model) or "BF16"] * 6),
            "batch": rng.choice(BATCHES),
            "kv_bits": rng.choice(memory.KV_BITS),
            "overhead_gib_per_gpu": rng.choice(OVERHEADS),
            "include_mtp": rng.random() < 0.7,
        }
        gpu_id = rng.choice(gpu_ids)
        body = {**base, "gpu_id": gpu_id}
        if rng.random() < 0.5:
            body["gpu_count"] = rng.choice(GPUS[gpu_id]["allowed_counts"])
        if rng.random() < 0.3:
            body["usable_fraction"] = rng.choice([0.5, 0.8, 1.0])
        post(body)
    # Every GPU at once, for a spread of model kinds.
    picks = rng.sample(sorted(MODELS), 14) + [
        "Qwen/Qwen3-8B", "deepseek-ai/DeepSeek-V3", "deepseek-ai/DeepSeek-V3.2", "openai/gpt-oss-20b",
    ]
    for repo_id in picks:
        if repo_id not in MODELS:
            continue
        post({"model_id": repo_id, "context_tokens": rng.choice(CONTEXTS[2:8]), "weight_format": formats.native_format(MODELS[repo_id]) or "BF16",
              "batch": rng.choice(BATCHES), "kv_bits": rng.choice(memory.KV_BITS)})
    # Requests the API refuses.
    good = {"model_id": "Qwen/Qwen3-8B", "context_tokens": 4096, "weight_format": "BF16"}
    for extra in (
        {"model_id": "nobody/nothing"}, {"gpu_id": "no-such-gpu"}, {"gpu_id": "h100-80gb-sxm", "gpu_count": 3},
        {"gpu_id": "rtx-4090", "gpu_count": 8}, {"gpu_count": 2}, {"usable_fraction": 0.5},
        {"context_tokens": -1}, {"context_tokens": 1_000_000_001}, {"batch": 0}, {"weight_format": "NOPE"},
        {"kv_bits": 7}, {"overhead_gib_per_gpu": -1}, {"gpu_id": "h100-80gb-sxm", "usable_fraction": 0},
        {"gpu_id": "h100-80gb-sxm", "usable_fraction": 1.5}, {"spare": 1}, {"gpu_id": "h100-80gb-sxm", "gpu_count": 0},
    ):
        post({**good, **extra})
    # Extremes the engine accepts.
    for extra in ({"context_tokens": 1_000_000_000}, {"context_tokens": 0}, {"batch": 1_000_000}, {"overhead_gib_per_gpu": 1_000_000}):
        post({**good, **extra, "gpu_id": "h100-80gb-sxm"})


def main() -> None:
    cases = Cases()
    golden = record_golden(cases)
    sample(cases)
    sample_budgets(cases)
    sample_settings(cases)
    sample_estimates(cases)
    document = {
        "version": VERSION,
        "source_hash": source_hash(),
        "seed": SEED,
        "models": {repo: MODELS[repo] for repo in sorted(cases.table.used_models)},
        "gpus": list(GPUS.values()),   # every GPU, in the order the estimate endpoint lists them
        "records": cases.table.records,
        "cases": cases.items,
    }
    text = json.dumps(document, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    OUT.write_text(text + "\n", encoding="utf-8", newline="\n")
    kinds = {}
    for case in cases.items:
        kinds[case["kind"]] = kinds.get(case["kind"], 0) + 1
    print(f"wrote {len(cases.items)} cases ({kinds}), {len(cases.table.records)} synthetic records, "
          f"{len(text) / 1e6:.1f} MB, to {OUT}; {golden} golden calls recorded")


if __name__ == "__main__":
    main()
