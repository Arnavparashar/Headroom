// The JavaScript engine (web/engine/) must give exactly the answers the Python engine gave.
//
//     node --test tests/js/engine.test.mjs
//
// tests/vectors.json is written by `python -m scripts.make_vectors`. Every case is run through
// the JavaScript engine and the answer must be deeply equal to the Python one: every number to
// the last bit, every message, every label. No packages are needed.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import * as E from "../../web/engine/index.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "..", "..");
const readJson = (...parts) => JSON.parse(fs.readFileSync(path.join(root, ...parts), "utf8"));

const vectors = readJson("tests", "vectors.json");
// The file carries the records and GPUs its cases use, so it does not depend on data/.
const gpuList = vectors.gpus;
const gpuById = Object.fromEntries(gpuList.map((g) => [g.id, g]));
const loadModel = (repo) => vectors.models[repo] || null;

// ---- arguments: the JSON encoding of vectors.json back into what the engine takes
function decode(name, value) {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    if ("$model" in value) return loadModel(value.$model);
    if ("$record" in value) return vectors.records[value.$record];
    if ("$gpu" in value) return gpuById[value.$gpu];
    if ("$gpu_inline" in value) return value.$gpu_inline;
    if ("$format" in value) return E.FORMATS[value.$format];
    if ("$format_inline" in value) return value.$format_inline;
  }
  if (name === "gpus") return value.map((v) => decode("gpu", v));
  if (name === "settings") return E.makeSettings(value);
  return value;
}

const RUN = {
  context_limits: (a) => E.contextLimits(a.model),
  context_warning: (a) => E.contextWarning(a.model, a.context_tokens),
  weight_bytes: (a) => E.weightBytes(a.param_count, a.fmt),
  active_weight_bytes: (a) => E.activeWeightBytes(a.model, a.fmt),
  model_weight_bytes: (a) => E.modelWeightBytes(a.model, a.fmt, a.include_mtp),
  kv_elements: (a) => E.kvElements(a.model, a.context_tokens),
  kv_bytes: (a) => E.kvBytes(a.elements, a.batch, a.kv_bits),
  head_share: (a) => E.headShare(a.model, a.count, a.kv_heads),
  part_share: (a) => E.partShare(a.model, a.part, a.count),
  part_bytes: (a) => E.partBytes(a.part, a.batch, a.kv_bits),
  usable_budget: (a) => E.usableBudget(a.gpu, a.settings),
  tensor_parallel_problem: (a) => E.tensorParallelProblem(a.model, a.count),
  fit: (a) => E.fit(a.model, a.settings, a.gpu),
  max_context: (a) => E.maxContext(a.model, a.settings, a.gpu, a.count),
  kv_bytes_read: (a) => E.kvBytesRead(a.model, a.settings, a.count),
  decode_ceiling: (a) => E.decodeCeiling(a.model, a.settings, a.gpu, a.count),
  native_format: (a) => E.nativeFormat(a.model),
  make_settings: (a) => {
    const { fmt, ...fields } = E.makeSettings(a.fields);
    return fields;
  },
  estimate: (a) => E.estimate(a.model, a.gpus, a.request),
  estimate_request: (a) => E.estimateRequest(loadModel(a.body.model_id), gpuList, a.body),
};

function plain(value) {
  return JSON.parse(JSON.stringify(value === undefined ? null : value));
}

function run(fn, args) {
  const decoded = {};
  for (const [name, value] of Object.entries(args)) {
    decoded[name] = decode(name, value);
  }
  return RUN[fn](decoded);
}

test("the vectors file was made from the current engine and data", () => {
  assert.equal(vectors.version, 1);
  assert.ok(vectors.cases.length > 10000, "a broad set of cases");
});

test("the Python engine's answers are reproduced exactly", () => {
  const failures = [];
  const counts = new Map();
  for (const [index, c] of vectors.cases.entries()) {
    const key = `${c.kind}/${c.fn}`;
    counts.set(key, (counts.get(key) || 0) + 1);
    let got;
    try {
      if (c.fn === "estimate_request") {
        // The API's answer: the body for 200, only the status for a refusal.
        try { got = { status: 200, body: plain(E.estimateRequest(loadModel(c.args.body.model_id), gpuList, c.args.body)) }; }
        catch (error) {
          if (!(error instanceof E.RequestError)) throw error;
          got = { status: error.status };
        }
      } else {
        got = { value: plain(run(c.fn, c.args)) };
      }
    } catch (error) {
      got = { error: error.message };
    }
    try { assert.deepStrictEqual(got, c.expect); }
    catch (error) { failures.push({ index, key, args: c.args, want: c.expect, got }); }
    if (failures.length >= 5) break;
  }
  if (failures.length) {
    const first = failures[0];
    const text = failures.map((f) => `#${f.index} ${f.key}\n  args: ${JSON.stringify(f.args).slice(0, 400)}\n  python: ${JSON.stringify(f.want).slice(0, 700)}\n  js:     ${JSON.stringify(f.got).slice(0, 700)}`).join("\n");
    assert.fail(`${failures.length}+ cases differ (first: ${first.key})\n${text}`);
  }
  console.log(`  ${vectors.cases.length} cases, all identical:`, Object.fromEntries([...counts].sort()));
});

test("the shipped data files are complete and the engine can read every record", () => {
  const index = readJson("web", "data", "index.json");
  assert.equal(index.count, index.models.length);
  const gpus = readJson("web", "data", "gpus.json").gpus;
  assert.ok(gpus.length >= 20);
  const settings = E.makeSettings({ format_id: "BF16", context_tokens: 4096 });
  for (const entry of index.models) {
    const file = path.join(root, "web", "data", "models", ...entry.repo_id.split("/")) + ".json";
    const record = JSON.parse(fs.readFileSync(file, "utf8"));
    assert.equal(record.repo_id, entry.repo_id);
    assert.equal(record.active_params, entry.active_params);
    assert.equal(E.nativeFormat(record), entry.native_format);
    assert.equal(record.moe != null, entry.is_moe);
    // Every record goes through the whole engine without throwing.
    E.estimate(record, gpus, E.normalizeRequest({
      model_id: entry.repo_id, context_tokens: 4096, weight_format: entry.native_format || "BF16",
    }));
    E.fit(record, settings, gpus[0]);
  }
});
