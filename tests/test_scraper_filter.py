"""Only usable models reach data/models.json; the rest are listed with reasons in data/dropped.json."""

import json
from types import SimpleNamespace

import pytest

from scraper import __main__ as cli


def rec(repo_id, status="ok", reason=None, count=100, reliable=True, why=None, downloads=5, model_type="llama"):
    return {"repo_id": repo_id, "status": status, "status_reason": reason, "param_count": count,
            "param_count_reliable": reliable, "param_count_reason": why, "downloads": downloads,
            "model_type": model_type}


@pytest.mark.parametrize("record, expected", [
    (rec("a/ok"), None),
    (rec("a/gated", "gated", "access denied (HTTP 403)"), "gated: access denied (HTTP 403)"),
    (rec("a/gguf", "no_config", "repository has no config.json", count=None),
     "no_config: repository has no config.json"),
    (rec("a/odd", "unsupported_architecture", "model_type 'bloom' is not supported"),
     "unsupported_architecture: model_type 'bloom' is not supported"),
    (rec("a/none", count=None, reliable=None, why="repository has no safetensors metadata"),
     "weights unavailable: repository has no safetensors metadata"),
    (rec("a/packed", reliable=False, why="modelopt: parameter count not verified."),
     "weights unavailable: parameter count not reliable: modelopt: parameter count not verified."),
])
def test_drop_reason(record, expected):
    assert cli.drop_reason(record) == expected


def test_main_keeps_usable_models_and_logs_the_rest(tmp_path, monkeypatch, capsys):
    records = {
        "a/ok": rec("a/ok", downloads=9),
        "a/gated": rec("a/gated", "gated", "access denied", count=None),
        "a/packed": rec("a/packed", reliable=False, why="packed"),
        "a/plain": rec("a/plain", count=None, reliable=None, why="repository has no safetensors metadata"),
    }

    class FakeHub:
        def __init__(self, token):
            pass

        def org_models(self, org, tags):
            assert tags == ("text-generation", "image-text-to-text")
            return [SimpleNamespace(id=r, downloads=1) for r in LISTED[org]]

    LISTED = {"a": ["a/ok", "a/gated"], "b": ["a/packed", "a/ok"]}  # a/ok listed by both orgs
    (tmp_path / "orgs.txt").write_text("# comment\na\n\nb  # trailing\na\n", encoding="utf-8")
    monkeypatch.setattr(cli, "Hub", FakeHub)
    monkeypatch.setattr(cli, "build_record", lambda hub, repo_id, downloads, raw, refresh: records[repo_id])
    monkeypatch.setattr(cli, "DATA_DIR", tmp_path)

    cli.main(["--orgs", str(tmp_path / "orgs.txt"), "--include", "a/plain"])

    kept = json.loads((tmp_path / "models.json").read_text(encoding="utf-8"))
    dropped = json.loads((tmp_path / "dropped.json").read_text(encoding="utf-8"))
    assert [r["repo_id"] for r in kept] == ["a/ok"]
    assert [(d["repo_id"], d["status"]) for d in dropped] == [
        ("a/gated", "gated"), ("a/packed", "ok"), ("a/plain", "ok"),
    ]
    assert dropped[0]["reason"] == "gated: access denied"
    assert set(dropped[0]) == {"repo_id", "downloads", "model_type", "status", "reason"}
    out = capsys.readouterr().out
    assert "kept 1" in out and "Dropped 3" in out and "ok but weights unavailable: 2" in out


def test_read_orgs_skips_comments_blanks_and_repeats(tmp_path):
    path = tmp_path / "orgs.txt"
    path.write_text("# header\nnvidia\n\n  LiquidAI  # note\nnvidia\n", encoding="utf-8")
    assert cli.read_orgs(path) == ["nvidia", "LiquidAI"]


def test_org_models_lists_every_tag_once(monkeypatch):
    from scraper.hub import Hub

    seen = []

    class Api:
        def list_models(self, author, pipeline_tag, limit):
            seen.append((author, pipeline_tag, limit))
            both = SimpleNamespace(id="o/both", downloads=3)
            return [both] + ([SimpleNamespace(id="o/image", downloads=1)] if pipeline_tag == "image-text-to-text" else [])

    hub = Hub.__new__(Hub)
    hub.api = Api()
    models = hub.org_models("o", ("text-generation", "image-text-to-text"))
    assert [m.id for m in models] == ["o/both", "o/image"]
    # limit=None: every repo, not the first page.
    assert seen == [("o", "text-generation", None), ("o", "image-text-to-text", None)]


def test_the_shipped_org_list_starts_with_the_two_requested():
    from pathlib import Path

    orgs = cli.read_orgs(Path(cli.__file__).resolve().parent.parent / "data" / "orgs.txt")
    assert orgs[:2] == ["nvidia", "LiquidAI"] and len(orgs) == len(set(orgs))


@pytest.mark.parametrize("repo_id,excluded", [
    ("microsoft/Dayhoff-3B-UR90", True),                 # protein language model
    ("microsoft/chatbench-distilgpt2", True),
    ("nvidia/Qwen3-235B-A22B-Eagle3", True),
    ("nvidia/gpt-oss-120b-Eagle3-long-context", True),    # suffixed EAGLE-3 variant
    ("nvidia/Llama-3.2-1B-Qwen3.8-27B-Draft", True),
    ("LiquidAI/LFM2.5-8B-A1B-DSpark", True),             # DFlash/DSpark drafts, any organisation
    ("nvidia/Muse-Spark-Open-816B-A42B-DFlash2", True),
    ("deepseek-ai/DeepSeek-V4-Pro-DSpark", True),
    ("LiquidAI/LFM2.5-24B-A2B-DSpark-GGUF", True),
    ("nvidia/Kimi-K2.6-DFlash", True),
    ("nvidia/Eagle2-9B", False),                          # a vision-language model, not a draft head
    ("microsoft/phi-2", False),
    ("meta-llama/Llama-3.1-8B-Instruct", False),
])
def test_exclusion_by_name(repo_id, excluded):
    from scraper.exclude import exclusion_reason

    assert (exclusion_reason(repo_id) is not None) is excluded


def test_excluded_repositories_are_never_fetched_and_are_listed_with_a_reason(tmp_path, monkeypatch):
    fetched = []

    class FakeHub:
        def __init__(self, token):
            pass

        def org_models(self, org, tags):
            return [SimpleNamespace(id=r, downloads=5) for r in ("microsoft/Dayhoff-3B-UR90", "microsoft/phi-2")]

    def build(hub, repo_id, downloads, raw, refresh):
        fetched.append(repo_id)
        return {"repo_id": repo_id, "downloads": downloads, "model_type": "phi", "status": "ok",
                "status_reason": None, "param_count": 1, "param_count_reliable": True, "param_count_reason": None}

    (tmp_path / "orgs.txt").write_text("microsoft\n", encoding="utf-8")
    monkeypatch.setattr(cli, "Hub", FakeHub)
    monkeypatch.setattr(cli, "build_record", build)
    monkeypatch.setattr(cli, "DATA_DIR", tmp_path)
    cli.main(["--orgs", str(tmp_path / "orgs.txt")])

    assert fetched == ["microsoft/phi-2"]
    dropped = json.loads((tmp_path / "dropped.json").read_text(encoding="utf-8"))
    assert [(d["repo_id"], d["status"]) for d in dropped] == [("microsoft/Dayhoff-3B-UR90", "excluded")]
    assert dropped[0]["reason"].startswith("excluded: protein language model")
    assert [r["repo_id"] for r in json.loads((tmp_path / "models.json").read_text(encoding="utf-8"))] == ["microsoft/phi-2"]


def test_retry_failed_recovers_only_the_transient_failures(tmp_path, monkeypatch, capsys):
    ok = {"repo_id": "a/back", "downloads": 3, "model_type": "llama", "status": "ok", "status_reason": None,
          "param_count": 5, "param_count_reliable": True, "param_count_reason": None}
    kept_before = [{**ok, "repo_id": "a/kept"}]
    dropped_before = [
        {"repo_id": "a/back", "downloads": 3, "model_type": None, "status": "ok",
         "reason": "weights unavailable: metadata request failed: HfHubHTTPError (HTTP 429): x"},
        {"repo_id": "a/stays", "downloads": 1, "model_type": "t5", "status": "unsupported_architecture", "reason": "unsupported_architecture: t5"},
    ]
    (tmp_path / "models.json").write_text(json.dumps(kept_before), encoding="utf-8")
    (tmp_path / "dropped.json").write_text(json.dumps(dropped_before), encoding="utf-8")
    built = []

    class FakeHub:
        def __init__(self, token):
            pass

    def build(hub, repo_id, downloads, raw, refresh):
        built.append(repo_id)
        return ok

    monkeypatch.setattr(cli, "Hub", FakeHub)
    monkeypatch.setattr(cli, "build_record", build)
    monkeypatch.setattr(cli, "DATA_DIR", tmp_path)
    cli.main(["--retry-failed"])

    assert built == ["a/back"]                                   # nothing else is fetched again
    assert [r["repo_id"] for r in json.loads((tmp_path / "models.json").read_text(encoding="utf-8"))] == ["a/kept", "a/back"]
    assert [d["repo_id"] for d in json.loads((tmp_path / "dropped.json").read_text(encoding="utf-8"))] == ["a/stays"]
    assert "Recovered 1; 0 still failed" in capsys.readouterr().out


def test_read_include_skips_comments_and_repeats(tmp_path):
    path = tmp_path / "include.txt"
    path.write_text("# official repos\n\nmistralai/A  # trailing note\nmistralai/A\n  org/B\n", encoding="utf-8")
    assert cli.read_include(path) == ["mistralai/A", "org/B"]
    assert cli.read_include(tmp_path / "missing.txt") == []


def test_recheck_rebuilds_only_the_selected_and_merges(tmp_path, monkeypatch, capsys):
    ok = {"repo_id": "x", "downloads": 3, "model_type": "falcon_h1", "status": "ok", "status_reason": None,
          "param_count": 5, "param_count_reliable": True, "param_count_reason": None}
    still_bad = {**ok, "status": "unsupported_architecture", "status_reason": "model_type 'foo' is not supported"}
    (tmp_path / "models.json").write_text(json.dumps([{**ok, "repo_id": "a/kept"}]), encoding="utf-8")
    (tmp_path / "dropped.json").write_text(json.dumps([
        {"repo_id": "a/now-supported", "downloads": 3, "model_type": "falcon_h1", "status": "unsupported_architecture", "reason": "r"},
        {"repo_id": "a/gated", "downloads": 2, "model_type": None, "status": "gated", "reason": "gated: no access"},
        {"repo_id": "a/other-type", "downloads": 1, "model_type": "t5", "status": "unsupported_architecture", "reason": "t5"},
    ]), encoding="utf-8")
    (tmp_path / "include.txt").write_text("off/new\na/kept\n", encoding="utf-8")
    built = []

    class FakeHub:
        def __init__(self, token):
            pass

    def build(hub, repo_id, downloads, raw, refresh):
        built.append(repo_id)
        return {**(still_bad if repo_id == "a/gated" else ok), "repo_id": repo_id}

    monkeypatch.setattr(cli, "Hub", FakeHub)
    monkeypatch.setattr(cli, "build_record", build)
    monkeypatch.setattr(cli, "DATA_DIR", tmp_path)
    cli.main(["--recheck", "falcon_h1,gated"])

    # The selected dropped entries and the include.txt repo that nobody has seen; a/kept is already known.
    assert sorted(built) == ["a/gated", "a/now-supported", "off/new"]
    kept = [r["repo_id"] for r in json.loads((tmp_path / "models.json").read_text(encoding="utf-8"))]
    assert kept == ["a/kept", "a/now-supported", "off/new"]
    dropped = json.loads((tmp_path / "dropped.json").read_text(encoding="utf-8"))
    assert [d["repo_id"] for d in dropped] == ["a/gated", "a/other-type"]
    assert dropped[0]["status"] == "unsupported_architecture"       # updated in place with the new reason
    assert "Gained 2 usable models" in capsys.readouterr().out
