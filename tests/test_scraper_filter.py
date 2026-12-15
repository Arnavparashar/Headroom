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

        def top_models(self, limit):
            return [SimpleNamespace(id=r, downloads=1) for r in list(records)[:limit]]

    monkeypatch.setattr(cli, "Hub", FakeHub)
    monkeypatch.setattr(cli, "build_record", lambda hub, repo_id, downloads, raw, refresh: records[repo_id])
    monkeypatch.setattr(cli, "DATA_DIR", tmp_path)

    cli.main(["--top-n", "3", "--include", "a/plain"])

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
