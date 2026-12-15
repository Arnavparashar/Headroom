"""scraper/gguf.py without network access."""

from types import SimpleNamespace as S

import pytest

from scraper import gguf


def sib(name, size):
    return S(rfilename=name, size=size)


@pytest.mark.parametrize("name,expected", [
    ("Qwen3-4B-Q4_K_M.gguf", "q4_k_m"),
    ("model.Q8_0.gguf", "q8_0"),
    ("Toy-Q4_K_M-00001-of-00003.gguf", "q4_k_m"),
    ("UD-Q4_K_XL/Toy-UD-Q4_K_XL-00001-of-00002.gguf", "q4_k_xl"),
    ("gemma-3-4b-it-qat-q4_0.gguf", "q4_0"),
    ("Toy-BF16.gguf", "bf16"),
    ("mmproj-Toy-f16.gguf", None),
    ("Toy.mmproj-Q8_0.gguf", None),
    ("mtp-Toy-Q8_0.gguf", None),
    ("eagle3-Toy-Q8_0.gguf", None),
    ("dflash-Toy-Q4_0.gguf", None),
    ("Toy-draft-Q4_K_M.gguf", None),
    ("README.md", None),
    ("imatrix.dat", None),
])
def test_quant_of(name, expected):
    assert gguf.quant_of(name) == expected


def test_shards_are_summed_and_incomplete_sets_are_skipped():
    files = gguf.quant_files([
        sib("Toy-Q4_K_M-00001-of-00002.gguf", 10), sib("Toy-Q4_K_M-00002-of-00002.gguf", 7),
        sib("Toy-Q8_0-00001-of-00003.gguf", 5), sib("Toy-Q8_0-00003-of-00003.gguf", 5),   # shard 2 missing
        sib("Toy-Q6_K.gguf", 12), sib("mmproj-Toy-f16.gguf", 99), sib("README.md", None),
    ])
    assert [(f["quant"], f["bytes"], f["shards"]) for f in files] == [("q6_k", 12, 1), ("q4_k_m", 17, 2)]
    assert files[1]["file"] == "Toy-Q4_K_M-00001-of-00002.gguf"


@pytest.mark.parametrize("candidate,model,expected", [
    ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "meta-llama/Llama-3.1-8B-Instruct", True),
    ("bartowski/Qwen_Qwen3-4B-GGUF", "Qwen/Qwen3-4B", True),
    ("Qwen/Qwen3-4B-GGUF", "Qwen/Qwen3-4B", True),
    ("Mungert/LFM2-1.2B-Tool-GGUF", "LiquidAI/LFM2-1.2B", False),       # a different model
    ("mradermacher/granite-3.3-8b-instruct-i1-GGUF", "ibm-granite/granite-3.3-8b-instruct", False),
    ("Yo-Purple/Meditor-3-4B-Universal", "Qwen/Qwen3-4B", False),
])
def test_candidates_must_be_named_after_the_model(candidate, model, expected):
    assert gguf.is_named_after(candidate, model) is expected


def test_choice_order_is_lab_then_ggml_org_then_downloads():
    cands = [S(id="unsloth/Toy-GGUF", downloads=900), S(id="ggml-org/Toy-GGUF", downloads=5),
             S(id="Lab/Toy-GGUF", downloads=1), S(id="bartowski/Toy-GGUF", downloads=50), S(id="x/Other-GGUF", downloads=9999)]
    assert gguf.ranked(cands, "lab/Toy") == [
        ("Lab/Toy-GGUF", "lab"), ("ggml-org/Toy-GGUF", "ggml-org"), ("unsloth/Toy-GGUF", "most downloaded")]


class FakeHub:
    def __init__(self, candidates, infos):
        self.candidates, self.infos = candidates, infos

    def gguf_candidates(self, repo_id):
        return self.candidates.get(repo_id, [])

    def gguf_info(self, repo_id):
        return self.infos[repo_id]


def info(repo, total, files):
    return S(id=repo, gguf={"total": total, "architecture": "x"} if total else None,
             siblings=[sib(n, s) for n, s in files])


def test_a_mislabelled_repository_is_skipped_for_the_next_one():
    record = {"repo_id": "Lab/Toy", "param_count": 1_000_000}
    hub = FakeHub(
        {"Lab/Toy": [S(id="Lab/Toy-GGUF", downloads=1), S(id="ggml-org/Toy-GGUF", downloads=1)]},
        {"Lab/Toy-GGUF": info("Lab/Toy-GGUF", 9_000_000, [("Toy-Q4_K_M.gguf", 5)]),         # ratio 9.0: not this model
         "ggml-org/Toy-GGUF": info("ggml-org/Toy-GGUF", 930_000, [("Toy-Q4_K_M.gguf", 600_000)])},
    )
    entry, note = gguf.entry_for(hub, record)
    assert note == "ggml-org" and entry["gguf_repo"] == "ggml-org/Toy-GGUF"
    assert entry["parameter_ratio"] == 0.93 and entry["files"][0]["bytes"] == 600_000


def test_no_candidate_gives_none_with_the_reason():
    record = {"repo_id": "Lab/Toy", "param_count": 1_000_000}
    assert gguf.entry_for(FakeHub({}, {}), record) == (None, "no GGUF repository named after it")
    hub = FakeHub({"Lab/Toy": [S(id="Lab/Toy-GGUF", downloads=1)]}, {"Lab/Toy-GGUF": info("Lab/Toy-GGUF", None, [("README.md", 1)])})
    entry, note = gguf.entry_for(hub, record)
    assert entry is None and "no complete quantization files" in note


def test_run_keeps_listing_order_and_survives_one_failure():
    records = [{"repo_id": f"Lab/M{i}", "param_count": 1000} for i in range(3)]

    class Hub(FakeHub):
        def gguf_candidates(self, repo_id):
            if repo_id == "Lab/M1":
                raise RuntimeError("boom")
            return [S(id=f"Lab/{repo_id.split('/')[1]}-GGUF", downloads=1)]

        def gguf_info(self, repo):
            return info(repo, 1000, [("x-Q8_0.gguf", 1062)])

    entries, skipped = gguf.run(Hub({}, {}), records, workers=2)
    assert [e["repo_id"] for e in entries] == ["Lab/M0", "Lab/M2"]
    assert "RuntimeError" in skipped["Lab/M1"]


def test_a_file_far_from_its_table_size_is_not_taken_for_the_weights():
    # 1,000,000 parameters: Q4_K_M is about 4.9 bits, so about 612,000 bytes. 0.85 to 1.35 times is allowed.
    files = gguf.quant_files([
        sib("Toy-Q4_K_M.gguf", 611_800), sib("Toy-Q5_K_M.gguf", 1_100_000),      # the second is 1.55 times its size
        sib("Toy-Q8_0.gguf", 100_000),                                           # far too small
        sib("Toy-IQ4_XS.gguf", 1_100_000),                                       # not a format we list: kept
    ], parameters=1_000_000)
    assert sorted(f["quant"] for f in files) == ["iq4_xs", "q4_k_m"]
    assert len(gguf.quant_files([sib("Toy-Q8_0.gguf", 100_000)])) == 1           # no parameter count: nothing to compare


def test_the_scraped_file_is_consistent_with_the_model_list():
    import json

    from engine.data import DATA_DIR
    from engine.formats import FORMATS, GGUF_QUANT_TO_FORMAT

    models = {m["repo_id"]: m for m in json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8"))}
    entries = json.loads((DATA_DIR / "gguf_files.json").read_text(encoding="utf-8"))
    assert entries, "data/gguf_files.json is empty"
    assert len({e["repo_id"] for e in entries}) == len(entries)
    for e in entries:
        assert e["repo_id"] in models, e["repo_id"]
        assert e["selected_by"] in {"lab", "ggml-org", "most downloaded"}
        assert gguf.RATIO_RANGE[0] <= e["parameter_ratio"] <= gguf.RATIO_RANGE[1], e["repo_id"]
        assert e["gguf_repo"].split("/")[0].lower() == e["repo_id"].split("/")[0].lower() or e["selected_by"] != "lab"
        for f in e["files"]:
            assert f["bytes"] > 0 and f["shards"] >= 1 and f["file"].endswith(".gguf")
            assert gguf.quant_of(f["file"]) == f["quant"], f["file"]
            if f["quant"] in GGUF_QUANT_TO_FORMAT:
                assert gguf.plausible(f["quant"], f["bytes"], e["gguf_parameters"]), (e["repo_id"], f["file"])


def test_only_looks_up_the_named_models_and_merges(tmp_path, monkeypatch, capsys):
    import json

    import scraper.hub

    models = [{"repo_id": f"Lab/M{i}", "param_count": 1000} for i in range(3)]
    old = {"repo_id": "Lab/M0", "gguf_repo": "Lab/M0-GGUF", "selected_by": "lab", "files": [], "parameter_ratio": 1.0}
    (tmp_path / "models.json").write_text(json.dumps(models), encoding="utf-8")
    (tmp_path / "gguf_files.json").write_text(json.dumps([old, {**old, "repo_id": "Lab/M1"}]), encoding="utf-8")

    class Hub(FakeHub):
        def __init__(self, token):
            super().__init__({"Lab/M1": [S(id="Lab/M1-GGUF", downloads=1)], "Lab/M2": [S(id="Lab/M2-GGUF", downloads=1)]}, {})
            self.looked_up = []

        def gguf_info(self, repo):
            self.looked_up.append(repo)
            return info(repo, 1000, [("x-Q8_0.gguf", 1062)])

    monkeypatch.setattr(scraper.hub, "Hub", Hub)
    monkeypatch.setattr(gguf, "DATA_DIR", tmp_path)
    gguf.main(["--only", "Lab/M1,Lab/M2"])
    entries = json.loads((tmp_path / "gguf_files.json").read_text(encoding="utf-8"))
    assert [e["repo_id"] for e in entries] == ["Lab/M0", "Lab/M1", "Lab/M2"]     # model-list order
    assert entries[0] == old                                                  # not looked up again
    assert entries[1]["files"][0]["quant"] == "q8_0"                          # replaced by the new lookup
    assert "3 models in the file" in capsys.readouterr().out
