"""
The concept pages' recorded examples (learning_tools/record_examples.py) must still be what the
code produces. Deterministic files are re-run and compared byte for byte; model recordings are
checked for their provenance and for every part that doesn't need a model.
"""

import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.services.retrieval.bm25_retriever import BM25Index
from app.db.documents_repo import ChunkRow
from app.services.retrieval.rrf import reciprocal_rank_fusion
from learning_tools import handbook, record_examples

OUT = record_examples.OUT


@pytest.fixture(scope="module")
def regenerated() -> dict[str, str]:
    return record_examples.deterministic()


def _load(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def test_deterministic_recordings_match_the_code(regenerated: dict[str, str]):
    stale = [name for name, text in regenerated.items() if (OUT / name).read_text(encoding="utf-8") != text]
    assert not stale, f"run `python -m learning_tools.record_examples`: {stale}"


def test_check_mode_reports_stale_files(regenerated: dict[str, str], tmp_path: Path, monkeypatch, capsys):
    for name, text in regenerated.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    monkeypatch.setattr(record_examples, "OUT", tmp_path)
    assert record_examples.main(["--check"]) == 0
    (tmp_path / "graph-routes.json").write_text("{}", encoding="utf-8")
    assert record_examples.main(["--check"]) == 1
    assert "graph-routes.json" in capsys.readouterr().out


def test_deterministic_recordings_carry_no_date_or_commit(regenerated: dict[str, str]):
    for name, text in regenerated.items():
        data = json.loads(text)
        assert "meta" not in data, name
        assert data["source"], name


@pytest.mark.parametrize("name", ["wordpiece.json", "embeddings.json", "retrieval.json", "verification.json", "rag.json"])
def test_model_recordings_say_when_how_and_with_which_models(name: str):
    meta = _load(name)["meta"]
    assert meta["generator"] == "backend/learning_tools/record_examples.py"
    assert len(meta["recordedOn"]) == 10 and meta["commit"]
    settings = Settings(_env_file=None)
    current = {"embedding": settings.embedding_model, "reranker": settings.reranker_model,
               "nli": settings.verifier_model, "llm": settings.model}
    for role, model in meta["models"].items():
        assert model == current[role], f"{name} was recorded with {model}; production uses {current[role]}"


def test_retrieval_recording_is_on_the_committed_handbook_and_bm25_and_rrf_are_reproducible():
    data = _load("retrieval.json")
    assert [(p["id"], p["page"], p["text"]) for p in data["passages"]] == handbook.PASSAGES
    chunks = [ChunkRow(i + 1, i, page, text) for i, (_, page, text) in enumerate(handbook.PASSAGES)]
    index = BM25Index.build(chunks)
    ids = [p[0] for p in handbook.PASSAGES]
    assert [q["question"] for q in data["queries"]] == [q[1] for q in handbook.QUERIES]
    for q in data["queries"]:
        bm25 = [[ids[c.chunk_index], round(c.scores["bm25"], 3)] for c in index.search(q["question"], len(chunks))]
        assert q["bm25"] == bm25, q["id"]
        fused = reciprocal_rank_fusion({"dense": [i for i, _ in q["dense"]], "bm25": [i for i, _ in q["bm25"]]},
                                       k=data["rrfK"])
        assert [i for i, _ in q["fused"]] == [i for i, _ in fused], q["id"]
        # Every passage is scored by the dense model and the reranker; BM25 only lists shared-term matches.
        assert sorted(i for i, _ in q["dense"]) == sorted(ids) == sorted(i for i, _ in q["rerank"])


def test_embedding_recording_is_internally_consistent():
    data = _load("embeddings.json")
    assert data["sentences"] == handbook.SENTENCES
    n = len(data["sentences"])
    assert data["dimension"] == Settings(_env_file=None).embedding_dimension
    assert len(data["cosine"]) == n and all(len(row) == n for row in data["cosine"])
    for i in range(n):
        assert data["cosine"][i][i] == pytest.approx(1.0, abs=1e-3)
        for j in range(n):
            assert data["cosine"][i][j] == data["cosine"][j][i]
    assert len(data["pca"]) == n and len(data["head"]) == n


def test_verification_recording_uses_production_thresholds_and_states_each_claim():
    data = _load("verification.json")
    settings = Settings(_env_file=None)
    assert data["thresholds"] == {"entailment": settings.verify_entailment_threshold,
                                  "contradiction": settings.verify_contradiction_threshold}
    for case in data["cases"]:
        assert case["claims"], case["id"]
        for claim in case["claims"]:
            if claim["verdict"] == "supported":
                assert claim["entailment"] >= data["thresholds"]["entailment"]
            if claim["fabricated"]:
                assert claim["verdict"] == "unsupported" and claim["entailment"] is None


def test_rag_recording_follows_the_bounded_retry():
    data = _load("rag.json")
    for run in data["runs"]:
        assert 1 <= len(run["attempts"]) <= data["maxAttempts"]
        for n, attempt in enumerate(run["attempts"]):
            if not attempt["supported"]:
                assert attempt["verification"] is None and n == len(run["attempts"]) - 1
            if n:
                assert attempt["rejectedBefore"], "a retry is always told what was rejected"


def test_lora_recording_matches_the_committed_run():
    data = _load("lora.json")
    computed = data["layers"] * sum(data["rank"] * (m["in"] + m["out"]) for m in data["modules"])
    assert computed == data["parameters"]["trainable"]


def test_golden_cases_cover_what_the_browser_copies_need():
    tokens = _load("goldens/tokenize.json")
    assert len(tokens["stopwords"]) > 50 and len(tokens["cases"]) >= 15
    assert len(_load("goldens/stems.json")["pairs"]) > 1000
    assert len(_load("goldens/split-text.json")["cases"]) >= 20
    assert len(_load("goldens/rrf.json")["cases"]) >= 8
    intents = {c["intent"] for c in _load("goldens/intents.json")["cases"]}
    assert intents >= {None, "simpler", "deeper", "again", "another_example", "compare", "previous"}
