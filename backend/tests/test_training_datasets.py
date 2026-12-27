"""
Stage 6 (fine-tuning): the training data, its separation from every test set, and the
deterministic checks the dataset filter and the evaluation share. No model, no MLX, no Ollama.
"""

import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.prompts.explanation_prompts import build_explanation_prompt
from app.prompts.quiz_prompts import build_quiz_prompt
from app.prompts.rag_prompts import NOT_ENOUGH_INFORMATION
from app.schemas.explanation import ExplanationStyle
from app.services.chunking import chunk_pages
from app.services.pdf_service import PageText
from evaluation import splits
from evaluation.cases import ANSWER, REFUSE, has
from evaluation.dataset import normalise
from training.datasets import general_probe, rag_documents, rag_test, topics
from training.scripts import prepare, teacher
from training.validators import check_explanation, check_quiz, citations, fk_grade, jaccard, parse_json, sentences

# --- Separation ------------------------------------------------------------------------------------


def test_topic_pools_are_disjoint():
    pools = {name: {t.text.lower() for t in pool}
             for name, pool in (("train", topics.TRAIN), ("validation", topics.VALIDATION), ("test", topics.TEST))}
    assert not pools["train"] & pools["validation"]
    assert not pools["train"] & pools["test"]
    assert not pools["validation"] & pools["test"]


_FUNCTION_WORDS = {"what", "is", "a", "an", "the", "how", "do", "does", "why", "explain", "of", "in", "and", "work",
                   "works", "are", "we", "our", "you", "your", "to", "for", "it"}


def _content(text: str) -> set[str]:
    return {w.lower().strip("?.,'") for w in text.split()} - _FUNCTION_WORDS


def test_test_topics_are_not_near_duplicates_of_training_topics():
    for t in topics.TEST:
        for u in topics.TRAIN + topics.VALIDATION:
            a, b = _content(t.text), _content(u.text)
            assert not a or not b or len(a & b) / len(a | b) < 0.5, (t.text, u.text)


def test_every_pool_has_ambiguous_topics_with_two_or_more_senses():
    for pool in (topics.TRAIN, topics.VALIDATION, topics.TEST):
        ambiguous = [t for t in pool if t.ambiguous]
        assert len(ambiguous) >= 3
        assert all(len(t.senses) >= 2 for t in ambiguous)


def test_rag_training_validation_and_test_documents_are_separate():
    train = {rag_documents.DOCUMENTS[k].title for k in rag_documents.TRAIN_DOCUMENTS}
    val = {rag_documents.DOCUMENTS[k].title for k in rag_documents.VALIDATION_DOCUMENTS}
    test = {d.title for d in rag_test.DOCUMENTS}
    earlier = {d.title for name in ("dev", "test") for d in splits.get(name).documents}
    assert not train & val and not train & test and not val & test
    assert not (train | val | test) & earlier


def test_rag_test_questions_are_not_training_questions():
    train_questions = [c.question for c in rag_documents.CASES]
    for c in rag_test.CASES:
        assert all(jaccard(c.question, q) < 0.8 for q in train_questions), c.id


def test_finetune_test_split_is_registered_and_locked():
    assert "finetune_test" in splits.SPLITS
    assert splits.lock_status("finetune_test")["matches"]


def test_prepare_refuses_test_data_in_a_training_input():
    test_topic = topics.TEST[0].text
    prompt = build_explanation_prompt(test_topic, ExplanationStyle.SIMPLE)
    assert prepare.leaks(prompt.user)
    assert not prepare.leaks(build_explanation_prompt(topics.TRAIN[0].text, ExplanationStyle.SIMPLE).user)
    assert prepare.leaks(f'Document: "{rag_test.DOCUMENTS[0].filename}"')
    assert prepare.leaks(f"<question>{rag_test.CASES[0].question}</question>")


# --- The RAG training documents pass the same integrity checks as the evaluation splits -----------------


@pytest.fixture(scope="module")
def train_chunks() -> dict[str, list[str]]:
    s = Settings()
    return {k: [c.text for c in chunk_pages([PageText(i + 1, t) for i, t in enumerate(d.pages)], s.chunk_size, s.chunk_overlap)]
            for k, d in rag_documents.DOCUMENTS.items()}


def test_every_training_evidence_phrase_is_in_a_chunk(train_chunks):
    for c in rag_documents.CASES:
        for phrase in c.evidence:
            assert any(normalise(phrase) in normalise(ch) for ch in train_chunks[c.document]), (c.id, phrase)


def test_stated_training_facts_are_in_the_document():
    for c in rag_documents.CASES:
        if c.expect != ANSWER or c.category == "multi_hop":
            continue
        text = " ".join(rag_documents.DOCUMENTS[c.document].pages)
        for fact in c.facts:
            assert has(text, fact), (c.id, fact)


def test_training_case_labels_are_complete():
    ids = [c.id for c in rag_documents.CASES]
    assert len(ids) == len(set(ids))
    for c in rag_documents.CASES:
        if c.expect == REFUSE:
            assert not c.facts and not c.evidence
        else:
            assert c.facts and c.evidence and c.required_facts <= len(c.facts), c.id


# --- Student inputs are exactly the production prompts (no teacher guidance) ---------------------------


def test_explanation_student_inputs_are_production_prompts():
    for spec in teacher.explain_specs("train")[:30]:
        production = build_explanation_prompt(spec["topic"], ExplanationStyle(spec["style"]), spec["extra"])
        guided = teacher._with_guidance(production, teacher.explanation_guidance(spec["style"], bool(spec["senses"])))
        assert production.user != guided.user
        assert not any(line in production.user for line in teacher.GUIDANCE_COMMON)


def test_explanation_specs_are_deterministic_and_balanced():
    a, b = teacher.explain_specs("train"), teacher.explain_specs("train")
    assert a == b
    styles = [s["style"] for s in a]
    assert min(styles.count(s) for s in teacher.STYLES) >= 30
    assert len({s["id"] for s in a}) == len(a)
    test = teacher.explain_specs("test")
    assert len(test) == len(topics.TEST) * 5 and all(not s["extra"] for s in test)


def test_rag_student_inputs_use_answer_prompt_v2_and_production_chunks():
    spec = teacher.rag_specs("train")[0]
    prompt = teacher.rag_prompt(spec)
    from app.prompts.rag_prompts import SYSTEM_PROMPTS
    assert prompt.system == SYSTEM_PROMPTS["v2"]
    assert not any(line in prompt.user for line in teacher.GUIDANCE_RAG)
    assert 1 <= len(spec["passages"]) <= teacher.TOP_K and spec["gold_sources"]


def test_refusal_target_is_the_exact_production_refusal():
    assert teacher.REFUSAL_TARGET == {"answer": NOT_ENOUGH_INFORMATION, "cited_sources": [], "supported": False,
                                      "general_knowledge": None}


def test_teacher_refuses_to_generate_test_targets():
    import asyncio
    for runner in (teacher.run_explain, teacher.run_quiz, teacher.run_rag):
        with pytest.raises(SystemExit):
            asyncio.run(runner("test", 1))


# --- Validators ----------------------------------------------------------------------------------------


def _explanation(**over) -> str:
    d = {"title": "How Magnets Work", "summary": "Magnets pull on some metals.",
         "explanation": ["Magnets have two poles.", "Opposite poles attract each other."],
         "analogy": "A magnet is like a friend who always wants a hug.",
         "example": "A fridge door stays shut because of a magnetic strip.",
         "key_takeaways": ["Magnets have poles.", "Opposites attract.", "Like poles push apart."],
         "follow_up_questions": ["Why do poles exist?", "Can magnets lose power?", "How do compasses work?"]}
    d.update(over)
    return json.dumps(d)


def test_a_compliant_explanation_passes():
    check = check_explanation(_explanation(), "eli5")
    assert check.passed, check.failures


@pytest.mark.parametrize("over,failure", [
    ({"follow_up_questions": ["Why?", "How?"]}, "follow_up_count"),
    ({"follow_up_questions": ["Why do poles exist", "Can magnets lose power?", "How do compasses work?"]}, "follow_up_not_question"),
    ({"key_takeaways": ["One.", "Two."]}, "takeaway_count"),
    ({"explanation": ["**Magnets** have two poles.", "Opposites attract."]}, "markdown"),
    ({"explanation": ["- Magnets have poles.", "Opposites attract."]}, "markdown"),
    ({"title": "A Very Long Title That Goes On And On About Magnets Today"}, "title_length"),
    ({"example": "A magnet is like a friend who always wants a hug."}, "analogy_equals_example"),
    ({"summary": "Magnets^pull^on^metals."}, "datamark_leak"),
])
def test_explanation_rule_failures(over, failure):
    assert failure in check_explanation(_explanation(**over), "simple").failures


@pytest.mark.parametrize("maths", [
    "The hypotenuse follows c^2 = a^2 + b^2.",
    "Ice has a density of about 0.92 g/cm^3.",
    "Growth is modelled as y = ab^x or y(t) = Ae^(kt).",
    "To solve 2^x = 8 we take logarithms.",
    "The hypotenuse is √(15^2 + 20^2) = 25.",
])
def test_mathematical_notation_is_not_a_datamark_leak(maths):
    # Stage 6 audit: the old "any ^" rule rejected exactly these, and dropped three maths examples.
    raw = _explanation(explanation=[maths, "Opposite poles attract each other."], summary=maths)
    assert "datamark_leak" not in check_explanation(raw, "technical").failures


def test_copied_datamarked_text_is_still_a_leak():
    from app.prompts.rag_prompts import datamark

    copied = datamark("A fridge door stays shut because of a magnetic strip.")
    raw = _explanation(example=f"Like before: {copied}")
    assert "datamark_leak" in check_explanation(raw, "simple").failures


def test_rag_answers_still_reject_any_caret():
    # The blanket rule now applies to RAG answers only, where datamarking is in every prompt.
    import inspect
    assert '"^" in draft.answer' in inspect.getsource(teacher.check_rag_target)


def test_eli5_sentence_length_is_checked_only_for_eli5():
    long = "Magnets are objects that produce an invisible field which pulls on iron, nickel and cobalt from a distance."
    raw = _explanation(explanation=[long, long])
    assert "eli5_sentence_length" in check_explanation(raw, "eli5").failures
    assert "eli5_sentence_length" not in check_explanation(raw, "technical").failures


def test_invalid_json_and_schema_failures_are_distinguished():
    assert check_explanation("```json\n{}\n```", "simple").failures == ["invalid_json"]
    assert check_explanation('{"title": "x"}', "simple").failures == ["schema"]
    assert parse_json('Here it is: {"a": 1}') is None and parse_json('{"a": 1}') == {"a": 1}


def test_ambiguity_needs_two_senses():
    senses = (("planet", "orbit"), ("metal", "element"))
    one = _explanation(summary="Mercury is the planet closest to the sun.")
    two = _explanation(summary="Mercury is the planet closest to the sun. Mercury is also a liquid metal.")
    assert "ambiguity_not_acknowledged" in check_explanation(one, "simple", senses).failures
    assert "ambiguity_not_acknowledged" not in check_explanation(two, "simple", senses).failures


def test_reading_grade_orders_simple_and_technical_text():
    easy = "The cat sat on the mat. It was a big cat. The cat was happy."
    hard = ("Electromagnetic induction generates electromotive force proportional to the temporal derivative "
            "of magnetic flux through a conducting circuit.")
    assert fk_grade(easy) < fk_grade(hard)
    assert sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]


def _quiz(n=5, **over) -> str:
    qs = [{"question": f"What is fact {i}?", "options": [f"Fact {i}", f"Wrong {i}a", f"Wrong {i}b", f"Wrong {i}c"],
           "correct_index": 0, "rationale": f"The text says fact {i}."} for i in range(n)]
    for k, v in over.items():
        qs[0][k] = v
    return json.dumps({"questions": qs})


def test_quiz_checks():
    assert check_quiz(_quiz()).passed
    assert "question_count" in check_quiz(_quiz(4)).failures  # the default is five
    assert check_quiz(_quiz(4), 4).passed
    assert "all_or_none_of_the_above" in check_quiz(_quiz(options=["All of the above", "B", "C", "D"])).failures
    dup = json.loads(_quiz())
    dup["questions"][1]["question"] = dup["questions"][0]["question"]
    assert "duplicate_questions" in check_quiz(json.dumps(dup)).failures
    assert check_quiz("not json").failures == ["invalid_json"]


def test_citations_are_read_from_the_answer():
    assert citations("It costs 5 pounds [1]. It opens at 9 [2][3].") == [1, 2, 3]


# --- Forgetting probe ----------------------------------------------------------------------------------


def test_probe_answers_never_appear_in_their_own_question():
    for gid, question, accepted in general_probe.ITEMS:
        assert not general_probe.answered(question, accepted), gid
    assert len({gid for gid, _, _ in general_probe.ITEMS}) == len(general_probe.ITEMS)


def test_probe_matching_is_whole_word():
    assert general_probe.answered("It is 12.", ("12",))
    assert not general_probe.answered("It is 120.", ("12",))
    assert not general_probe.answered("It is 1.25", ("1",))
    assert not general_probe.answered("Not even close", ("no",))


def test_quiz_student_input_is_the_production_quiz_prompt():
    spec = {"topic": "tides", "explanation": "Tides rise and fall twice a day because of the moon.",
            "question_count": None, "difficulty": None}
    assert teacher.quiz_prompt(spec) == build_quiz_prompt("tides", spec["explanation"])


# --- SFT assembly ----------------------------------------------------------------------------------------


def test_assembly_keeps_every_fixed_refusal_but_drops_repeated_teacher_targets():
    from training.scripts.prepare import near_duplicate_target

    refusal = json.dumps({"answer": NOT_ENOUGH_INFORMATION})
    kept = [{"target": refusal, "measures": {"rule": "refusal"}},
            {"target": "The museum opens at 10:00 on weekdays [1].", "measures": {}}]
    assert not near_duplicate_target({"target": refusal, "measures": {"rule": "refusal"}}, kept)
    assert near_duplicate_target({"target": "The museum opens at 10:00 on weekdays [1].", "measures": {}}, kept)
    assert not near_duplicate_target({"target": "Check-out is by 11:00 [2].", "measures": None}, kept)


def test_a_regenerated_record_replaces_only_a_dropped_original(tmp_path, monkeypatch):
    from training.scripts import prepare

    def write(name, rows):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))

    write("explain-train.jsonl", [{"id": "a", "target": None}, {"id": "b", "target": "{}"}])
    write("explain-train-regenerated.jsonl", [{"id": "a", "target": "{\"x\": 1}", "regenerated": {}}])
    monkeypatch.setattr(prepare, "RAW", tmp_path)
    assert [r["target"] for r in prepare.load("explain", "train")] == ["{\"x\": 1}", "{}"]

    write("explain-train-regenerated.jsonl", [{"id": "b", "target": "{}", "regenerated": {}}])
    with pytest.raises(SystemExit):
        prepare.load("explain", "train")


def test_the_assembled_sft_files_carry_task_ids_and_weights_without_duplicates():
    sft = Path(__file__).resolve().parents[1] / "training" / "datasets" / "sft"
    if not (sft / "train.jsonl").exists():
        pytest.skip("SFT files not assembled")
    train = [json.loads(x) for x in (sft / "train.jsonl").read_text().splitlines()]
    valid = [json.loads(x) for x in (sft / "valid.jsonl").read_text().splitlines()]
    sampling = json.loads((sft / "sampling.json").read_text())
    assert all({"id", "task", "review", "messages"} <= set(r) for r in train + valid)
    assert {r["task"] for r in train} == {"explain", "quiz", "rag"}
    assert len({r["id"] for r in train}) == len(train)
    assert not {r["id"] for r in train} & {r["id"] for r in valid}
    assert sampling["weights"] == {"explain": 1, "quiz": 1, "rag": 3}
    assert sampling["draws_per_epoch"] == sum(sampling["weights"][r["task"]] for r in train)
    excluded = {e["id"] for e in json.loads((sft.parent / "exclusions.json").read_text())["applied"]}
    assert not excluded & {r["id"] for r in train + valid}
