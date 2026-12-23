import pytest
from pydantic import ValidationError

from app.schemas.explanation import ExplainRequest, Explanation, ExplanationStyle
from app.schemas.quiz import QuizDraft, QuizQuestionDraft, QuizRequest
from tests.conftest import VALID_QUIZ


class TestExplainRequest:
    def test_trims_and_collapses_whitespace_in_topic(self):
        assert ExplainRequest(topic="  Black   holes ").topic == "Black holes"

    def test_defaults_to_simple_style(self):
        assert ExplainRequest(topic="Black holes").style is ExplanationStyle.SIMPLE

    @pytest.mark.parametrize("topic", ["", "   ", "\n\t"])
    def test_rejects_empty_topic(self, topic):
        with pytest.raises(ValidationError, match="Enter a topic"):
            ExplainRequest(topic=topic)

    def test_rejects_too_short_and_too_long_topics(self):
        with pytest.raises(ValidationError, match="at least 2"):
            ExplainRequest(topic="a")
        with pytest.raises(ValidationError, match="under 200"):
            ExplainRequest(topic="x" * 201)

    @pytest.mark.parametrize("style", [s.value for s in ExplanationStyle])
    def test_accepts_every_frontend_style(self, style):
        assert ExplainRequest(topic="ML", style=style).style.value == style

    def test_accepts_readable_alias_for_eli5(self):
        assert ExplainRequest(topic="ML", style="like_im_five").style is ExplanationStyle.ELI5

    def test_rejects_unsupported_style(self):
        with pytest.raises(ValidationError, match="Unsupported style 'pirate'"):
            ExplainRequest(topic="ML", style="pirate")


def test_explanation_serialises_in_camel_case():
    e = Explanation(
        topic="t", style="simple", title="T", summary="s", explanation=["p"], analogy="a",
        example="e", key_takeaways=["k"], follow_up_questions=["q"], model="m",
    )
    data = e.model_dump(by_alias=True)
    assert {"keyTakeaways", "followUpQuestions", "source"} <= data.keys()
    assert data["source"] == "llm"


class TestQuizSchemas:
    def test_valid_quiz_draft(self):
        assert len(QuizDraft.model_validate(VALID_QUIZ).questions) == 5

    def test_requires_exactly_four_options(self):
        with pytest.raises(ValidationError):
            QuizQuestionDraft(question="Q?", options=["a", "b", "c"], correct_index=0, rationale="r")

    def test_correct_index_must_point_at_an_option(self):
        with pytest.raises(ValidationError):
            QuizQuestionDraft(question="Q?", options=["a", "b", "c", "d"], correct_index=4, rationale="r")

    def test_options_must_be_distinct(self):
        with pytest.raises(ValidationError, match="distinct"):
            QuizQuestionDraft(question="Q?", options=["a", "A", "c", "d"], correct_index=0, rationale="r")

    def test_quiz_request_needs_real_explanation_text(self):
        with pytest.raises(ValidationError):
            QuizRequest(topic="ML", explanation="too short")
