from app.prompts.explanation_prompts import STYLE_GUIDES, SYSTEM_PROMPT, build_explanation_prompt
from app.prompts.quiz_prompts import build_quiz_prompt
from app.schemas.explanation import ExplanationStyle


def test_every_style_has_a_guide():
    assert set(STYLE_GUIDES) == set(ExplanationStyle)


def test_explanation_prompt_fences_the_topic_and_includes_style_rules():
    prompt = build_explanation_prompt("Black holes", ExplanationStyle.ELI5)
    assert prompt.system == SYSTEM_PROMPT
    assert "<topic>Black holes</topic>" in prompt.user
    assert "Like I'm Five" in prompt.user
    for rule in STYLE_GUIDES[ExplanationStyle.ELI5].rules:
        assert rule in prompt.user


def test_creative_styles_are_sampled_hotter_than_technical():
    temp = {s: build_explanation_prompt("x", s).options.temperature for s in ExplanationStyle}
    assert temp[ExplanationStyle.TECHNICAL] < temp[ExplanationStyle.SIMPLE] < temp[ExplanationStyle.BOLLYWOOD]


def test_quiz_prompt_is_grounded_in_the_explanation_and_low_temperature():
    prompt = build_quiz_prompt("Black holes", "Gravity so strong light can't escape.", count=5)
    assert "<explanation>\nGravity so strong light can't escape.\n</explanation>" in prompt.user
    assert "Write 5 multiple-choice questions" in prompt.user
    assert prompt.options.temperature <= 0.3
