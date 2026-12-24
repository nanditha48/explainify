"""
Memory scorecard (Phase 5, Stage 5): the DETERMINISTIC memory behaviours, per evaluation dimension.

    python -m evaluation.memory_scorecard [--json PATH]

These behaviours are rules (who may read a conversation, what "make it simpler" resolves to, what is
deleted), not model quality, so they are checked by tests, through the real API and the real
database, with a scripted LLM. Rather than restate those checks in a second place, the scorecard
RUNS the memory tests and reports them per dimension. A mapped test that no longer exists fails the
scorecard, so the mapping can't silently rot; a memory test that maps to no dimension is listed.

Model-dependent memory quality (does llama3.1 resolve "why does it need sunlight?" to
photosynthesis? does it use a saved preference?) is measured separately, live:
evaluation/memory_live_eval.py.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

TEST_FILES = ["tests/test_memory_unit.py", "tests/test_memory_api.py", "tests/test_memory_orchestrators.py",
              "tests/test_memory_mcp.py"]

DIMENSIONS: dict[str, list[str]] = {
    "follow_up_resolution": [
        "test_fixed_follow_up_phrasings", "test_simpler_steps_down_one_style",
        "test_deeper_steps_up_and_an_explicit_style_wins", "test_again_keeps_the_topic_and_style_and_asks_for_new_words",
        "test_another_example_avoids_the_one_already_given_and_marks_it_as_data",
        "test_previous_returns_the_earlier_topic_in_its_own_style", "test_compare_uses_the_last_two_distinct_topics",
        "test_compare_topic_is_kept_within_the_topic_limit", "test_follow_ups_in_a_conversation",
        "test_a_comparison_is_not_itself_a_topic_to_go_back_to_or_compare", "test_explain_topic_conversation"],
    "reference_resolution": [
        "test_a_pronoun_reference_goes_to_the_guarded_rewriter",
        "test_a_rewrite_that_adds_words_is_rejected_and_the_text_is_used_as_typed",
        "test_the_stored_rewrite_is_the_topic_not_the_raw_text", "test_document_follow_ups_use_the_stored_conversation",
        "test_stored_turns_are_the_rewrite_history_and_the_turn_is_saved", "test_ask_document_conversation",
        "test_rewriting_disabled_means_no_llm_call"],
    "topic_change_isolation": [
        "test_new_topics_are_not_follow_ups", "test_a_new_topic_in_a_conversation_ignores_it_without_an_llm_call",
        "test_a_follow_up_with_nothing_before_it_is_an_error", "test_compare_and_previous_need_two_topics",
        "test_a_follow_up_with_nothing_to_follow", "test_a_follow_up_needs_something_to_follow"],
    "history_correctness": [
        "test_follow_ups_in_a_conversation", "test_only_the_configured_number_of_turns_is_kept",
        "test_an_abstention_is_saved_too", "test_a_failed_save_still_returns_the_explanation",
        "test_a_failed_save_still_returns_the_answer", "test_a_conversation_deleted_mid_request_is_reported_unsaved",
        "test_a_failed_load_is_an_error_not_a_silent_loss_of_context", "test_both_orchestrators_agree_with_memory",
        "test_graph_steps_include_the_memory_nodes"],
    "session_isolation": [
        "test_one_session_cannot_reach_another_sessions_memory",
        "test_an_unowned_conversation_is_not_readable_with_a_session", "test_a_conversation_id_that_never_existed",
        "test_missing_or_unknown_sessions", "test_the_token_is_stored_only_as_a_hash",
        "test_tokens_and_ids_never_reach_storage_or_logs_as_they_are"],
    "preference_application": [
        "test_saved_preferences_shape_explanations_only_where_relevant", "test_saved_difficulty_is_the_quiz_default",
        "test_relevant_items_share_a_word_stem_with_the_topic",
        "test_no_profile_or_nothing_relevant_leaves_the_prompt_unchanged",
        "test_profile_block_is_fenced_and_labelled_as_not_an_instruction",
        "test_preferences_are_never_used_for_document_answers"],
    "disabled_memory": [
        "test_a_new_session_has_memory_off_and_nothing_saved", "test_nothing_is_saved_while_memory_is_off",
        "test_turning_memory_off_keeps_but_stops_using_preferences_and_deleting_still_works",
        "test_conversations_need_server_memory_on", "test_without_conversation_or_session_the_explanation_is_unchanged",
        "test_without_a_conversation_nothing_changes", "test_without_conversation_arguments_explain_topic_is_unchanged",
        "test_with_the_database_down"],
    "deletion_and_clearing": [
        "test_create_update_delete_and_clear_preferences",
        "test_forget_me_deletes_the_session_its_preferences_and_conversations",
        "test_deleting_a_document_deletes_its_conversations", "test_expired_conversations_are_gone",
        "test_expired_sessions_and_conversations_are_purged"],
    "cross_conversation_contamination": [
        "test_two_conversations_in_one_session_do_not_share_turns", "test_a_conversation_is_for_one_kind_and_one_document",
        "test_an_mcp_conversation_is_not_an_explain_conversation", "test_a_document_conversation_needs_an_existing_document",
        "test_conversation_and_client_history_together_are_refused"],
    "privacy": [
        "test_logs_hold_no_conversation_text_or_ids", "test_the_access_log_shows_conversation_fingerprints_not_ids",
        "test_personal_data_screen", "test_invalid_or_personal_preferences_are_refused",
        "test_invalid_preferences_are_rejected", "test_preference_values_are_normalised",
        "test_list_preferences_are_limited", "test_conversation_errors"],
}


def run_tests() -> dict[str, str]:
    """test function name → passed | failed | skipped (parametrised cases: worst outcome)."""
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "memory.xml"
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-m", "not live", "-p", "no:cacheprovider",
                        f"--junitxml={report}", *TEST_FILES], capture_output=True, text=True)
        outcomes: dict[str, str] = {}
        rank = {"passed": 0, "skipped": 1, "failed": 2}
        for case in ET.parse(report).getroot().iter("testcase"):
            name = case.get("name", "").split("[")[0]
            outcome = "failed" if case.find("failure") is not None or case.find("error") is not None else \
                "skipped" if case.find("skipped") is not None else "passed"
            if rank[outcome] >= rank[outcomes.get(name, "passed")]:
                outcomes[name] = outcome
    return outcomes


def scorecard(outcomes: dict[str, str]) -> dict:
    missing = sorted({t for tests in DIMENSIONS.values() for t in tests} - set(outcomes))
    mapped = {t for tests in DIMENSIONS.values() for t in tests}
    dims = {}
    for dim, tests in DIMENSIONS.items():
        results = {t: outcomes.get(t, "missing") for t in tests}
        dims[dim] = {"tests": len(tests), "passed": sum(v == "passed" for v in results.values()),
                     "not_passed": {t: v for t, v in results.items() if v != "passed"}}
    return {"dimensions": dims, "missing_tests": missing, "unmapped_tests": sorted(set(outcomes) - mapped),
            "all_passed": not missing and all(not d["not_passed"] for d in dims.values()),
            "tests_run": len(outcomes)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    card = scorecard(run_tests())
    for dim, d in card["dimensions"].items():
        print(f"{dim:<34} {d['passed']}/{d['tests']}" + (f"  NOT PASSED: {d['not_passed']}" if d["not_passed"] else ""))
    print(f"tests run: {card['tests_run']}, missing: {card['missing_tests']}, unmapped: {card['unmapped_tests']}")
    if args.json:
        args.json.write_text(json.dumps(card, indent=2))
        print(f"Wrote {args.json}")
    sys.exit(0 if card["all_passed"] else 1)


if __name__ == "__main__":
    main()
