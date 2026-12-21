"""Deterministic math and offline rollout checks. No model weights required."""

import json
import math

import numpy as np
import pytest

from edumind.records import write_rows
from edumind.verifier import PROMPT, parse_report, review_facts
from edumind.verifier_reward import group_advantages, score_group
from unittest.mock import Mock

from train_verifier_grpo import load_cases, sample_group


def fact(text, label="supported"):
    return {"text": text, "label": label}


def report(*facts):
    return json.dumps({"facts": facts})


def encode(items):
    table = {"A": [3, 0], "B": [0, 2], "X": [4, 3], "Y": [1, -1], "opposite": [-2, 0]}
    return [table[item["text"]] for item in items]


def test_global_assignment_beats_greedy_and_labels_do_not_rematch():
    gold = [fact("A"), fact("B", "contradicted")]
    results = score_group(gold, [report(fact("X"), fact("Y", "contradicted")),
                                 report(fact("X", "contradicted"), fact("Y"))], encode, batch_size=1)
    # Greedy would take A-X = .8, leaving B-Y negative.
    expected = (.6 + 1 / math.sqrt(2)) / 2
    for row in results:
        assert [(m["gold"], m["pred"]) for m in row["matches"]] == [(0, 1), (1, 0)]
        assert row["split"] == pytest.approx(expected)
    assert results[0]["verify"] == 0
    assert results[1]["verify"] == pytest.approx(expected)


def test_missing_extra_and_duplicate_claims_have_correct_denominators():
    scores = score_group([fact("A"), fact("B")], [
        report(fact("B")), report(fact("A"), fact("B"), fact("B")),
        report(fact("A"), fact("B", "unsupported")), "invalid"], encode)
    assert [r["split"] for r in scores] == pytest.approx([2 / 3, .8, 1, 0])
    assert [r["verify"] for r in scores] == pytest.approx([.5, 1, .5, 0])
    assert len(scores[1]["matches"]) == 2
    negative, = score_group([fact("A")], [report(fact("opposite"))], encode)
    assert negative["split"] == negative["verify"] == -1


@pytest.mark.parametrize("bad", ["{}", "[]", "bad", report(), report(fact("A", "true")),
                                 report(fact("")), '{"facts":[],"facts":[]}', report(fact("A"), {})])
def test_unusable_reviews_fail_closed(bad):
    assert not parse_report(bad)
    assert review_facts(bad, [])["errors"]
    row, = score_group([fact("A")], [bad], lambda items: pytest.fail("No facts to embed"))
    assert row["split"] == row["verify"] == 0


def test_errors_and_rule_failures_return_to_planner():
    row = review_facts(report(fact("A"), fact("B", "unsupported")), ["Missing citation"])
    assert row["supported_fraction"] == .5 and "Missing citation" in row["errors"]
    assert "Retrieve" in row["errors"][-1]
    assert review_facts(report(fact("A")), ["Bad plan"])["errors"] == ["Bad plan"]


@pytest.mark.parametrize("draw,stop", [(.1249, ""), (.125, "adaptive_stop"), (.9, "adaptive_stop")])
def test_probability_is_for_continuation_and_ties_stop(draw, stop):
    rng = Mock()
    rng.random.return_value = draw
    result = review_facts(report(fact("A"), fact("B", "contradicted")), [], t=3, alpha=1, rng=rng)
    rng.random.assert_called_once_with()
    assert result["q_t"] == .125 and result["stop"] == stop


def test_malformed_reports_and_hard_errors_cannot_exit_by_chance():
    rng = Mock()
    for raw, errors in [("bad JSON", []), (report(fact("A")), ["Missing citation"])]:
        row = review_facts(raw, errors, t=40, rng=rng)
        assert row["stop"] == "" and row["q_t"] is None and row["draw"] is None
    rng.random.assert_not_called()


def test_invalid_gold_and_embeddings_are_errors():
    for gold in ([], [fact("A"), fact("a")], [fact("A", "maybe")]):
        with pytest.raises(ValueError):
            score_group(gold, [report(fact("B"))], encode)
    for vector in ([0, 0], [np.nan, 1], [np.inf, 1]):
        with pytest.raises(ValueError):
            score_group([fact("A")], [report(fact("B"))], lambda items: [vector] * len(items))


def test_standardize_before_weighting_constant_and_canceling_columns():
    scores = [{"split": 0, "verify": .51}, {"split": 1, "verify": .50}]
    adv, z = group_advantages(scores, {"split": .75, "verify": .25})
    np.testing.assert_allclose(z, [[-1, 1], [1, -1]])
    np.testing.assert_allclose(adv, [-.5, .5])
    adv, _ = group_advantages(scores, {"split": .5, "verify": .5})
    assert np.max(np.abs(adv)) < 1e-8
    scores[0]["verify"] = .50
    adv, _ = group_advantages(scores, {"split": .5, "verify": .5})
    np.testing.assert_allclose(adv, [-.5, .5])
    with pytest.raises(ValueError):
        group_advantages(scores[:1], {"split": .5, "verify": .5})


def test_same_input_independent_reports_and_no_gold_in_prompt():
    case = {"id": "lesson", "request": "Explain", "sources": [{"text": "source text"}],
            "candidate": {"lesson": "A"}, "gold": [fact("A", "contradicted")]}
    replies = iter([report(fact("A")), report(fact("A", "contradicted"))])
    prompts = []

    def sample(generator, messages, tokens, clip):
        assert tokens == 150 and clip == .2
        prompts.append(messages)
        return {"raw": next(replies)}

    settings = {"max_new_tokens": 150, "clip": .2, "group_size": 2, "weights": {"split": .5, "verify": .5}}
    episodes, adv, record = sample_group(None, case, encode, settings, sample)
    assert len(episodes) == 2 and all(len(e["turns"]) == 1 for e in episodes)
    assert prompts[0] == prompts[1] and prompts[0][0]["content"] == PROMPT
    user = str(prompts[0][1])
    assert "source text" in user and "Candidate to review" in user and "contradicted" not in user
    assert record["z_split"] == [0, 0] and record["z_verify"] == [-1, 1]
    np.testing.assert_allclose(adv, [-.5, .5])


def test_loader_checks_document_split_and_reads_no_test_file(tmp_path):
    resources = {}
    for split in ("train", "validation"):
        resources[split] = {"text": "example", "split": split, "parent_resource_id": split}
        write_rows(tmp_path / f"{split}.jsonl", [{"id": split, "split": split, "candidate": {"lesson": split},
                   "gold": [fact("A")], "sources": [{"resource_id": split, "text": "example"}]}])
    assert set(load_cases(tmp_path, resources)) == {"train", "validation"}
    resources["validation"]["parent_resource_id"] = "train"
    with pytest.raises(ValueError, match="Shared"):
        load_cases(tmp_path, resources)


def test_template_builder_checks_text_and_preserves_split(tmp_path):
    from build_verifier_data import build_cases

    resources = {"d": {"resource_id": "d", "section_id": "lesson/T_1", "parent_resource_id": "book",
                       "modality": "text", "split": "train", "text": "A square has four sides and four right angles.",
                       "knowledge_ids": ["geometry"]}}
    seeds = [{"id": "square", "topic": "1", "question": "Describe a square.", "split": "train",
              "anchor": "four sides", "facts": [{"id": "a", "evidence_anchors": ["four right angles"]}]}]
    claims = {"square": {"supported": "A square has four sides", "also_supported": "A square has four right angles",
                         "unsupported": "The square is red", "contradicted": "A square has five sides"}}
    cases = build_cases(tmp_path, resources, seeds, claims)
    assert len(cases) == 6 and all(c["split"] == "train" for c in cases)
    assert {f["label"] for c in cases for f in c["gold"]} == {"supported", "unsupported", "contradicted"}
    seeds[0]["anchor"] = "six sides"
    with pytest.raises(ValueError, match="anchor missing"):
        build_cases(tmp_path, resources, seeds, claims)
