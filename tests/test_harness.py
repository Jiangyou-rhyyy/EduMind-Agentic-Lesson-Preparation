"""Scripted generations verify control flow, never model quality."""

import json
from functools import partial

import pytest

pytest.importorskip("langgraph.graph")
from langgraph.graph import END, START

from edumind.harness import AgentHarness, inference_cost
from edumind.phase2_agent import Generation, ToolSet
from evaluate_planning import evaluate
from evaluate_phase4_sft import probe_metrics, score_probe
from training_rollout import policy_draft, policy_rollout


QUESTION = {"question_id": "q", "question": "What is 2 + 3?", "options": {"a": "4", "b": "5"},
            "answer_key": "b", "split": "test"}
ANSWER = '{"answer":"b","citations":["doc"]}'
PASS = '{"factual":true,"grounded":true,"reasonable":true,"error":"","suggestion":""}'
RETRIEVE = '{"actions":[{"retrieve":"addition"}]}'
LESSON = {"plan": ["A"], "lesson": [{"point": "A", "explanation": "Two plus three equals five."}],
          "citations": ["doc"]}
REQUEST = [{"role": "system", "content": "obsolete prompt"}, {"role": "user", "content": "Teach addition"}]


def reject(field):
    return json.dumps({**json.loads(PASS), field: False, "error": "check addition",
                       "suggestion": "use the addition rule"})


class Script:
    def __init__(self, *texts):
        self.texts = iter(texts)
        self.prompts = []

    def __call__(self, messages, *, tools=None):
        self.prompts.append((messages, tools))
        return Generation(next(self.texts), 5, 2, 0.1)


@pytest.fixture
def tools(tmp_path):
    class Search:
        def search(self, query, *, modality, top_k, split):
            return [{"resource_id": key, "title": key, "score": 1.0} for key in ("doc", "text", "video", "more")]

    (tmp_path / "page.jpg").write_bytes(b"reference-only")
    slide = {"resource_id": "doc", "modality": "slide", "file_path": "page.jpg", "split": "test",
             "text": "Two plus three equals five."}
    article = {"resource_id": "more", "modality": "text", "split": "test", "text": "Addition rule"}
    text = {"resource_id": "text", "modality": "text", "split": "test", "text": "Worksheet"}
    video = {"resource_id": "video", "modality": "video", "split": "test",
             "metadata": {"frame_paths": ["page.jpg", "frame.jpg"]}}
    (tmp_path / "frame.jpg").write_bytes(b"reference-only")
    return ToolSet(tmp_path, {"doc": slide, "text": text, "video": video, "more": article}, Search())


def test_topology_and_retrieval_before_any_generation(tools):
    model = Script(ANSWER, PASS)
    harness = AgentHarness(model, tools)
    # Check declared edges. LangGraph 0.4.8's renderer infers an extra exit for cycles.
    graph = harness.graph.builder
    assert set(graph.nodes) == {"research", "planner", "verifier"}
    assert graph.edges == {(START, "research"), ("research", "planner")}
    branches = {source: set(branch.ends.values()) for source, routes in graph.branches.items()
                for branch in routes.values()}
    assert branches == {"planner": {"research", "verifier"}, "verifier": {"planner", END}}
    row = harness.question(QUESTION)
    assert row["task_success"] and row["stop"] == "passed"
    search, *reads = row["tool_calls"]
    assert search["arguments"]["query"].startswith(QUESTION["question"])
    assert [c["arguments"]["resource_id"] for c in reads] == ["doc", "text", "video"]
    assert row["tool_rounds"] == 1 and row["reviews"][0]["planner_steps"] == 1
    for prompt, specs in model.prompts:
        assert specs is None and "answer_key" not in str(prompt)
        assert "Two plus three equals five." in str(prompt)
        assert "Worksheet" in str(prompt) and "Addition rule" not in str(prompt)
        assert [p["type"] for p in prompt[1]["content"] if p["type"] != "text"] == ["image", "video"]
    cost = inference_cost([row])
    assert cost["model_calls"] == 2 and cost["judge_calls"] == 1 and cost["tool_calls"] == 4


@pytest.mark.parametrize("field", ["grounded", "reasonable", "factual"])
def test_planner_receives_draft_and_feedback_then_decides_to_retrieve(tools, field):
    model = Script(ANSWER, reject(field), RETRIEVE, ANSWER, PASS)
    row = AgentHarness(model, tools).question(QUESTION)
    assert [r["planner_steps"] for r in row["reviews"]] == [1, 2]
    assert [t["role"] for t in row["generations"]] == ["planner", "judge", "planner", "planner", "judge"]
    for prompt, _ in model.prompts[2:4]:
        assert "check addition" in str(prompt) and "use the addition rule" in str(prompt)
        assert ANSWER in prompt[1]["content"][-1]["text"]
    assert "Addition rule" in str(model.prompts[3])
    assert row["observed_resource_ids"] == ["doc", "more", "text", "video"]
    assert row["tool_calls"][4]["arguments"]["query"] == "addition"
    assert [c["arguments"]["resource_id"] for c in row["tool_calls"] if c["name"] == "inspect_resource"] == [
        "doc", "text", "video", "more"]
    assert "check addition" not in str(model.prompts[-1])
    assert row["tool_rounds"] == 2


def test_planner_cap_resets_and_review_can_exceed_default_graph_depth(tools):
    model = Script(*([RETRIEVE, RETRIEVE, ANSWER, reject("factual")] * 6), ANSWER, PASS)
    row = AgentHarness(model, tools).question(QUESTION)
    assert row["stop"] == "passed"
    assert [r["planner_steps"] for r in row["reviews"]] == [3] * 6 + [1]
    assert row["tool_rounds"] == 13
    assert sum(c["name"] == "search_resource" for c in row["tool_calls"]) == 2
    assert len(model.prompts) == 26
    for index in range(2, 24, 4):
        assert "Submit" in model.prompts[index][0][0]["content"]


def test_fact_feedback_keeps_returning_to_planner_until_corrected(tools):
    draft = json.dumps(LESSON)
    bad = json.dumps({**LESSON, "lesson": [{"point": "A", "explanation": "Two plus three is six."}]})
    planner = Script(*([bad] * 5), draft)
    supported = {"text": "Two plus three is five.", "label": "supported"}
    error = {"text": "Two plus three is six.", "label": "contradicted", "feedback": "Correct six to five."}
    judge = Script("bad JSON", *([json.dumps({"facts": [error]})] * 4),
                   json.dumps({"facts": [supported]}))
    state = AgentHarness(planner, tools, fact_verifier=judge).run(REQUEST)
    assert state["stop"] == "passed" and state["answer"] == draft
    assert [r["supported_fraction"] for r in state["reviews"]] == [0, 0, 0, 0, 0, 1]
    assert [r["q_t"] for r in state["reviews"]] == [None, 1, 1, 1, 1, 0]
    assert "Correct six to five." in str(planner.prompts[-1])
    assert "Correct six to five." not in str(judge.prompts[-1])
    assert "Source:" in str(judge.prompts[-1])
    assert all(r["planner_steps"] == 1 for r in state["reviews"])


def test_bernoulli_feedback_then_early_exit_and_new_request(tools):
    draft = json.dumps(LESSON)
    mixed = json.dumps({"facts": [{"text": "A", "label": "supported"},
                                  {"text": "B", "label": "unsupported", "feedback": "Check B."}]})
    planner, judge = Script(draft, RETRIEVE, draft, draft), Script(mixed, mixed, mixed)
    harness = AgentHarness(planner, tools, fact_verifier=judge, review_seed=1)
    state = harness.run(REQUEST)
    first, second = state["reviews"]
    assert first["t"] == 1 and first["p_t"] == first["q_t"] == .5
    assert first["draw"] < first["q_t"] and first["stop"] == ""
    assert "Check B." in str(planner.prompts[1])
    assert second["t"] == 2 and second["q_t"] == pytest.approx(.5 ** 1.5)
    assert second["draw"] >= second["q_t"] and second["planner_steps"] == 2
    assert state["stop"] == "adaptive_stop" and not state["answer"]
    assert second["candidate"] == draft and second["errors"] and len(planner.prompts) == 3
    fresh = harness.run(REQUEST)
    assert len(fresh["reviews"]) == 1 and fresh["reviews"][0]["t"] == 1


@pytest.mark.parametrize("alpha", [-.5, float("inf"), float("nan")])
def test_bad_review_alpha(tools, alpha):
    with pytest.raises(ValueError):
        AgentHarness(Script(), tools, fact_verifier=Script(), review_alpha=alpha)


def test_external_cancellation_does_not_approve_rejected_draft(tools):
    def cancel(messages):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        AgentHarness(Script(json.dumps(LESSON)), tools, fact_verifier=cancel).run(REQUEST)


def test_stubborn_model_must_face_review_even_if_it_only_wants_retrieval(tools):
    model = Script(RETRIEVE, RETRIEVE, PASS, RETRIEVE, json.dumps({**json.loads(ANSWER), "actions": [{"retrieve": "ignored"}]}), PASS)
    row = AgentHarness(model, tools, max_planner_steps=2).question(QUESTION)
    assert "abstain" in row["reviews"][0]["candidate"]
    assert row["reviews"][0]["errors"] and row["tool_rounds"] == 3
    assert row["stop"] == "passed"


def test_one_judge_attempt_per_review_and_fresh_state(tools):
    model = Script(ANSWER, "bad JSON", ANSWER, PASS, ANSWER, PASS)
    harness = AgentHarness(model, tools, top_k=1, max_planner_steps=1)
    repaired, passed = harness.question(QUESTION), harness.question(QUESTION)
    assert repaired["stop"] == "passed" and repaired["reviews"][0]["judge"] is None
    assert len(repaired["reviews"]) == 2
    assert passed["stop"] == "passed" and len(passed["reviews"]) == 1
    assert len(passed["tool_calls"]) == len(repaired["tool_calls"]) == 2


def test_rule_rejection_overrides_judge_and_can_be_fixed_without_search(tools):
    invalid = json.dumps({**LESSON, "plan": ["B"], "citations": ["more"]})
    model = Script(invalid, PASS, json.dumps(LESSON), PASS)
    state = AgentHarness(model, tools).run(REQUEST)
    assert len(state["calls"]) == 4
    assert "order" in str(model.prompts[2]) and "unread IDs" in str(model.prompts[2])
    assert "obsolete prompt" not in str(model.prompts)
    assert json.loads(state["answer"]) == LESSON


def test_search_failure_still_reaches_planner_and_verifier(tools, monkeypatch):
    search = tools.retriever.search
    def fail_once(*args, **kwargs):
        monkeypatch.setattr(tools.retriever, "search", search)
        raise RuntimeError("offline")
    monkeypatch.setattr(tools.retriever, "search", fail_once)
    model = Script(json.dumps(LESSON), PASS, RETRIEVE, json.dumps(LESSON), PASS)
    state = AgentHarness(model, tools).run(REQUEST)
    assert state["calls"][0]["status"] == "execution_error"
    assert "Retrieval failed" in str(model.prompts[0])
    assert state["reviews"][0]["errors"] and state["stop"] == "passed"


@pytest.mark.parametrize("limits", [{"max_planner_steps": -1}, {"max_planner_steps": True},
                                    {"top_k": 0}, {"top_k": 11}, {"top_k": True},
                                    {"max_actions_per_step": 0}, {"max_actions_per_step": True}])
def test_invalid_limits(tools, limits):
    with pytest.raises(ValueError):
        AgentHarness(Script(), tools, **limits)


def test_planning_score_separates_runtime_and_native_training_policy(tools):
    task = {"messages": REQUEST, "id": "t", "task": "test", "target": "A", "visual_id": None,
            "candidates": {"A": {"resource_id": "doc", "markers": [["five"]], "title": "Addition"}},
            "reference": ["A"], "required": ["A"], "edges": [], "known": []}
    harness = AgentHarness(Script(json.dumps(LESSON), PASS), tools)
    metrics, rows = evaluate([task], tools.dataset, harness.run)
    assert metrics["plan_precedes_tools"] is None and rows[0]["answer_accuracy"]
    call = '<tool_call>{"name":"inspect_resource","arguments":{"resource_id":"doc"}}</tool_call>'
    model = Script("<plan>\nA\nZ\n</plan>" + call, json.dumps({k: v for k, v in LESSON.items() if k != "plan"}))
    draft = partial(policy_draft, generator=model, tool=tools, max_rounds=1, max_tool_calls=1)
    metrics, rows = evaluate([task], tools.dataset, draft, training=True)
    assert metrics["plan_precedes_tools"] == 1 and rows[0]["answer_accuracy"]
    assert not rows[0]["reviews"] and len(rows[0]["tool_calls"]) == 1


def test_retrieval_and_arithmetic_are_bounded_research_actions(tools):
    model = Script(RETRIEVE, '{"actions":[{"calculate":"2+3"}]}', ANSWER, PASS)
    row = AgentHarness(model, tools).question(QUESTION)
    assert row["stop"] == "passed"
    assert [call["name"] for call in row["tool_calls"]] == [
        "search_resource", "inspect_resource", "inspect_resource", "inspect_resource",
        "search_resource", "inspect_resource", "calculate"]
    assert row["tool_rounds"] == 3 and row["reviews"][0]["planner_steps"] == 3
    for prompt, _ in model.prompts[-2:]:
        assert "Calculation: 2+3 = 5" in str(prompt) and "Addition rule" in str(prompt)


def test_last_review_can_pass_and_does_not_expose_unread_titles(tools):
    model = Script(ANSWER, reject("factual"), ANSWER, reject("reasonable"), ANSWER, PASS)
    row = AgentHarness(model, tools).question(QUESTION)
    assert row["stop"] == "passed" and len(row["reviews"]) == 3
    assert "Unread titles" not in str(model.prompts) and "more" not in str(model.prompts)
    assert len(row["tool_calls"]) == 4


def test_probe_counts_read_evidence_without_legacy_tool_targets(tools):
    row = AgentHarness(Script(ANSWER, PASS), tools).question(QUESTION)
    item = {"task": "inspect", "gold_ids": ["doc"], "expected_tools": [["inspect_resource"]]}
    metrics = probe_metrics([score_probe(item, row)])
    assert metrics["gold_tool_choice_accuracy"]["rate"] is None
    assert metrics["semantic_evidence_accuracy"]["rate"] == metrics["task_success"]["rate"] == 1


def test_native_sampling_keeps_training_actions_and_tool_budget(tools):
    call = '<tool_call>{"name":"calculate","arguments":{"expression":"2+3"}}</tool_call>'
    samples = iter([{"raw": call, "actions": [1]}, {"raw": ANSWER, "actions": [2]}])
    result = policy_rollout(REQUEST, tools, lambda messages, specs: next(samples), max_rounds=1, max_tool_calls=1)
    assert result["finish"] == "final" and result["answer"] == ANSWER
    assert [turn["actions"] for turn in result["turns"]] == [[1], [2]]
    limited = policy_rollout(REQUEST, tools, lambda messages, specs: {"raw": call}, max_rounds=1, max_tool_calls=0)
    assert limited["finish"] == "tool_budget" and not limited["calls"]

@pytest.mark.parametrize("invalid", [{"search": "addition"}, {"inspect": "more"}, {"retrieve": "topic", "calculate": "2"}])
def test_unwrapped_tool_requests_do_not_execute(tools, invalid):
    model = Script(json.dumps(invalid), PASS, ANSWER, PASS)
    row = AgentHarness(model, tools).question(QUESTION)
    assert row["stop"] == "passed" and row["tool_rounds"] == 1
    assert row["reviews"][0]["errors"] and len(row["reviews"]) == 2
    prompt = model.prompts[0][0][0]["content"]
    assert '"retrieve"' in prompt and '"calculate"' in prompt
    assert '"search"' not in prompt and '"inspect"' not in prompt


def test_backfill_skips_duplicates_and_failed_reads_in_rank_order(tools):
    def search(query, **kwargs):
        return [{"resource_id": key, "title": key, "score": 1.0}
                for key in ("doc", "doc", "text", "text", "video", "more")]

    tools.retriever.search = search
    tools.resources["doc"]["file_path"] = "missing.jpg"
    answer = '{"answer":"b","citations":["text","video"]}'
    model = Script(answer, PASS)
    row = AgentHarness(model, tools, top_k=2).question(QUESTION)
    assert row["stop"] == "passed" and row["observed_resource_ids"] == ["text", "video"]
    assert [c["arguments"]["resource_id"] for c in row["tool_calls"][1:]] == ["doc", "text", "video"]
    assert [c["status"] for c in row["tool_calls"][1:]] == ["execution_error", "ok", "ok"]
    assert "missing.jpg" not in str(model.prompts) and "Addition rule" not in str(model.prompts)
    assert "Failed reads: 1" in str(model.prompts[0])

def test_ordered_batch_shares_evidence_and_returns_once(tools):
    batch = {"actions": [{"retrieve": "worksheet"}, {"calculate": "2+3"}, {"retrieve": "example video"},
                         {"retrieve": "addition"}, {"calculate": "6*7"}]}
    model = Script(json.dumps(batch), ANSWER, PASS)
    row = AgentHarness(model, tools, top_k=1).question(QUESTION)
    assert row["tool_rounds"] == 2 and row["reviews"][0]["planner_steps"] == 2
    assert len(model.prompts) == 3
    assert [(c["item"], c["name"], next(iter(c["arguments"].values()))) for c in row["tool_calls"]
            if c["batch"] == 2] == [
        (1, "search_resource", "worksheet"), (1, "inspect_resource", "text"),
        (2, "calculate", "2+3"), (3, "search_resource", "example video"),
        (3, "inspect_resource", "video"), (4, "search_resource", "addition"),
        (4, "inspect_resource", "more"), (5, "calculate", "6*7")]
    for prompt, _ in model.prompts[1:]:
        assert "2+3 = 5" in str(prompt) and "6*7 = 42" in str(prompt)
        assert "Addition rule" in str(prompt)
        assert [p["type"] for p in prompt[1]["content"] if p["type"] != "text"] == ["image", "video"]


def test_duplicate_queries_and_successful_calculations_skipped_across_batches(tools):
    batch = json.dumps({"actions": [{"retrieve": "addition"}, {"retrieve": "addition"},
                                   {"calculate": "2+3"}, {"calculate": "2+3"}]})
    model = Script(batch, ANSWER, reject("grounded"), batch, ANSWER, PASS)
    row = AgentHarness(model, tools).question(QUESTION)
    assert row["stop"] == "passed" and row["tool_rounds"] == 3
    assert sum(c["name"] == "search_resource" for c in row["tool_calls"]) == 2
    assert sum(c["name"] == "calculate" for c in row["tool_calls"]) == 1
    assert "Duplicate retrieval skipped" in str(model.prompts[4])
    assert "Already calculated" in str(model.prompts[4])
    assert "check addition" in str(model.prompts[4])


def test_failed_calculation_can_retry_and_does_not_block_retrieval(tools):
    original = tools.execute
    attempts = []

    def execute(name, arguments):
        if name == "calculate":
            attempts.append(arguments["expression"])
            if len(attempts) == 1:
                raise ValueError("temporary error")
        return original(name, arguments)

    tools.execute = execute
    model = Script('{"actions":[{"calculate":"2+3"},{"retrieve":"addition"}]}',
                   '{"actions":[{"calculate":"2+3"}]}', ANSWER, PASS)
    row = AgentHarness(model, tools).question(QUESTION)
    assert attempts == ["2+3", "2+3"]
    assert "Calculation failed: 2+3" in str(model.prompts[1])
    assert "Addition rule" in str(model.prompts[1])
    assert "2+3 = 5" in str(model.prompts[2])
    assert "Calculation failed" not in str(model.prompts[-1])
    assert row["stop"] == "passed"


def test_invalid_items_do_not_block_valid_siblings_and_limit_counts_requests(tools):
    batch = {"actions": [None, {"calculate": " "}, {"retrieve": "a", "calculate": "1"},
                         {"calculate": "4*5"}, {"retrieve": "beyond limit"}]}
    model = Script(json.dumps(batch), ANSWER, PASS)
    row = AgentHarness(model, tools, max_actions_per_step=4).question(QUESTION)
    assert "limit 4" in str(model.prompts[0])
    assert "first 4" in str(model.prompts[1]) and "Item 1" in str(model.prompts[1])
    assert [c["name"] for c in row["tool_calls"] if c["batch"] == 2] == ["calculate"]
    assert row["stop"] == "passed"


@pytest.mark.parametrize("invalid", [{"actions": []}, {"actions": {"retrieve": "a"}},
                                     {"actions": [{"calculate": "2+3"}], **json.loads(ANSWER)},
                                     {"retrieve": "a"}, {"calculate": "3+4"}])
def test_invalid_envelopes_cannot_run_tools_or_pass_review(tools, invalid):
    model = Script(json.dumps(invalid), PASS, ANSWER, PASS)
    row = AgentHarness(model, tools).question(QUESTION)
    assert row["stop"] == "passed" and row["tool_rounds"] == 1
    assert row["reviews"][0]["errors"] and len(row["reviews"]) == 2
    assert "actions" not in json.loads(row["reviews"][0]["candidate"])


def test_force_submit_blocks_entire_batch_and_next_review_can_retrieve(tools):
    first = '{"actions":[{"calculate":"1+2"},{"retrieve":"forbidden"}]}'
    model = Script(RETRIEVE, first, PASS, '{"actions":[{"retrieve":"new evidence"},{"calculate":"5*2"}]}',
                   ANSWER, PASS)
    row = AgentHarness(model, tools, max_planner_steps=2).question(QUESTION)
    assert [review["planner_steps"] for review in row["reviews"]] == [2, 2]
    assert row["stop"] == "passed" and "abstain" in row["reviews"][0]["candidate"]
    assert "forbidden" not in str(row["tool_calls"])
    assert [c["arguments"]["expression"] for c in row["tool_calls"] if c["name"] == "calculate"] == ["5*2"]

def test_limit_one_and_result_dependent_calculation_in_next_turn(tools):
    class DependentModel(Script):
        def __call__(self, messages, *, tools=None):
            if not self.prompts:
                assert "limit 1" in messages[0]["content"]
                assert "submit the answer immediately" in messages[0]["content"]
            elif len(self.prompts) == 1:
                assert "2+3 = 5" in str(messages)
                assert "99*99" not in str(messages)
            elif len(self.prompts) == 2:
                assert "5*4 = 20" in str(messages)
            return super().__call__(messages, tools=tools)

    model = DependentModel('{"actions":[{"calculate":"2+3"},{"calculate":"99*99"}]}',
                           '{"actions":[{"calculate":"5*4"}]}', ANSWER, PASS)
    row = AgentHarness(model, tools, max_actions_per_step=1, max_planner_steps=5).question(QUESTION)
    assert row["reviews"][0]["planner_steps"] == 3 and row["stop"] == "passed"
    assert [c["arguments"]["expression"] for c in row["tool_calls"] if c["name"] == "calculate"] == ["2+3", "5*4"]
