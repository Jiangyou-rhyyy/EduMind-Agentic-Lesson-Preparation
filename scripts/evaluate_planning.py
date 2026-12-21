"""Planning metrics shared by inference and the training-time checkpoint scorer."""

from collections import Counter
import math
import re
from time import perf_counter

from edumind.phase2_agent import _decode_json
from edumind.phase4_sft import transform_media
from edumind.planning import normalized, parse_plan, score_plan


def review_lesson(task, plan, reply, opened):
    try:
        obj = _decode_json(reply.strip())
    except (ValueError, RecursionError):
        obj = None
    entries = []
    citations = []
    if isinstance(obj, dict) and set(obj) in ({"lesson", "citations"}, {"plan", "lesson", "citations"}):
        points, sources = obj["lesson"], obj["citations"]
        if (isinstance(points, list) and isinstance(sources, list)
                and all(isinstance(value, str) for value in sources)
                and all(isinstance(point, dict) and set(point) == {"point", "explanation"}
                        and all(isinstance(value, str) and value.strip() for value in point.values()) for point in points)):
            entries, citations = points, sources
    by_point = {row["point"]: normalized(row["explanation"]) for row in entries}
    matched = []
    for code in task["required"]:
        actual = by_point.get(code, "")
        expected = task["candidates"][code]["markers"]
        if actual and all(any(normalized(token) in actual for token in alternatives) for alternatives in expected):
            matched.append(code)
    target = task["target"]
    target_id = task["candidates"][target]["resource_id"]
    valid_cites = bool(citations) and len(set(citations)) == len(citations) and set(citations) <= opened
    numeric = task.get("calculation")
    numeric_ok = True
    if numeric:
        explanation = next((entry["explanation"] for entry in entries if entry["point"] == target), "")
        pattern = r"(-?\d+(?:\.\d+)?)\s*" + re.escape(numeric["unit"].replace("²", "2"))
        matches = re.findall(pattern, explanation.replace("²", "2"), re.IGNORECASE)
        numeric_ok = any(math.isclose(float(value), numeric["result"], abs_tol=1e-6) for value in matches)
    return {"final_valid": bool(entries), "lesson_consistent": bool(entries) and [row["point"] for row in entries] == plan,
            "content_coverage": len(matched) / len(task["required"]), "target_correct_proxy": target in matched,
            "answer_accuracy": target in matched and valid_cites and target_id in citations and numeric_ok,
            "valid_evidence": valid_cites, "citations": citations, "lesson": entries, "matched_content_points": matched}


def score_episode(task, dataset, generate, *, training):
    started = perf_counter()
    messages = transform_media(task.get("prompt", task["messages"]), dataset, resolve=True)
    state = generate(messages)
    turns, traces = state["turns"], state["calls"]
    if training:
        plan, completed = parse_plan("\n".join(turn["text"] for turn in turns))
        first, finished = parse_plan(turns[0]["text"])
        precedes = finished and first == plan
        opened = {c["arguments"]["resource_id"] for c in traces if c["name"] == "inspect_resource" and c["status"] == "ok"}
        stop = state["finish"]
    else:
        plan = _decode_json(state["answer"])["plan"] if state["answer"] else []
        completed, precedes = bool(plan), None
        opened, stop = set(state["evidence"]), state["stop"]
    metrics = score_plan(task, plan, completed)
    if training:
        metrics["complete_valid_plan"] &= precedes
    result = review_lesson(task, plan, state["answer"], opened)
    return {"id": task["id"], "group": task["task"], "target": task["target"],
            "target_title": task["candidates"][task["target"]]["title"], "visual_id": task["visual_id"],
            "reference": task["reference"], "predicted": plan, "plan_precedes_tools": precedes,
            "reviews": state.get("reviews", []), "batches": state.get("batches", []),
            "raw_turns": turns, "tool_calls": traces, "opened": sorted(opened), "stop": stop,
            "seconds": perf_counter() - started, **metrics, **result}


def summarize(predictions):
    n = len(predictions)
    if not n:
        raise ValueError("No planning evaluation tasks")
    values = {key: sum(row[key] for row in predictions) / n for key in
              ("planning_f1", "coverage", "complete_valid_plan", "answer_accuracy", "lesson_consistent",
               "content_coverage", "target_correct_proxy", "valid_evidence", "final_valid")}
    values["plan_precedes_tools"] = (sum(row["plan_precedes_tools"] for row in predictions) / n
                                     if predictions[0]["plan_precedes_tools"] is not None else None)
    edges = sum(row["evaluable_edges"] for row in predictions)
    violations = sum(row["edge_violations"] for row in predictions)
    calls = Counter(call["status"] for row in predictions for call in row["tool_calls"])
    values.update(samples=n, dependency_violation_rate=violations / edges if edges else None,
                  edge_violations=violations, evaluable_edges=edges, tool_status=dict(calls),
                  tool_execution_success=calls["ok"] / sum(calls.values()) if calls else None,
                  seconds=sum(row["seconds"] for row in predictions), stop=dict(Counter(row["stop"] for row in predictions)))
    values["validation_selection_score"] = (0.55 * values["complete_valid_plan"] + 0.25 * values["planning_f1"]
                                            + 0.20 * values["answer_accuracy"])
    return values


def evaluate(tasks, dataset, generate, *, training=False):
    predictions = []
    for task in tasks:
        try:
            result = score_episode(task, dataset, generate, training=training)
        except (OSError, ValueError, RuntimeError) as error:
            result = {"id": task["id"], "group": task["task"], "reference": task["reference"], "predicted": [],
                      "target_title": task["candidates"][task["target"]]["title"], "tool_calls": [], "seconds": 0.0,
                      "plan_precedes_tools": False if training else None, "stop": "inference_error", "error": str(error),
                      **score_plan(task, [], False), **review_lesson(task, [], "", set())}
        predictions.append(result)
    return summarize(predictions), predictions
