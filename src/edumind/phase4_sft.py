"""Portable native tool conversations and assistant-only supervision."""

import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from .phase2_agent import TOOL_SPECS, ToolSchemaError, _final_answer, _validate_tool


def assistant_mask(ids, *, start_token, end_token, assistant_header, turns):
    labels = [-100] * len(ids)
    start = None
    found = 0
    for position, token in enumerate(ids):
        if token == start_token:
            if start is not None:
                raise ValueError("An assistant turn ended without EOS")
            begin = position + 1
            end = begin + len(assistant_header)
            if ids[begin:end] == assistant_header:
                start = end
        if token == end_token and start is not None:
            labels[start:position + 1] = ids[start:position + 1]
            found += 1
            start = None
    if start is not None or found != turns or not found:
        raise ValueError("Unexpected number of assistant turns in the native template")
    return labels


def observation_ids(name, observation):
    if observation.get("ok"):
        if name == "search_resource":
            return {row["resource_id"] for row in observation["results"]}
        if name == "inspect_resource":
            return {observation["resource_id"]}
    return set()


def audit_trace(item, trace, answer):
    reasons = []
    seen, observed = set(), set()
    for step in trace:
        call, observation = step["call"], step["observation"]
        try:
            _validate_tool(call["name"], call["arguments"], TOOL_SPECS)
        except ToolSchemaError:
            reasons.append("invalid_parameters" if call["name"] in TOOL_NAMES else "invalid_tool")
            continue
        identity = json.dumps(call, sort_keys=True)
        if identity in seen:
            reasons.append("duplicate_call")
        seen.add(identity)
        if not observation.get("ok"):
            reasons.append("execution_failure")
        observed.update(observation_ids(call["name"], observation))
    parsed, cites, malformed = _final_answer(answer, item["options"], agent=True)
    if malformed or parsed != item["answer_key"]:
        reasons.append("incorrect_answer")
    gold = set(item.get("gold_ids", ()))
    allowed = observed | set(item.get("supplied_evidence_ids", ()))
    if gold and (not cites or not set(cites) <= gold & allowed or len(set(cites)) != len(cites)):
        reasons.append("invalid_evidence")
    if not gold and cites:
        reasons.append("invalid_evidence")
    expected_tools = item.get("expected_tools")
    if expected_tools is not None and [step["call"]["name"] for step in trace] not in expected_tools:
        reasons.append("incorrect_tool_sequence")
    if "expected_result" in item and not any(row["observation"].get("result") == item["expected_result"] for row in trace):
        reasons.append("incorrect_answer")
    return sorted(set(reasons))


TOOL_NAMES = {spec["function"]["name"] for spec in TOOL_SPECS}


def final_json(item, citations=()):
    return json.dumps({"answer": item["answer_key"], "citations": list(citations)}, separators=(",", ":"))


def transform_media(messages, dataset, *, resolve):
    """Write media paths relative to the immutable dataset and resolve them for Qwen."""
    dataset = dataset.resolve()

    def handle(value):
        if resolve:
            path = (dataset / value).resolve()
            if not path.is_relative_to(dataset) or not path.is_file():
                raise ValueError(f"Missing or external resource: {value}")
            return path.as_uri()
        parsed = urlparse(value)
        if parsed.scheme != "file" or parsed.netloc:
            raise ValueError(f"Unexpected media URI: {value}")
        return Path(url2pathname(parsed.path)).relative_to(dataset).as_posix()

    result = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            content = [part.copy() for part in content]
            for part in content:
                if part["type"] == "image":
                    part["image"] = handle(part["image"])
                if part["type"] == "video":
                    part["video"] = [handle(path) for path in part["video"]]
        result.append({**message, "content": content})
    return result
