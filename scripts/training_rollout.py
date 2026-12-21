"""Native policy trajectories for SFT checkpoint scoring."""

import json

from edumind.phase2_agent import _call_candidates, _run_tool
from edumind.planning import PLAN


def policy_rollout(messages, tool, generate, *, max_rounds, max_tool_calls):
    messages = list(messages)
    sampled, calls = [], []
    finish = "tool_budget"
    final = ""
    for round_number in range(max_rounds + 1):
        turn = generate(messages, tool.specs)
        raw = turn.get("raw", turn.get("text"))
        sampled.append(turn)
        candidates = _call_candidates(raw)
        if not candidates:
            final = PLAN.sub("", raw).strip()
            finish = "final"
            break
        if round_number == max_rounds or len(candidates) + len(calls) > max_tool_calls:
            break
        messages.append({"role": "assistant", "content": raw})
        for candidate in candidates:
            call, media = _run_tool(tool, candidate, round_number + 1)
            calls.append(call)
            messages.append({"role": "tool", "content": [{"type": "text", "text": json.dumps(call["observation"])}, *media]})
    return {"turns": sampled, "calls": calls, "finish": finish, "answer": final}


def policy_draft(messages, *, generator, tool, max_rounds, max_tool_calls):
    def greedy(history, specs):
        return vars(generator(history, tools=specs))

    return policy_rollout(messages, tool, greedy, max_rounds=max_rounds, max_tool_calls=max_tool_calls)
