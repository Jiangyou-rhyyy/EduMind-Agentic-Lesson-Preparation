"""Shared Qwen3-VL backend, native tool protocol and QA scoring."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
import json
import math
import operator
from pathlib import Path
import re
import time


MODALITIES = ("text", "image", "slide", "pdf_page", "video")
MAX_SEARCH_RESULTS = 10
MAX_TOOL_ROUNDS = 3
MAX_NEW_TOKENS = 192
MAX_IMAGE_PIXELS = 1024 * 768
MAX_VIDEO_PIXELS_PER_FRAME = 448 * 336


def _spec(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


TOOL_SPECS = (
    _spec("search_resource", "Search the educational resource collection. Returns matching resource IDs, titles, modalities, and scores.", {
        "query": {"type": "string", "minLength": 1, "maxLength": 600},
        "modality": {"type": "string", "enum": list(MODALITIES)},
        "top_k": {"type": "integer", "minimum": 1, "maximum": MAX_SEARCH_RESULTS},
    }, ["query"]),
    _spec("inspect_resource", "Open a resource by its resource_id to read its content and provenance. May return an image or a set of video frames.", {
        "resource_id": {"type": "string", "minLength": 1, "maxLength": 128},
    }, ["resource_id"]),
    _spec("calculate", "Evaluate arithmetic with numbers, parentheses, +, -, *, /, %, //, and **.", {
        "expression": {"type": "string", "minLength": 1, "maxLength": 160},
    }, ["expression"]),
)

QA_INSTRUCTION = (
    "Answer the science multiple-choice question using its option labels. "
    'Return exactly one JSON object of the form {"answer":"a","citations":[]} '
    "with the chosen option label in answer and any resource IDs you relied on in citations. "
    "Use an empty citations list if you did not use any resource IDs."
)
AGENT_INSTRUCTION = (
    " You may use a tool if it helps or answer directly. "
    f"You may make tool calls in up to {MAX_TOOL_ROUNDS} assistant turns. "
    "Use the given tool-call format whenever calling tools. After using tools, give the final JSON answer."
)
_CALL_MARKER = re.compile(r"</?tool_call[^\s>]*>?")
_SIMPLE_ANSWER = re.compile(r"(?:Answer:\s*)?([A-Za-z0-9]{1,4})[.)]?", re.IGNORECASE)
_BINARY_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MAX_ABS_VALUE = 10**12


@dataclass(frozen=True)
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    elapsed_seconds: float


class ToolSchemaError(ValueError):
    """The parsed invocation does not conform to a declared tool schema."""


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _checked_number(value):
    if type(value) not in (int, float) or abs(value) > _MAX_ABS_VALUE or not math.isfinite(value):
        raise ValueError("Arithmetic values must be finite numbers with magnitude at most 10^12.")
    return value


def calculate(expression: str):
    """Evaluate only bounded numeric arithmetic with no name or call resolution."""
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 160:
        raise ValueError("The expression must contain between 1 and 160 characters.")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, RecursionError) as error:
        raise ValueError("The expression is not valid arithmetic.") from error
    if sum(1 for _ in ast.walk(tree)) > 48:
        raise ValueError("The expression contains too many terms.")

    def visit(node):
        if isinstance(node, ast.Constant):
            return _checked_number(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _checked_number(_UNARY_OPS[type(node.op)](visit(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("The magnitude of an exponent must be at most 12.")
            return _checked_number(_BINARY_OPS[type(node.op)](left, right))
        raise ValueError("Only numeric arithmetic is allowed.")

    try:
        return visit(tree.body)
    except ArithmeticError as error:
        raise ValueError("The expression has no finite real result.") from error


def _local_media(dataset, relative_path):
    root = dataset.resolve()
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("The dataset resource does not declare a media file.")
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Dataset media is unavailable for {relative_path}.")
    return path.as_uri()


def _image_content(dataset, relative_path):
    return {"type": "image", "image": _local_media(dataset, relative_path), "max_pixels": MAX_IMAGE_PIXELS}


def resource_content(dataset: Path, resource: dict):
    """Return the real article, media paths and provenance with renderable vision inputs."""
    metadata = resource.get("metadata") or {}
    modality = resource["modality"]
    path = resource.get("file_path")
    result = {
        "ok": True, "resource_id": resource["resource_id"], "modality": modality,
        "title": metadata.get("title") or resource.get("caption") or resource["resource_id"],
        "caption": resource.get("caption") or "",
        "text": (resource.get("text") or metadata.get("transcript") or "")[:3500],
        "provenance": {
            key: value for key, value in {
                "source": resource.get("source"), "source_url": resource.get("source_url"),
                "parent_resource_id": resource.get("parent_resource_id"),
                "section_id": resource.get("section_id"), "split": resource.get("split"),
                "license": resource.get("license"), "page_number": metadata.get("page_number"),
                "presentation_url": metadata.get("presentation_url"),
                "original_path": metadata.get("original_path"), "media_url": metadata.get("media_url"),
                "start_seconds": metadata.get("start_seconds"), "end_seconds": metadata.get("end_seconds"),
            }.items() if value is not None
        },
    }
    attachments = []
    if modality in {"image", "slide", "pdf_page"}:
        attachments.append(_image_content(dataset, path))
        result["media_paths"] = [path]
    elif modality == "video":
        frame_paths = metadata.get("frame_paths") or []
        if len(frame_paths) < 2:
            raise ValueError("The resource does not have enough sampled video frames.")
        frame_paths = frame_paths[:8]
        duration = (metadata.get("end_seconds") or 0) - (metadata.get("start_seconds") or 0)
        fps = len(frame_paths) / duration if duration > 0 else 1.0
        attachments.append({
            "type": "video", "video": [_local_media(dataset, frame) for frame in frame_paths],
            "sample_fps": fps, "max_pixels": MAX_VIDEO_PIXELS_PER_FRAME,
        })
        result["media_paths"] = frame_paths
        result["sampled_frame_fps"] = fps
    elif modality != "text":
        raise ValueError(f"The resource has unsupported modality {modality}.")
    return result, attachments


def _validate_tool(name, arguments, specs):
    parameters = next(
        (spec["function"]["parameters"] for spec in specs if spec["function"]["name"] == name), None,
    )
    if parameters is None:
        raise ToolSchemaError("The tool name is not available.")
    fields = parameters["properties"]
    if not isinstance(arguments, dict) or set(arguments) - fields.keys():
        raise ToolSchemaError("Arguments must be an object containing only defined fields.")
    if set(parameters["required"]) - arguments.keys():
        raise ToolSchemaError("One or more required arguments are missing.")
    for key, value in arguments.items():
        field = fields[key]
        if field["type"] == "string":
            if not isinstance(value, str) or not value.strip():
                raise ToolSchemaError(f"{key} must be a nonempty string.")
            if ("maxLength" in field and len(value) > field["maxLength"]) or (
                "enum" in field and value not in field["enum"]
            ):
                raise ToolSchemaError(f"{key} has an unsupported value.")
        elif type(value) is not int or not field["minimum"] <= value <= field["maximum"]:
            raise ToolSchemaError(f"{key} must be an integer from {field['minimum']} to {field['maximum']}.")


class ToolSet:
    def __init__(self, dataset: Path, resources: dict, retriever=None, *, split="test", specs=TOOL_SPECS):
        self.dataset = dataset
        self.resources = resources
        self.retriever = retriever
        self.split = split
        self.specs = specs

    def execute(self, name, arguments):
        _validate_tool(name, arguments, self.specs)
        if name == "calculate":
            return {"ok": True, "result": calculate(arguments["expression"])}, []
        if name == "inspect_resource":
            resource = self.resources.get(arguments["resource_id"])
            if not resource or resource.get("split") != self.split:
                raise ValueError(f"The requested resource is unavailable in the {self.split} split.")
            return resource_content(self.dataset, resource)

        if self.retriever is None:
            raise ValueError("The resource search index is unavailable.")
        top_k = arguments.get("top_k", 5)
        modality = arguments.get("modality")
        results = self.retriever.search(
            arguments["query"], modality=modality, top_k=top_k, split=self.split,
        )
        matches = []
        for row in results:
            resource = self.resources.get(row["resource_id"])
            if not resource or resource.get("split") != self.split or (
                modality is not None and resource["modality"] != modality
            ):
                continue
            matches.append({
                "resource_id": row["resource_id"], "title": row["title"],
                "modality": resource["modality"], "score": float(row["score"]),
            })
        return {"ok": True, "results": matches[:top_k]}, []


def _decode_json(raw):
    def strict_object(entries):
        result = {}
        for key, value in entries:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key}.")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant {value}.")

    return json.loads(raw, object_pairs_hook=strict_object, parse_constant=reject_constant)


def _call_candidates(raw):
    """Preserve every detected native tool-call candidate, including broken blocks."""
    pending = None
    candidates = []
    for marker in _CALL_MARKER.finditer(raw):
        tag = marker.group()
        if tag == "</tool_call>" and pending:
            block = raw[pending.start():marker.end()]
            if pending.group() == "<tool_call>":
                try:
                    candidates.append((block, _decode_json(raw[pending.end():marker.start()].strip())))
                except (ValueError, RecursionError):
                    candidates.append((block, None))
            else:
                candidates.append((block, None))
            pending = None
            continue
        if pending:
            candidates.append((raw[pending.start():marker.start()], None))
        pending = None if tag.startswith("</") else marker
        if pending is None:
            candidates.append((tag, None))
    if pending:
        candidates.append((raw[pending.start():], None))
    return candidates


def _final_answer(raw, options, *, agent):
    parsed = None
    try:
        parsed = _decode_json(raw.strip())
    except (ValueError, RecursionError):
        pass
    labels = {str(key).casefold(): key for key in options}
    answer = parsed.get("answer") if isinstance(parsed, dict) else parsed
    if not isinstance(answer, str):
        match = _SIMPLE_ANSWER.fullmatch(raw.strip())
        answer = match.group(1) if match else ""
    normalized = labels.get(answer.strip().casefold())
    citations = parsed.get("citations") if isinstance(parsed, dict) else None
    valid_citations = isinstance(citations, list) and all(
        isinstance(citation, str) and citation.strip() for citation in citations
    )
    valid = (
        isinstance(parsed, dict) and parsed.keys() == {"answer", "citations"}
        and normalized is not None and valid_citations and (agent or not citations)
    )
    return normalized, citations if valid_citations else [], None if valid else "final_schema"


def question_messages(item, dataset, resources, *, agent):
    instruction = QA_INSTRUCTION + (AGENT_INSTRUCTION if agent else "")
    options = "\n".join(f"{key}. {value}" for key, value in item["options"].items())
    content = []
    image_id = item.get("image_resource_id")
    if image_id:
        resource = resources.get(image_id)
        if not resource or resource["modality"] != "image" or resource["split"] != item["split"]:
            raise ValueError(f"Question diagram {image_id} is missing from its split.")
        content.append(_image_content(dataset, resource.get("file_path")))
    content.append({"type": "text", "text": f"{item['question']}\n\n{options}"})
    return [{"role": "system", "content": instruction}, {"role": "user", "content": content}]


def _error(code, message):
    return {"ok": False, "error": {"code": code, "message": message}}


def _run_tool(tools, candidate, round_number):
    raw, parsed = candidate
    trace = {"round": round_number, "raw": raw, "name": None, "arguments": None}
    if not isinstance(parsed, dict) or parsed.keys() != {"name", "arguments"} or not isinstance(parsed["name"], str):
        trace["status"] = "format_error"
        trace["observation"] = _error("tool_format", "Use a tool_call block containing a JSON object with name and arguments.")
        return trace, []
    name, arguments = parsed["name"], parsed["arguments"]
    trace.update(name=name, arguments=arguments)
    try:
        _validate_tool(name, arguments, tools.specs)
    except ToolSchemaError as error:
        trace["status"] = "schema_error"
        trace["observation"] = _error("tool_schema", str(error))
        return trace, []
    try:
        trace["observation"], media = tools.execute(name, arguments)
    except Exception as error:
        trace["status"] = "execution_error"
        trace["observation"] = _error("tool_execution", str(error))
        return trace, []
    trace["status"] = "ok"
    return trace, media


def _prediction(item):
    return {
        "question_id": item["question_id"], "lesson_id": item.get("lesson_id"),
        "question": item["question"], "options": item["options"],
        "modality": "diagram" if item.get("image_resource_id") else "text",
        "image_resource_id": item.get("image_resource_id"), "expected_answer": item["answer_key"],
        "answer": None, "correct": False, "task_success": False,
        "final_error": None, "citations": [], "citation_valid_count": 0,
        "observed_resource_ids": [], "tool_rounds": 0, "tool_calls": [],
        "generations": [], "input_tokens": 0, "output_tokens": 0,
        "generation_seconds": 0.0, "elapsed_seconds": 0.0,
    }


def _record_answer(row, raw, *, agent):
    answer, citations, error = _final_answer(raw, row["options"], agent=agent)
    row["answer"] = answer
    row["citations"] = citations
    row["final_error"] = error
    row["correct"] = answer == row["expected_answer"]
    row["task_success"] = row["correct"] and error is None and all(
        call["status"] == "ok" for call in row["tool_calls"]
    )
    observed = set(row["observed_resource_ids"])
    row["citation_valid_count"] = sum(citation in observed for citation in citations)


def _rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator if denominator else None}


def summarize(rows):
    calls = [item for row in rows for item in row["tool_calls"]]
    statuses = Counter(call["status"] for call in calls)
    diagram = [row for row in rows if row["modality"] == "diagram"]
    text = [row for row in rows if row["modality"] == "text"]
    tool_episodes = [row for row in rows if row["tool_calls"]]
    cited = sum(len(row["citations"]) for row in rows)
    return {
        "sample_count": len(rows),
        "accuracy": _rate(sum(row["correct"] for row in rows), len(rows)),
        "diagram_accuracy": _rate(sum(row["correct"] for row in diagram), len(diagram)),
        "text_accuracy": _rate(sum(row["correct"] for row in text), len(text)),
        "task_success": _rate(sum(row["task_success"] for row in rows), len(rows)),
        "task_success_definition": "Correct option, valid final JSON schema, and every attempted tool call succeeded.",
        "final_schema_validity": _rate(sum(row["final_error"] is None for row in rows), len(rows)),
        "tool_usage": _rate(len(tool_episodes), len(rows)),
        "tool_execution_success": _rate(statuses["ok"], len(calls)),
        "tool_call_status_counts": dict(sorted(statuses.items())),
        "tool_call_name_counts": dict(sorted(Counter(call["name"] or "(unparsed)" for call in calls).items())),
        "gold_tool_choice_accuracy": {**_rate(0, 0), "reason": "No gold tool-choice labels."},
        "gold_tool_argument_accuracy": {**_rate(0, 0), "reason": "No gold tool-argument labels."},
        "semantic_evidence_accuracy": {**_rate(0, 0), "reason": "No gold evidence labels for QA."},
        "observed_resource_citation_validity": _rate(sum(row["citation_valid_count"] for row in rows), cited),
        "citation_validity_definition": "Cited IDs found in that episode's successful inspection observations.",
        "error_counts": dict(sorted(Counter(row["final_error"] for row in rows if row["final_error"]).items())),
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
        "generation_seconds": sum(row["generation_seconds"] for row in rows),
        "elapsed_seconds_sum": sum(row["elapsed_seconds"] for row in rows),
    }


class QwenGenerator:
    """Load a local immutable G0 snapshot and apply Qwen's multimodal chat protocol."""

    def __init__(self, model_path: Path, *, max_new_tokens=MAX_NEW_TOKENS):
        import torch
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("This baseline requires a CUDA GPU with bfloat16 support.")
        self.torch = torch
        self.device = torch.device("cuda:0")
        self.process_vision_info = process_vision_info
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map={"": self.device},
            local_files_only=True,
        ).eval().requires_grad_(False)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (tuple, list)) else [eos])

    def __call__(self, messages, *, tools=None):
        return self.batch([messages], tools=tools)[0]

    def batch(self, conversations, *, tools=None):
        started = time.perf_counter()
        rendered = self.processor.apply_chat_template(
            conversations, tokenize=False, add_generation_prompt=True, tools=tools,
        )
        images, video_inputs, video_kwargs = self.process_vision_info(
            conversations, image_patch_size=self.processor.image_processor.patch_size,
            return_video_kwargs=True, return_video_metadata=True,
        )
        if video_inputs:
            videos, metadata = (list(values) for values in zip(*video_inputs))
        else:
            videos, metadata = None, None
        inputs = self.processor(
            text=rendered, images=images, videos=videos, video_metadata=metadata,
            do_resize=False, padding=True, return_tensors="pt", **video_kwargs,
        ).to(self.device)
        input_lengths = inputs.attention_mask.sum(dim=-1).tolist()
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens,
                do_sample=False, temperature=None, top_p=None, top_k=None,
            )
        generated = generated[:, inputs.input_ids.shape[-1]:].tolist()
        self.torch.cuda.synchronize(self.device)
        elapsed = (time.perf_counter() - started) / len(conversations)
        cropped = []
        for ids in generated:
            length = next((pos + 1 for pos, token in enumerate(ids) if token in self.eos_ids), len(ids))
            cropped.append(ids[:length])
        decoded = self.processor.batch_decode(cropped, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return [
            Generation(text, input_tokens, len(tokens), elapsed)
            for text, input_tokens, tokens in zip(decoded, input_lengths, cropped, strict=True)
        ]

    def reset_peak_memory(self):
        self.torch.cuda.reset_peak_memory_stats(self.device)

    def gpu_metrics(self):
        return {
            "device": self.torch.cuda.get_device_name(self.device),
            "peak_allocated_bytes": self.torch.cuda.max_memory_allocated(self.device),
            "peak_reserved_bytes": self.torch.cuda.max_memory_reserved(self.device),
        }
