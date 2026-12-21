"""Score frozen QA probes after the shared Agent Harness has produced an answer."""

from edumind.phase2_agent import _rate, summarize


def score_probe(item, row):
    task = item["task"]
    row.update(task=task, modality=item.get("modality", row["modality"]))
    evidence = set(item.get("gold_ids", ()))
    if evidence:
        observed = set(row["observed_resource_ids"])
        cited = row["citations"]
        supported = evidence & observed
        hits = sum(citation in supported for citation in set(cited))
        row.update(gold_evidence_ids=sorted(evidence), gold_citations=hits,
                   semantic_evidence_correct=bool(cited) and hits == len(cited), evidence_hit=bool(hits))
        row["task_success"] &= row["semantic_evidence_correct"]
    return row


def probe_metrics(rows):
    summary = summarize(rows)
    summary["task_success_definition"] += " Where evidence labels exist, cited evidence must also match."
    for key in ("gold_tool_choice_accuracy", "gold_tool_argument_accuracy"):
        summary[key]["reason"] = "Research automatically selects tools. Historical model tool labels are inapplicable."
    applicable = [row["semantic_evidence_correct"] for row in rows if "semantic_evidence_correct" in row]
    summary["semantic_evidence_accuracy"] = _rate(sum(applicable), len(applicable))
    evidence_rows = [row for row in rows if "gold_evidence_ids" in row]
    hits = sum(row["gold_citations"] for row in evidence_rows)
    total = sum(len(row["citations"]) for row in evidence_rows)
    summary["evidence_precision"] = _rate(hits, total)
    summary["evidence_recall"] = _rate(hits, sum(len(row["gold_evidence_ids"]) for row in evidence_rows))
    summary["evidence_episode_coverage"] = _rate(sum(row["evidence_hit"] for row in evidence_rows), len(evidence_rows))
    summary["unsupported_citation_rate"] = _rate(total - hits, total)
    return summary
