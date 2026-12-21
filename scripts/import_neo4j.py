"""Import the frozen corpus into an empty EduMind namespace or verify an identical import."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edumind.graph_store import connect
from edumind.planning import audit_seed


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def snapshot(dataset, dependencies, catalog):
    nodes, links = {}, {}

    def node(kind, identifier, scope="", **fields):
        uid = f"{kind}:{scope}:{identifier}"
        props = {"uid": uid, "id": identifier, **fields}
        if nodes.setdefault(uid, (kind, props)) != (kind, props):
            raise ValueError(f"Conflicting node {uid}")
        return uid

    def link(start, kind, end, **properties):
        key = (start, kind, end)
        if links.setdefault(key, properties) != properties:
            raise ValueError(f"Conflicting relationship {key}")

    resources = {}
    for row in read_rows(catalog):
        key = row["resource_id"]
        if key in resources:
            raise ValueError(f"Duplicate resource {key}")
        resources[key] = row
    if not resources:
        raise ValueError("Empty resources")
    overlay = defaultdict(set)
    for row in read_rows(dataset / "retrieval_knowledge.jsonl"):
        if row["resource_id"] not in resources:
            raise ValueError("Unknown retrieval resource")
        overlay[row["resource_id"]].update(row["knowledge_ids"])
    graph = json.loads(dependencies.read_bytes())
    audited = audit_seed(json.loads(Path("configs/knowledge_dependency_seed.json").read_bytes()), resources)
    if graph["nodes"] != audited["nodes"] or graph["groups"] != audited["groups"]:
        raise ValueError("Planning dependencies disagree with the audited textbook references")

    taxonomy = json.loads((dataset / "taxonomy.json").read_bytes())
    remaining = {(subject, chapter, section, point)
                 for subject, chapters in taxonomy.items() for chapter, sections in chapters.items()
                 for section, ids in sections.items() for point in ids}
    lesson_names = {r["parent_resource_id"]: r["metadata"]["lesson"] for r in resources.values()
                    if r["metadata"].get("lesson")}
    for key, row in resources.items():
        split, chapter = row["split"], row["chapter_id"]
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unexpected split for {key}")
        for relpath in [row.get("file_path"), *row["metadata"].get("frame_paths", [])]:
            if relpath:
                path = (dataset / relpath).resolve()
                if not path.is_relative_to(dataset.resolve()) or not path.is_file():
                    raise ValueError(f"Missing or external media for {key}")
        subject = node("Subject", row["subject"])
        ch = node("Chapter", chapter)
        lesson = node("Lesson", row["parent_resource_id"], split=split,
                      name=lesson_names.get(row["parent_resource_id"], row["parent_resource_id"]))
        section = node("Section", row["section_id"], lesson, split=split)
        resource = node("Resource", key, modality=row["modality"], split=split,
                        title=row["metadata"].get("title") or row.get("caption") or key)
        link(subject, "HAS_CHAPTER", ch)
        link(ch, "HAS_LESSON", lesson)
        link(lesson, "HAS_SECTION", section)
        link(section, "HAS_RESOURCE", resource)
        original = set(row["knowledge_ids"])
        for knowledge in original | overlay[key]:
            if not knowledge.startswith(chapter + "/"):
                raise ValueError(f"Chapter mismatch for {key}: {knowledge}")
            info = graph["nodes"].get(knowledge, {})
            name = info.get("title") if info.get("split") == split else None
            point = node("KnowledgePoint", knowledge, split, split=split,
                         name=name or knowledge.split("/", 1)[1].replace("_", " "))
            link(section, "HAS_POINT", point)
            if knowledge in original:
                link(point, "COVERS", resource)
                remaining.discard((row["subject"], chapter, row["section_id"], knowledge))
            if knowledge in overlay[key]:
                link(point, "RETRIEVAL_TAG", resource)
    if remaining:
        raise ValueError(f"Unresolved taxonomy entries: {len(remaining)}")

    def point_uid(key, split):
        uid = f"KnowledgePoint:{split}:{key}"
        if uid not in nodes:
            raise ValueError(f"Unknown point {key} in {split}")
        return uid

    def resource_uid(key, split):
        if resources[key]["split"] != split:
            raise ValueError(f"Cross-split resource {key}")
        return f"Resource::{key}"

    for knowledge, info in graph["nodes"].items():
        split = info["split"]
        point = point_uid(knowledge, split)
        link(point, "TEXTBOOK", resource_uid(info["resource_id"], split))
        if info.get("visual_aid_id"):
            link(point, "VISUAL_AID", resource_uid(info["visual_aid_id"], split))
    for group in graph["groups"].values():
        split = group["split"]
        for edge in group["edges"]:
            before, after = point_uid(edge["before"], split), point_uid(edge["after"], split)
            support = resource_uid(edge["support_resource_id"], split)
            link(before, "PREREQUISITE_OF", after, reason=edge["reason"], anchor=edge["anchor"],
                 support_resource_id=edge["support_resource_id"])
            link(after, "SUPPORTED_BY", support)
    return nodes, links


def verify(tx, nodes, links):
    records = list(tx.run("MATCH (n:EduMind) RETURN labels(n) AS labels, properties(n) AS props"))
    if len(records) != len(nodes):
        raise ValueError(f"Node count mismatch: {len(records)} vs {len(nodes)}")
    for record in records:
        props = record["props"]
        kind, expected = nodes[props["uid"]]
        if set(record["labels"]) != {"EduMind", kind} or props != expected:
            raise ValueError(f"Node mismatch: {props['uid']}")
    unmatched = dict(links)
    for row in tx.run("""
        MATCH (a:EduMind)-[r]->(b:EduMind)
        RETURN a.uid AS a, type(r) AS kind, b.uid AS b, properties(r) AS props
    """):
        key = (row["a"], row["kind"], row["b"])
        if unmatched.pop(key, None) != row["props"]:
            raise ValueError(f"Unexpected or duplicate edge {key}")
    if unmatched:
        raise ValueError(f"Missing edges: {len(unmatched)}")


def import_snapshot(tx, nodes, links, fingerprints):
    # Lock one catalog record, then commit all nodes and edges only after full comparison.
    record = tx.run("""
        MERGE (c:EduMindCatalog {id:'v03-closeout'})
        SET c.locked=true
        RETURN c.resources AS previous
    """).single(strict=True)
    if not record["previous"]:
        by_kind = defaultdict(list)
        for kind, props in nodes.values():
            by_kind[kind].append(props)
        for kind, rows in by_kind.items():
            tx.run(f"UNWIND $rows AS row CREATE (n:EduMind:{kind}) SET n = row", rows=rows).consume()
        grouped = defaultdict(list)
        for (start, kind, end), props in links.items():
            grouped[kind].append({"start": start, "end": end, "props": props})
        for kind, rows in grouped.items():
            # All labels and relation types are constants from snapshot(), never input strings.
            tx.run(f"""
                UNWIND $rows AS row
                MATCH (a:EduMind {{uid:row.start}}), (b:EduMind {{uid:row.end}})
                CREATE (a)-[r:{kind}]->(b) SET r = row.props
            """, rows=rows).consume()
    verify(tx, nodes, links)
    tx.run("MATCH (c:EduMindCatalog {id:'v03-closeout'}) SET c += $values REMOVE c.locked",
           values=fingerprints).consume()
    return "verified" if record["previous"] else "imported"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, help="Path to frozen E1 resources.jsonl if archived separately")
    parser.add_argument("--dependencies", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    paths = {"resources": args.catalog or dataset / "resources.jsonl", "taxonomy": dataset / "taxonomy.json",
             "overlay": dataset / "retrieval_knowledge.jsonl", "dependencies": args.dependencies}
    fingerprints = {key: digest(path) for key, path in paths.items()}
    expected = json.loads(Path("configs/phase2_baseline.json").read_bytes())["expected_resources_sha256"]
    if fingerprints["resources"] != expected:
        raise ValueError("The catalog does not match frozen E1")
    nodes, links = snapshot(dataset, args.dependencies, paths["resources"])
    if fingerprints != {key: digest(path) for key, path in paths.items()}:
        raise RuntimeError("Inputs changed during migration")
    with connect() as store, store.driver.session(database=store.database) as session:
        if args.verify_only:
            store.check_catalog(expected)
            session.execute_read(verify, nodes, links)
            status = "verified"
        else:
            for label, prop in (("EduMind", "uid"), ("EduMindCatalog", "id")):
                session.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE").consume()
            status = session.execute_write(import_snapshot, nodes, links, fingerprints)
    print(json.dumps({"status": status, "nodes": Counter(kind for kind, _ in nodes.values()),
                      "edges": Counter(kind for _, kind, _ in links), "sha256": fingerprints}, indent=2))


if __name__ == "__main__":
    main()
