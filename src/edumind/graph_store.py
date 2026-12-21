"""Read-only Cypher queries for the EduMind corpus. Keep credentials outside the model context."""

from contextlib import contextmanager
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase


@contextmanager
def connect():
    load_dotenv(Path(".env"))
    auth = (os.getenv("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"])
    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth, connection_timeout=8) as driver:
        driver.verify_connectivity()
        yield GraphStore(driver, os.getenv("NEO4J_DATABASE", "neo4j"))


class GraphStore:
    def __init__(self, driver, database):
        self.driver = driver
        self.database = database

    def read(self, cypher, **params):
        records, _, _ = self.driver.execute_query(cypher, parameters_=params, database_=self.database, routing_="r")
        return [record.data() for record in records]

    def check_catalog(self, digest):
        rows = self.read("MATCH (g:EduMindCatalog {id:'v03-closeout'}) RETURN g.resources AS digest")
        if rows != [{"digest": digest}]:
            raise ValueError("Missing or mismatched Neo4j catalog. Run scripts/import_neo4j.py.")

    def planning_ids(self, split):
        rows = self.read("""
            MATCH (:EduMind:KnowledgePoint {split:$split})-[:TEXTBOOK|VISUAL_AID|SUPPORTED_BY]->
                  (r:EduMind:Resource {split:$split})
            RETURN DISTINCT r.id AS id
        """, split=split)
        if not rows:
            raise ValueError(f"Empty planning graph for {split}")
        return {row["id"] for row in rows}

    def lookup(self, query, split, limit=5):
        return self.read("""
            MATCH (p:EduMind:KnowledgePoint {split:$split})
            WHERE p.id = $query OR toLower(p.name) CONTAINS toLower($query)
               OR toLower($query) CONTAINS toLower(p.name)
            WITH p ORDER BY p.id = $query DESC, size(p.name) DESC, p.id LIMIT $limit
            MATCH (c:EduMind:Chapter)-[:HAS_LESSON]->(l:EduMind:Lesson {split:$split})
                  -[:HAS_SECTION]->(s:EduMind:Section)-[:HAS_POINT]->(p)
            RETURN p.id AS knowledge_id, p.name AS name, c.id AS chapter,
                   l.id AS lesson, s.id AS section
            ORDER BY knowledge_id, lesson, section LIMIT $limit
        """, query=query, split=split, limit=limit)

    def prerequisites(self, knowledge_id, split):
        return self.read("""
            MATCH path=(pre:EduMind:KnowledgePoint {split:$split})-[:PREREQUISITE_OF*1..]->
                       (target:EduMind:KnowledgePoint {id:$id,split:$split})
            WHERE all(n IN nodes(path) WHERE n:EduMind AND n.split=$split)
            WITH pre, min(length(path)) AS depth
            RETURN pre.id AS knowledge_id, pre.name AS name, depth
            ORDER BY depth DESC, knowledge_id
        """, id=knowledge_id, split=split)

    def related(self, point_ids, split, *, modality=None, permitted=None, limit=10, seeds=()):
        return self.read("""
            MATCH (root:EduMind:KnowledgePoint {split:$split})
            WHERE root.id IN $points OR EXISTS {
                MATCH (root)-[:COVERS|RETRIEVAL_TAG|VISUAL_AID]->(seed:EduMind:Resource {split:$split})
                WHERE seed.id IN $seeds
            }
            MATCH path=(p:EduMind:KnowledgePoint {split:$split})-[:PREREQUISITE_OF*0..2]->(root)
            WHERE all(n IN nodes(path) WHERE n:EduMind AND n.split=$split)
            MATCH (p)-[link:COVERS|RETRIEVAL_TAG|VISUAL_AID|TEXTBOOK|SUPPORTED_BY]->(r:EduMind:Resource {split:$split})
            WHERE ($modality IS NULL OR r.modality=$modality) AND ($allowed IS NULL OR r.id IN $allowed)
            WITH r, min(CASE WHEN root.id IN $points THEN 0 ELSE 10 END +
                        length(path)*2 + CASE WHEN type(link)='TEXTBOOK' THEN 0 ELSE 1 END) AS priority
            RETURN r.id AS resource_id, r.title AS title, r.modality AS modality, priority
            ORDER BY priority, resource_id LIMIT $limit
        """, points=list(point_ids), split=split, seeds=list(seeds), modality=modality,
                         allowed=sorted(permitted) if permitted is not None else None, limit=limit)
