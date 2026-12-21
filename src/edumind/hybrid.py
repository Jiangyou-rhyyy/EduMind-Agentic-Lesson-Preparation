"""Split-scoped graph tools and reciprocal-rank fusion for the agent."""

from .phase2_agent import ToolSet, _validate_tool


def fuse(vectors, graph, limit):
    """RRF uses independent ranks instead of equating path distances with cosine scores."""
    merged = {}
    for source, hits in (("faiss", vectors), ("neo4j", graph)):
        for rank, hit in enumerate(hits, 1):
            key = hit["resource_id"]
            row = merged.setdefault(key, {"resource_id": key, "title": hit["title"], "modality": hit["modality"],
                                          "score": 0.0, "ranks": {}})
            if source not in row["ranks"]:
                row["score"] += 1 / (60 + rank)
                row["ranks"][source] = rank
    return sorted(merged.values(), key=lambda row: (-row["score"], row["resource_id"]))[:limit]


class HybridTools(ToolSet):
    def __init__(self, dataset, resources, retriever, graph, *, split, planning=False):
        super().__init__(dataset, resources, retriever, split=split)
        self.graph = graph
        self.allowed = graph.planning_ids(split) if planning else None
        if self.allowed is not None and any(resources[key]["split"] != split for key in self.allowed):
            raise ValueError("Graph planning resources disagree with the catalog")

    def _allowed(self, key, modality=None):
        resource = self.resources.get(key)
        return (resource is not None and resource["split"] == self.split
                and (self.allowed is None or key in self.allowed)
                and (modality is None or resource["modality"] == modality))

    def _related(self, points, modality, count, seeds=()):
        rows = self.graph.related(points, self.split, modality=modality, permitted=self.allowed, limit=count, seeds=seeds)
        return [row for row in rows if self._allowed(row["resource_id"], modality)]

    def search(self, query, modality, top_k):
        depth = max(10, 3 * top_k)
        hits = self.retriever.search(query, modality=modality, split=self.split,
                                     top_k=len(self.resources) if self.allowed is not None else depth)
        vectors = []
        for hit in hits:
            key = hit["resource_id"]
            if self._allowed(key, modality):
                vectors.append({**hit, "modality": self.resources[key]["modality"]})
            if len(vectors) == depth:
                break
        points = [match["knowledge_id"] for match in self.graph.lookup(query, self.split)]
        seeds = [hit["resource_id"] for hit in vectors[:3]]
        related = self._related(points, modality, depth, seeds)
        return fuse(vectors, related, top_k)

    def execute(self, name, arguments):
        if name == "search_resource":
            _validate_tool(name, arguments, self.specs)
            results = self.search(arguments["query"], arguments.get("modality"), arguments.get("top_k", 5))
            return {"ok": True, "results": results}, []
        if name == "inspect_resource" and not self._allowed(arguments.get("resource_id")):
            raise ValueError("Resource outside the current retrieval scope")
        observation, media = super().execute(name, arguments)
        if name == "inspect_resource" and self.allowed is not None:
            observation = {key: observation[key] for key in ("ok", "resource_id", "title", "modality", "text", "caption")}
            observation["text"] = observation["text"][:850]
        return observation, media
