"""Воспроизводимая диагностика FR-1/FR-2: python -m assistant.graphrag.audit_extraction.

Эталон используется только после извлечения, для оценки и разбора ошибок.
"""

import json
import logging
from dataclasses import asdict

from assistant.graphrag.extraction import extract_chunk
from assistant.graphrag.graph_builder import build_graph
from assistant.infra.chunking import load_chunks
from assistant.infra.config import Settings, make_llm
from assistant.infra.evaluation import evaluate_extraction


class AuditLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.rows = []

    def emit(self, record):
        self.rows.append({
            "message": record.getMessage(),
            "chunk_id": getattr(record, "chunk_id", None),
            "dropped_entities": getattr(record, "dropped_entities", 0),
            "dropped_relations": getattr(record, "dropped_relations", 0),
        })


def main():
    settings = Settings.from_env()
    llm = make_llm(settings)
    gold = json.loads((settings.data_dir / "gold_dev.json").read_text(encoding="utf-8"))
    chunks = [c for c in load_chunks(settings.data_dir / "corpus") if c.doc_id in gold]
    logger = logging.getLogger("assistant.graphrag.extraction")
    handler = AuditLog()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    results = []
    try:
        for i, chunk in enumerate(chunks, 1):
            results.append(extract_chunk(chunk, llm))
            print(f"{i}/{len(chunks)} {chunk.chunk_id}: {len(results[-1].relations)} relations", flush=True)
    finally:
        logger.removeHandler(handler)
    documents = []
    for doc_id, expected in gold.items():
        selected = [r for r in results if r.doc_id == doc_id]
        found = {(r.subject.node_id, r.type, r.object.node_id) for item in selected for r in item.relations}
        required = {tuple(r) for r in expected["relations"]}
        optional = {tuple(r) for r in expected["optional_relations"]}
        entities = {e.node_id for item in selected for e in item.entities}
        allowed_entities = set(expected["entities"]) | {e for s, _, o in optional for e in (s, o)}
        documents.append({
            "doc_id": doc_id, "missing_relations": sorted(required - found),
            "extra_relations": sorted(found - required - optional),
            "missing_entities": sorted(set(expected["entities"]) - entities),
            "extra_entities": sorted(entities - allowed_entities),
        })
    graph = build_graph(results)
    report = evaluate_extraction(gold, results)
    audit = {
        "model": llm.model, "metrics": report, "llm": llm.stats.as_dict(),
        "graph_scope": "16 gold documents only; not the full corpus index",
        "graph": {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
                  "conflicts": graph.graph["conflicts"]},
        "dropped_entities": sum(r["dropped_entities"] for r in handler.rows),
        "dropped_relations": sum(r["dropped_relations"] for r in handler.rows),
        "documents": documents, "results": [asdict(r) for r in results], "log": handler.rows,
    }
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    for filename, data in (("eval_extraction.json", report), ("extraction_audit.json", audit)):
        (settings.artifacts_dir / filename).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
