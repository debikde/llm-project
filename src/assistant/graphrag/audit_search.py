"""Проверки полного индекса и покрытия evidence без обращения к модели."""

import json
from collections import Counter

from assistant.graphrag.communities import detect_communities
from assistant.graphrag.search import local_search
from assistant.infra.config import Settings
from assistant.infra.indexing import load_kb
from assistant.infra.testing import FakeLLM


def main():
    settings = Settings.from_env()
    kb = load_kb(settings)
    members = [node for c in kb.communities for node in c.nodes]
    assert sorted(members) == sorted(kb.graph), "Community coverage is incomplete or duplicated"
    assert [c.nodes for c in detect_communities(kb.graph)] == [c.nodes for c in kb.communities]
    assert all(len(c.summary.split()) <= 150 for c in kb.communities)
    documents = {p.name for p in (settings.data_dir / "corpus").glob("*.md")}
    for _, _, attrs in kb.graph.edges(data=True):
        assert attrs["weight"] == len(set(attrs["sources"]))
        assert all(source.split("#", 1)[0] in documents for source in attrs["sources"])
    questions = [json.loads(line) for line in (settings.data_dir / "questions_dev.jsonl").read_text(
        encoding="utf-8"
    ).splitlines() if line.strip()]
    rows = []
    for q in questions:
        llm = FakeLLM(["В базе знаний не найдено."])
        answer = local_search(q["question"], kb, llm)
        missing_graph, missing_context = [], []
        for source, kind, target in q["evidence"]:
            if kb.graph.get_edge_data(source, target, {}).get("type") != kind:
                missing_graph.append([source, kind, target])
            fact = f"{source.split(':', 1)[1]} -{kind}-> {target.split(':', 1)[1]}"
            if not any(line.split('. ', 1)[-1] == fact for line in answer.facts):
                missing_context.append([source, kind, target])
        rows.append({"id": q["id"], "question": q["question"], "facts": answer.facts,
                     "sources": answer.sources, "context_chars": len("\n".join(answer.facts)),
                     "llm_called": bool(llm.requests), "missing_graph": missing_graph,
                     "missing_context": missing_context})
    failures = Counter()
    for source, _target, attrs in kb.graph.edges(data=True):
        if attrs["type"] == "FAILED":
            failures[source] += attrs["weight"]
    report = {"checks_passed": True, "nodes": len(kb.graph), "edges": kb.graph.number_of_edges(),
              "communities": [{"id": c.community_id, "nodes": len(c.nodes),
                               "words": len(c.summary.split())} for c in kb.communities],
              "failures_by_model": dict(sorted(failures.items())), "questions": rows}
    (settings.artifacts_dir / "search_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Index checks passed; evidence diagnostics for {len(rows)} questions saved.")


if __name__ == "__main__":
    main()
