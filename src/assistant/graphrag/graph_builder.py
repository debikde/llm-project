"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    graph = nx.DiGraph(conflicts=0)

    def add_entity(entity, source):
        if entity.node_id not in graph:
            graph.add_node(entity.node_id, type=entity.type, name=entity.name, sources=set())
        graph.nodes[entity.node_id]["sources"].add(source)

    for result in results:
        for entity in result.entities:
            add_entity(entity, result.chunk_id)
        for relation in result.relations:
            if not relation.matches_schema():
                continue
            add_entity(relation.subject, result.chunk_id)
            add_entity(relation.object, result.chunk_id)
            start, end = relation.subject.node_id, relation.object.node_id
            if not graph.has_edge(start, end):
                graph.add_edge(start, end, type=relation.type, weight=0, sources=set())
            graph.edges[start, end]["sources"].add(result.chunk_id)

    for _, attrs in graph.nodes(data=True):
        attrs["sources"] = sorted(attrs["sources"])
    for _, _, attrs in graph.edges(data=True):
        attrs["sources"] = sorted(attrs["sources"])
        attrs["weight"] = len(attrs["sources"])

    checked = set()
    for start, end, attrs in list(graph.edges(data=True)):
        pair = frozenset((start, end))
        if start == end or pair in checked or attrs["type"] != "REPLACED_BY":
            continue
        checked.add(pair)
        reverse = graph.get_edge_data(end, start)
        if reverse is None or reverse["type"] != "REPLACED_BY":
            continue
        graph.graph["conflicts"] += 1
        if attrs["weight"] <= reverse["weight"]:
            graph.remove_edge(start, end)
        if reverse["weight"] <= attrs["weight"]:
            graph.remove_edge(end, start)
    return graph
