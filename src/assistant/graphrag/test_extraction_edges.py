"""Дополнительные проверки пограничных случаев FR-1/FR-2."""

import json

from assistant.graphrag.extraction import extract_chunk
from assistant.graphrag.graph_builder import build_graph
from assistant.infra.schemas import Chunk, Entity, ExtractionResult, Relation
from assistant.infra.testing import FakeLLM


def test_retry_changes_request_and_preserves_valid_empty_result():
    llm = FakeLLM(['{"entities": [], "relations": 1}', '{"entities": [], "relations": []}'])
    result = extract_chunk(Chunk("plan#0", "plan", "Плановая чистка, без кода ошибки."), llm)
    assert not result.entities and not result.relations
    assert llm.requests[0]["messages"] != llm.requests[1]["messages"]


def test_relation_only_endpoints_are_normalized_and_schema_checked():
    data = {"entities": [], "relations": [
        {"subject_type": "Part", "subject": "p 1234", "type": "REPLACED_BY",
         "object_type": "Part", "object": "P1234B"},
        {"subject_type": "Model", "subject": "AR-210", "type": "REPLACED_BY",
         "object_type": "Part", "object": "P1234B"},
    ]}
    result = extract_chunk(
        Chunk("a#0", "a", "AR-210: P-1234 заменена на P-1234B."), FakeLLM([json.dumps(data)])
    )
    assert {e.node_id for e in result.entities} == {"Part:P-1234", "Part:P-1234B"}
    assert len(result.relations) == 1 and result.dropped == 1


def test_repeat_of_same_chunk_does_not_increase_weight():
    old, new = Entity("Part", "P-1234"), Entity("Part", "P-1234B")
    result = ExtractionResult("a#0", "a", [], [Relation(old, "REPLACED_BY", new)])
    graph = build_graph([result, result])
    assert graph.edges[old.node_id, new.node_id]["weight"] == 1
    assert graph.nodes[old.node_id]["sources"] == ["a#0"]


def test_empty_graph_and_isolated_entity():
    assert build_graph([]).graph["conflicts"] == 0
    entity = Entity("Part", "P-1234")
    graph = build_graph([ExtractionResult("a#0", "a", [entity])])
    assert list(graph) == [entity.node_id] and graph.number_of_edges() == 0


def test_conflicts_are_counted_once_independent_of_input_order():
    a, b, c = (Entity("Part", name) for name in ("P-1234", "P-1234B", "P-1234C"))
    items = [ExtractionResult("a#0", "a", [], [
        Relation(a, "REPLACED_BY", b), Relation(b, "REPLACED_BY", a),
        Relation(b, "REPLACED_BY", c), Relation(c, "REPLACED_BY", b),
    ])]
    graph = build_graph(items)
    assert graph.graph["conflicts"] == 2 and graph.number_of_edges() == 0


def test_explicit_manual_rows_survive_model_omission():
    chunk = Chunk("manual_GS-520.md#1", "manual_GS-520.md",
                  "# Чиллер GS-520\n\n## Состав узлов\n"
                  "- реле давления – деталь P-3126, поставщик «ХолодКомплект»\n"
                  "- циркуляционный насос – деталь P-3162, поставщик «ГидроТех»\n"
                  "## Коды ошибок\n")
    result = extract_chunk(chunk, FakeLLM(['{"entities": [], "relations": []}']))
    triples = {(r.subject.node_id, r.type, r.object.node_id) for r in result.relations}
    assert ("Model:GS-520", "HAS_PART", "Part:P-3126") in triples
    assert ("Model:GS-520", "HAS_PART", "Part:P-3162") in triples
    assert ("Part:P-3162", "IS_A", "Component:циркуляционный насос") in triples
    assert ("Part:P-3126", "SUPPLIED_BY", "Supplier:ХолодКомплект") in triples


def test_explicit_bulletin_supplier_survives_model_omission():
    chunk = Chunk("bulletin_x.md#0", "bulletin_x.md",
                  "Деталь P-1118 заменена на P-1118B.\n"
                  "Поставщик детали P-1118B – «ТермоПрибор».")
    data = {"entities": [], "relations": [{"subject_type": "Part", "subject": "P-1118",
            "type": "REPLACED_BY", "object_type": "Part", "object": "P-1118B"}]}
    result = extract_chunk(chunk, FakeLLM([json.dumps(data)]))
    triples = {(r.subject.node_id, r.type, r.object.node_id) for r in result.relations}
    assert ("Part:P-1118B", "SUPPLIED_BY", "Supplier:ТермоПрибор") in triples


def test_explicit_report_failure_survives_model_omission():
    chunk = Chunk("report_R-2025-003.md#0", "report_R-2025-003.md",
                  "Оборудование: витрина АR-320. На панели горел код Е-17.\n"
                  "Диагностика показала отказ узла: пусковое реле. Узел заменён.")
    result = extract_chunk(chunk, FakeLLM(['{"entities": [], "relations": []}']))
    triples = {(r.subject.node_id, r.type, r.object.node_id) for r in result.relations}
    assert ("Model:AR-320", "FAILED", "Component:пусковое реле") in triples
