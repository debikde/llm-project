"""Пограничные случаи сообществ и поиска без реальной модели."""

import networkx as nx

from assistant.graphrag.communities import detect_communities, summarize_community
from assistant.graphrag.search import global_search, local_search
from assistant.infra.schemas import Community, KnowledgeBase
from assistant.infra.testing import FakeLLM


def knowledge(edges):
    graph = nx.DiGraph()
    for s, kind, t in edges:
        for n in (s, t):
            typ, name = n.split(":", 1)
            graph.add_node(n, type=typ, name=name, sources=[])
        graph.add_edge(s, t, type=kind, weight=1, sources=[f"{kind}.md#0"])
    return KnowledgeBase(graph, [], {})


def test_empty_and_isolated_communities():
    assert detect_communities(nx.DiGraph()) == []
    graph = nx.DiGraph()
    graph.add_nodes_from(["b", "a"])
    assert [c.nodes for c in detect_communities(graph)] == [["a"], ["b"]]


def test_partition_independent_of_insertion_order():
    edges = [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e")]
    first, second = nx.DiGraph(edges), nx.DiGraph(reversed(edges))
    assert detect_communities(first) == detect_communities(second)


def test_replacements_follow_beyond_three_hops_and_cycles_terminate():
    kb = knowledge([
        ("Model:AR-210", "HAS_PART", "Part:P-1000"),
        ("Part:P-1000", "IS_A", "Component:реле"),
        ("ErrorCode:E-17", "INDICATES", "Component:реле"),
        ("Part:P-1000", "REPLACED_BY", "Part:P-1000B"),
        ("Part:P-1000B", "REPLACED_BY", "Part:P-1000C"),
        ("Part:P-1000C", "REPLACED_BY", "Part:P-1000"),
    ])
    answer = local_search("E-17 AR-210", kb, FakeLLM(["В базе знаний не найдено."]))
    assert answer.refused and any("P-1000C" in fact for fact in answer.facts)
    assert len(answer.facts) == 6


def test_local_sources_only_from_selected_edges_and_no_invented_codes():
    kb = knowledge([("Part:P-1000", "REPLACED_BY", "Part:P-1000B")])
    answer = local_search("Чем заменена P-1000?", kb, FakeLLM(["Закажите P-9999."]))
    assert answer.refused and answer.sources == ["REPLACED_BY.md"]
    assert "P-9999" not in answer.text


def test_terminal_replacement_supplier_is_in_local_context():
    kb = knowledge([
        ("Model:GS-520", "HAS_PART", "Part:P-3126"),
        ("Part:P-3126", "IS_A", "Component:реле давления"),
        ("Part:P-3126", "REPLACED_BY", "Part:P-3126B"),
        ("Part:P-3126B", "SUPPLIED_BY", "Supplier:АвтоматикаСевер"),
    ])
    kb.vocabulary = {"Component": ["реле давления"]}
    answer = local_search("Кто поставляет реле давления для GS-520?", kb,
                          FakeLLM(["АвтоматикаСевер."]))
    assert any("P-3126B -SUPPLIED_BY-> АвтоматикаСевер" in fact for fact in answer.facts)


def test_installed_models_use_direct_has_part_edges():
    kb = knowledge([
        ("Model:AR-210", "HAS_PART", "Part:P-1046"),
        ("Model:AR-220", "HAS_PART", "Part:P-1046"),
        ("Part:P-1046", "REPLACED_BY", "Part:P-1046B"),
    ])
    answer = local_search("В каких моделях установлена P-1046?", kb,
                          FakeLLM(["В базе знаний не найдено."]))
    assert answer.text == "Деталь P-1046 установлена в моделях AR-210, AR-220."


def test_global_rejects_invalid_score_types_and_out_of_range():
    kb = KnowledgeBase(nx.DiGraph(), [Community(0, [], "нет данных")], {})
    for bad in ('true', '"5"', '11', '-1'):
        llm = FakeLLM(['{"answer":"нет","score":' + bad + '}'])
        assert global_search("Обзор", kb, llm).refused
        assert len(llm.requests) == 1


def test_summary_counts_boundary_failures_once():
    kb = knowledge([
        ("Model:AR-210", "BELONGS_TO", "ProductLine:Арктика"),
        ("Model:AR-210", "FAILED", "Component:реле"),
    ])
    kb.graph.edges["Model:AR-210", "Component:реле"]["weight"] = 37
    llm = FakeLLM(["Арктика: реле — 37 отказов."])
    summarize_community(Community(0, ["Component:реле"]), kb.graph, llm)
    prompt = llm.requests[0]["messages"][1]["content"]
    assert "Арктика: реле — 37 отказов" in prompt


def test_summary_scopes_replaced_manual_part_to_product_line():
    kb = knowledge([
        ("Model:BZ-110", "BELONGS_TO", "ProductLine:Бриз"),
        ("Model:BZ-110", "HAS_PART", "Part:P-2054"),
        ("Part:P-2054", "REPLACED_BY", "Part:P-2054B"),
    ])
    kb.graph.edges["Model:BZ-110", "Part:P-2054"]["sources"] = ["manual_BZ-110.md#0"]
    summary = summarize_community(Community(0, ["Part:P-2054"]), kb.graph, FakeLLM(["Замена."]))
    assert "Снятые с производства детали из руководств: Бриз / P-2054." in summary


def test_context_limit_and_sources_correspond_to_retained_facts():
    kb = knowledge([("Model:AR-210", "HAS_PART", f"Part:P-{i:04d}") for i in range(1000, 1500)])
    llm = FakeLLM(["В базе знаний не найдено."])
    answer = local_search("AR-210", kb, llm)
    assert 0 < len("\n".join(answer.facts)) <= 8000
    assert len(answer.facts) < 500
