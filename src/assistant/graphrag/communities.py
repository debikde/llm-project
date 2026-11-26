"""Сообщества графа и их сводки. Требование FR-3."""

from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    if not graph:
        return []
    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph))
    for source, target, attrs in sorted(graph.edges(data=True)):
        weight = attrs.get("weight", 1)
        previous = undirected.get_edge_data(source, target, {}).get("weight", 0)
        undirected.add_edge(source, target, weight=previous + weight)
    isolated = list(nx.isolates(undirected))
    connected = undirected.subgraph(sorted(set(undirected) - set(isolated))).copy()
    groups = nx.community.louvain_communities(connected, weight="weight", seed=7) if connected else []
    groups.extend({node} for node in isolated)
    return [Community(i, members) for i, members in enumerate(sorted(sorted(group) for group in groups))]


def community_edges(community: Community, graph: nx.DiGraph) -> list[tuple[str, str]]:
    """Включает граничные связи: разбиение не должно терять факты и их источники."""
    members = set(community.nodes)
    return sorted((s, t) for s, t in graph.edges if s in members or t in members)


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    members = set(community.nodes)
    failures = Counter()
    model_failures = Counter()
    for model, component, attrs in graph.edges(data=True):
        if attrs["type"] == "FAILED" and model in members:
            model_failures[model] += attrs["weight"]
        # Каждый отказ принадлежит ровно одному сообществу — сообществу узла Component.
        if attrs["type"] != "FAILED" or component not in members:
            continue
        lines = [t for _, t, a in graph.out_edges(model, data=True) if a["type"] == "BELONGS_TO"]
        for line in lines or ["ProductLine:неизвестна"]:
            failures[(line.split(":", 1)[1], component.split(":", 1)[1])] += attrs["weight"]
    counts = "\n".join(
        f"{line}: {component} — {count} отказов" for (line, component), count in sorted(failures.items())
    )
    model_counts = "\n".join(f"{model}: {count} отказов" for model, count in sorted(model_failures.items()))
    obsolete = set()
    for old, _, attrs in graph.edges(data=True):
        if attrs["type"] != "REPLACED_BY" or old not in members:
            continue
        for model, _, part_attrs in graph.in_edges(old, data=True):
            if part_attrs["type"] != "HAS_PART" or not any(
                source.startswith("manual_") for source in part_attrs.get("sources", [])
            ):
                continue
            for _, line, line_attrs in graph.out_edges(model, data=True):
                if line_attrs["type"] == "BELONGS_TO":
                    obsolete.add((line.split(":", 1)[1], old.split(":", 1)[1]))
    count_words = []
    if failures:
        count_words.extend(("Отказы по линейкам:", "; ".join(
            f"{line} / {component}: {count}" for (line, component), count in sorted(failures.items())) + "."))
    if model_failures:
        count_words.extend(("Отказы по моделям:", "; ".join(
            f"{model.split(':', 1)[1]}: {count}" for model, count in sorted(model_failures.items())) + "."))
    if obsolete:
        count_words.extend(("Снятые с производства детали из руководств:", "; ".join(
            f"{line} / {part}" for line, part in sorted(obsolete)) + "."))
    facts = []
    for source, target in community_edges(community, graph):
        attrs = graph.edges[source, target]
        facts.append(f"{source} -{attrs['type']}-> {target} (вес {attrs['weight']})")
    fact_text = "\n".join(facts)
    response = llm.chat([
        {"role": "system", "content":
         "Напиши сводку сообщества графа сервисной службы, максимум 150 слов. "
         "Только факты из входа. Статистику отказов код добавит к твоему тексту отдельно: "
         "не повторяй и не пересчитывай числа. Это частичные итоги, не вывод по всему корпусу. "
         "Веса других связей не являются числом отказов. Также назови цепочки замен, поставщиков "
         "и регламенты, если они есть. Не выдумывай цены и остатки."},
        {"role": "user", "content":
         f"Узлы: {', '.join(sorted(members))}\nПодсчитанные отказы:\n{counts or 'Нет фактов FAILED.'}"
         f"\nИтоги по моделям (не складывать с итогами по узлам):\n{model_counts}"
         f"\nФакты (включая связи с соседними сообществами):\n{fact_text}"},
    ])
    prefix = " ".join(count_words)
    remaining = max(0, 150 - len(prefix.split()))
    return " ".join([prefix, " ".join(response.content.split()[:remaining])]).strip()
