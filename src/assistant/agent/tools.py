
"""Инструменты агента: поиск в графе и работа с ERP (FR-6)."""

import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
PART_PATTERN = re.compile(r"P-\d{4}[A-Z]?")
MODEL_PATTERN = re.compile(r"[A-Z]{2}-\d{3}")


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """Формат описания функции, который понимает LLMClient."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


PART = {"type": "string", "description": "Код детали, например P-1042B"}
WAREHOUSE = {"type": "string", "enum": WAREHOUSES}
QUESTION = {"type": "string", "description": "Вопрос для поиска по документам"}

TOOL_SCHEMAS: list[dict] = [
    _schema(
        "search_knowledge",
        "Поиск конкретных фактов и цепочек связей в графе знаний.",
        {"question": QUESTION},
        ["question"],
    ),
    _schema(
        "summarize_topic",
        "Обзорный поиск по сообществам графа знаний.",
        {"question": QUESTION},
        ["question"],
    ),
    _schema(
        "check_stock",
        "Проверить остаток детали на определённом складе ERP.",
        {"part_id": PART, "warehouse": WAREHOUSE},
        ["part_id", "warehouse"],
    ),
    _schema(
        "get_price",
        "Получить актуальную цену детали в рублях из ERP.",
        {"part_id": PART},
        ["part_id"],
    ),
    _schema(
        "create_service_order",
        "Создать заказ в ERP. Вызывать только после подтверждения пользователя.",
        {
            "part_id": PART,
            "warehouse": WAREHOUSE,
            "qty": {"type": "integer", "minimum": 1},
            "model": {"type": "string", "description": "Код модели, например AR-210"},
        },
        ["part_id", "warehouse", "qty", "model"],
    ),
]


def _error_for_erp(exc: ErpNotFound | ErpRejected) -> dict:
    """Отличаем отсутствие записи от отказа ERP."""
    if isinstance(exc, ErpNotFound):
        return {"error": f"Данных нет в ERP: {exc}"}
    return {"error": f"ERP отклонила запрос: {exc}"}


def _invalid_keys(args: dict, allowed: set[str]) -> dict | None:
    extra = set(args) - allowed
    if extra:
        return {"error": f"Неизвестные аргументы: {', '.join(sorted(extra))}"}
    return None


def _valid_part(value: object) -> bool:
    return isinstance(value, str) and PART_PATTERN.fullmatch(value) is not None


def _valid_warehouse(value: object) -> bool:
    return isinstance(value, str) and value in WAREHOUSES


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Собрать пять вызываемых инструментов для агента."""

    def search_knowledge(**args) -> dict:
        invalid = _invalid_keys(args, {"question"})
        if invalid:
            return invalid
        question = args.get("question")
        if not isinstance(question, str) or not question.strip():
            return {"error": "Параметр question должен быть непустой строкой"}
        answer = local_search(question, kb, llm)
        return {
            "answer": answer.text,
            "facts": answer.facts,
            "sources": answer.sources,
            "refused": answer.refused,
        }

    def summarize_topic(**args) -> dict:
        invalid = _invalid_keys(args, {"question"})
        if invalid:
            return invalid
        question = args.get("question")
        if not isinstance(question, str) or not question.strip():
            return {"error": "Параметр question должен быть непустой строкой"}
        answer = global_search(question, kb, llm)
        return {
            "answer": answer.text,
            "sources": answer.sources,
            "refused": answer.refused,
        }

    def check_stock(**args) -> dict:
        invalid = _invalid_keys(args, {"part_id", "warehouse"})
        if invalid:
            return invalid
        part_id, warehouse = args.get("part_id"), args.get("warehouse")
        if not _valid_part(part_id):
            return {"error": "Некорректный номер детали: ожидается P-1042 или P-1042B"}
        if not _valid_warehouse(warehouse):
            return {"error": "Склад должен быть одним из четырёх разрешённых"}
        try:
            return erp.get_stock(part_id, warehouse)
        except (ErpNotFound, ErpRejected) as exc:
            return _error_for_erp(exc)

    def get_price(**args) -> dict:
        invalid = _invalid_keys(args, {"part_id"})
        if invalid:
            return invalid
        part_id = args.get("part_id")
        if not _valid_part(part_id):
            return {"error": "Некорректный номер детали: ожидается P-1042 или P-1042B"}
        try:
            return erp.get_price(part_id)
        except (ErpNotFound, ErpRejected) as exc:
            return _error_for_erp(exc)

    def create_service_order(**args) -> dict:
        invalid = _invalid_keys(args, {"part_id", "warehouse", "qty", "model"})
        if invalid:
            return invalid
        part_id, warehouse = args.get("part_id"), args.get("warehouse")
        qty, model = args.get("qty"), args.get("model")
        if not _valid_part(part_id):
            return {"error": "Некорректный номер детали: ожидается P-1042 или P-1042B"}
        if not _valid_warehouse(warehouse):
            return {"error": "Склад должен быть одним из четырёх разрешённых"}
        if type(qty) is not int or qty <= 0:
            return {"error": "Количество qty должно быть положительным целым числом"}
        if not isinstance(model, str) or MODEL_PATTERN.fullmatch(model) is None:
            return {"error": "Некорректный код модели"
}
        try:
            return erp.create_order(part_id, warehouse, qty, model)
        except (ErpNotFound, ErpRejected) as exc:
            return _error_for_erp(exc)

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
