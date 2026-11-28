
"""Цикл агента: инструменты, проверки и подтверждение заказов."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

SYSTEM_PROMPT = """Ты ассистент сервисной службы.
Отвечай только по фактам из инструментов.

Для точных вопросов вызывай search_knowledge.
Для обзорных вопросов по линейкам оборудования, перечней деталей
из нескольких руководств и сравнений вызывай summarize_topic.
Для снятых с производства деталей в линейке используй summarize_topic.

Цены и остатки получай только из ERP: get_price и check_stock.
Не придумывай номера деталей, цены, остатки и номера заказов.
Если код детали неизвестен, сначала вызови search_knowledge.

Если пользователь прямо просит оформить заказ, найди актуальную деталь,
при необходимости проверь склад и цену, затем вызови create_service_order
с проверенными параметрами. Не ограничивайся текстом «Подтвердите заказ».
Программный слой самостоятельно остановит создание заказа и запросит
подтверждение пользователя.

Если данных нет, сообщи об этом. Не придумывай ответ.
"""

NUMBER_WORDS = {
    1: ("один", "одна", "одно", "одну"),
    2: ("два", "две"),
    3: ("три",),
    4: ("четыре",),
    5: ("пять",),
    6: ("шесть",),
    7: ("семь",),
    8: ("восемь",),
    9: ("девять",),
    10: ("десять",),
}


def _quantity_stated(question: str, qty: object) -> bool:
    """Проверить, что количество действительно названо пользователем."""
    if type(qty) is not int or qty <= 0:
        return False

    without_codes = question

    for match in re.finditer(
        r"\b[A-Za-zА-Яа-я]{1,2}[- ]?\d{2,4}[A-Za-zА-Яа-я]?\b",
        question,
    ):
        without_codes = without_codes.replace(match.group(), " ")

    if re.search(rf"(?<!\w){qty}(?!\w)", without_codes):
        return True

    return any(
        re.search(rf"\b{word}\b", without_codes, re.I)
        for word in NUMBER_WORDS.get(qty, ())
    )


def _known_codes(question: str, steps: list[ToolStep]) -> set[str]:
    """Коды из вопроса и успешных результатов инструментов."""
    known = set(find_codes(question))

    for step in steps:
        if step.result and not step.error:
            data = json.dumps(step.result, ensure_ascii=False)
            known.update(find_codes(data))

    return known


def _overview_question(question: str) -> bool:
    """Определить, требуется ли обзор нескольких документов."""
    text = question.lower()

    scope_markers = (
        "линейк",
        "руководств",
        "во всех",
        "по всем",
        "чаще всего",
    )
    summary_markers = (
        "какие ",
        "какой ",
        "сколько ",
        "перечисли",
        "чаще всего",
        "все ",
    )
    erp_markers = (
        "заказ",
        "цена",
        "стоимость",
        "стоит",
        "остат",
        "наличи",
        "складе",
    )

    has_scope = any(word in text for word in scope_markers)
    has_summary = any(word in text for word in summary_markers)
    needs_erp = any(word in text for word in erp_markers)

    return has_scope and has_summary and not needs_erp


def _pending_order_from_evidence(
    question: str,
    steps: list[ToolStep],
) -> dict | None:
    """Подготовить запрос подтверждения из проверенных данных."""
    order_pattern = r"^\s*(?:оформи\s+заказ|закажи|создай\s+заказ)\b"

    if not re.search(order_pattern, question, re.I):
        return None

    quantity_match = re.search(
        r"(?<!\w)(\d+)\s*(?:шт\.?|штук[а-я]*)(?!\w)",
        question,
        re.I,
    )

    if not quantity_match:
        return None

    qty = int(quantity_match.group(1))

    if not _quantity_stated(question, qty):
        return None

    models = {
        code
        for code in find_codes(question)
        if code_type(code) == "Model"
    }

    if len(models) != 1:
        return None

    valid_stocks = set()

    for step in steps:
        if step.tool != "check_stock" or step.error or not step.result:
            continue

        data = step.result
        part = data.get("part_id")
        warehouse = data.get("warehouse")
        available = data.get("qty")

        if not isinstance(part, str):
            continue

        if not isinstance(warehouse, str):
            continue

        if warehouse.lower() not in question.lower():
            continue

        if data.get("discontinued"):
            continue

        if type(available) is not int or available < qty:
            continue

        # Код должен присутствовать в вопросе или подтверждённом
        # результате поиска по графу.
        supported = part in find_codes(question)

        if not supported:
            supported = any(
                previous.tool == "search_knowledge"
                and previous.result
                and not previous.error
                and part in find_codes(
                    str(previous.result.get("answer", ""))
                )
                for previous in steps
            )

        if supported:
            valid_stocks.add((part, warehouse))

    if len(valid_stocks) != 1:
        return None

    part_id, warehouse = next(iter(valid_stocks))
    model = next(iter(models))

    return {
        "tool": "create_service_order",
        "args": {
            "part_id": part_id,
            "warehouse": warehouse,
            "qty": qty,
            "model": model,
        },
    }


def _answer_is_grounded(
    answer: str,
    question: str,
    steps: list[ToolStep],
) -> bool:
    """Сверить коды, цены и остатки с доступными фактами."""
    if not set(find_codes(answer)).issubset(
        _known_codes(question, steps)
    ):
        return False

    evidence = [question]
    verified_prices: set[int] = set()

    for step in steps:
        if step.result and not step.error:
            evidence.append(
                json.dumps(step.result, ensure_ascii=False)
            )
            price = step.result.get("price_rub")

            if type(price) in (int, float) and price >= 0:
                verified_prices.add(int(price))

    available = "\n".join(evidence)

    money_pattern = (
        r"(?<![\w-])(\d[\d ]{0,12})"
        r"\s*(?:руб(?:\.|лей|ля)?|₽)"
    )

    for amount in re.findall(money_pattern, question, re.I):
        verified_prices.add(int(amount.replace(" ", "")))

    for amount in re.findall(money_pattern, answer, re.I):
        if int(amount.replace(" ", "")) not in verified_prices:
            return False

    price_pattern = (
        r"\b(?:цена|стоимость|стоит)\s*[:—-]?"
        r"\s*(\d[\d ]{0,12})"
    )

    for amount in re.findall(price_pattern, answer, re.I):
        if int(amount.replace(" ", "")) not in verified_prices:
            return False

    known_quantities = {
        int(step.result["qty"])
        for step in steps
        if step.result
        and not step.error
        and type(step.result.get("qty")) is int
    }

    for quantity in re.findall(
        r"\b(\d+)\s*(?:шт\.?|штук|единиц)\b",
        answer,
        re.I,
    ):
        number = int(quantity)

        if number not in known_quantities:
            if not _quantity_stated(question, number):
                return False

    for order_id in re.findall(r"\bSO-\d+\b", answer):
        if order_id not in available:
            return False

    return True


def _final_result(
    answer: str,
    question: str,
    messages: list[dict],
    llm: LLMClient,
    steps: list[ToolStep],
    sources: list[str],
) -> AgentResult:
    """Проверить итоговый ответ и определить корректный отказ."""
    if not _answer_is_grounded(answer, question, steps):
        messages.append({
            "role": "system",
            "content": (
                "В прошлом ответе обнаружены неподтверждённые коды, "
                "цены или остатки. Исправь ответ, используя только "
                "вопрос и результаты инструментов. Если доказательств "
                "нет, честно откажись."
            ),
        })

        answer = llm.chat(messages, max_tokens=1024).content

        if not _answer_is_grounded(answer, question, steps):
            return AgentResult(
                "В базе знаний не найдено подтверждения для ответа.",
                steps,
                sources,
                refused=True,
            )

    refused_searches = [
        step
        for step in steps
        if step.tool in ("search_knowledge", "summarize_topic")
        and step.result
    ]

    # Отсутствие детали в ERP не равно нулевому остатку.
    erp_missing = any(
        step.tool in ("get_price", "check_stock")
        and step.error
        and (
            "не найд" in step.error.lower()
            or "данных нет" in step.error.lower()
        )
        for step in steps
    )

    erp_success = any(
        step.tool in ("get_price", "check_stock")
        and step.result
        and not step.error
        for step in steps
    )

    refused = (
        "в базе знаний не найдено" in answer.lower()
        or (erp_missing and not erp_success)
        or (
            bool(refused_searches)
            and all(
                step.result.get("refused") is True
                for step in refused_searches
            )
            and not any(
                step.tool in (
                    "get_price",
                    "check_stock",
                    "create_service_order",
                )
                and step.result
                for step in steps
            )
        )
    )

    return AgentResult(
        answer,
        steps,
        sources,
        refused=refused,
    )


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Выполнить цикл агент — инструмент — результат."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    steps: list[ToolStep] = []
    sources: list[str] = []
    cached: dict[str, dict] = {}
    count = 0

    def partial_answer() -> AgentResult:
        """Вернуть частичный результат при исчерпании шагов."""
        observed = []

        for step in steps:
            if not step.result or step.error:
                continue

            if "answer" in step.result:
                observed.append(str(step.result["answer"]))

            elif "price_rub" in step.result:
                observed.append(
                    f"Цена {step.result['part_id']}: "
                    f"{step.result['price_rub']} руб."
                )

            elif "warehouse" in step.result and "qty" in step.result:
                observed.append(
                    f"{step.result['warehouse']}: "
                    f"{step.result['qty']} шт. "
                    f"{step.result['part_id']}"
                )

            elif "order_id" in step.result:
                observed.append(
                    f"Создан заказ {step.result['order_id']}"
                )

        summary = " ".join(dict.fromkeys(observed))

        return AgentResult(
            f"Достигнут лимит шагов; работа прервана. {summary}".strip(),
            steps,
            sources,
        )

    while True:
        available_tools = TOOL_SCHEMAS if count < max_steps else None

        # Для обзорного вопроса первый выбор ограничиваем
        # инструментом анализа сообществ.
        if count == 0 and _overview_question(question):
            available_tools = [
                item
                for item in TOOL_SCHEMAS
                if item["function"]["name"] == "summarize_topic"
            ]

        response = llm.chat(
            messages,
            tools=available_tools,
        )

        messages.append(response.as_message())

        if not response.tool_calls:
            # Если модель только текстом попросила подтверждение,
            # формируем структурированное действие из проверенных данных.
            if not confirm:
                pending = _pending_order_from_evidence(
                    question,
                    steps,
                )

                if pending is not None:
                    args = pending["args"]

                    return AgentResult(
                        f"Подготовлен заказ: {args['qty']} шт. "
                        f"детали {args['part_id']} со склада "
                        f"{args['warehouse']} для модели "
                        f"{args['model']}. "
                        "Для создания заказа требуется подтверждение.",
                        steps,
                        sources,
                        needs_confirmation=True,
                        pending_action=pending,
                    )

            return _final_result(
                response.content,
                question,
                messages,
                llm,
                steps,
                sources,
            )

        for call in response.tool_calls:
            if count >= max_steps:
                return partial_answer()

            count += 1

            args = dict(call.arguments)
            step = ToolStep(tool=call.name, args=args)
            steps.append(step)

            if call.name not in tools:
                step.error = (
                    f"Неизвестный инструмент: {call.name}"
                )

            elif "_raw" in args:
                step.error = (
                    "Некорректные аргументы инструмента: "
                    "требуется объект JSON"
                )

            else:
                part_id = args.get("part_id")

                if part_id is not None:
                    code = (
                        normalize_code(part_id)
                        if isinstance(part_id, str)
                        else None
                    )

                    if (
                        not code
                        or not code.startswith("P-")
                        or code not in _known_codes(
                            question,
                            steps[:-1],
                        )
                    ):
                        step.error = (
                            "Код детали не подтверждён. "
                            "Сначала вызови search_knowledge."
                        )
                    else:
                        args["part_id"] = code

                if (
                    not step.error
                    and call.name == "create_service_order"
                ):
                    if not _quantity_stated(
                        question,
                        args.get("qty"),
                    ):
                        step.error = (
                            "Количество не указано пользователем"
                        )
                        return AgentResult(
                            "Сколько штук заказать?",
                            steps,
                            sources,
                        )

                    if not confirm:
                        step.error = (
                            "Ожидается подтверждение заказа"
                        )

                        return AgentResult(
                            "Для создания заказа требуется "
                            "подтверждение пользователя.",
                            steps,
                            sources,
                            needs_confirmation=True,
                            pending_action={
                                "tool": call.name,
                                "args": args,
                            },
                        )

            if not step.error:
                key = json.dumps(
                    [call.name, args],
                    ensure_ascii=False,
                    sort_keys=True,
                )

                if key in cached:
                    step.result = cached[key]

                else:
                    for attempt in range(3):
                        try:
                            step.result = tools[call.name](**args)
                            cached[key] = step.result
                            break

                        except ErpUnavailable as exc:
                            if attempt == 2:
                                step.error = (
                                    "Данные ERP получить не удалось: "
                                    f"{exc}"
                                )
                                cached[key] = {
                                    "error": step.error
                                }

                if step.result and "error" in step.result:
                    step.error = str(step.result["error"])

                if step.result and not step.error:
                    for source in step.result.get("sources", []):
                        if source not in sources:
                            sources.append(source)

            messages.append(
                tool_message(
                    call,
                    step.result
                    if step.result is not None
                    else {"error": step.error},
                )
            )

        if count >= max_steps:
            return partial_answer()
