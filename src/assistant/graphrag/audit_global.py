"""Сохраняет map/reduce ответы на обзорные вопросы для диагностики."""

import json

from assistant.graphrag.search import global_search
from assistant.infra.config import Settings, make_llm
from assistant.infra.indexing import load_kb


def main():
    settings = Settings.from_env()
    kb = load_kb(settings)
    client = make_llm(settings)
    original = client.chat
    trace = []

    def logged(messages, **kwargs):
        response = original(messages, **kwargs)
        trace.append({"prompt": messages[-1]["content"], "reply": response.content})
        return response

    client.chat = logged
    with (settings.data_dir / "questions_dev.jsonl").open(encoding="utf-8") as source:
        questions = [json.loads(line) for line in source]
    output = []
    for question in questions:
        if question["type"] != "global":
            continue
        trace.clear()
        answer = global_search(question["question"], kb, client)
        output.append({"id": question["id"], "answer": answer.text, "trace": list(trace)})
    (settings.artifacts_dir / "global_trace.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
