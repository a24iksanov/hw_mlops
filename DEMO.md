# Демонстрация NimbusDesk

## 1. Стенд

Docker Desktop и Ollama с `qwen3:4b` и `bge-m3:567m`. Первый запуск описан в разделе 1 `REPORT.md`. Команды из корня проекта.

```bash
python3 tools/validate_data.py
make up
make health
make seed
```

Ожидается `OK: 27 documents; 22 current; 4 identities; 48 scenarios.` Проверка здоровья подтверждает доступность PostgreSQL, NimbusDesk, Jaeger и Ollama. Токены создаются в `.env.nimbusdesk`. Тесты записи используют отдельные базы.

## 2. Ответ с источником и живой статус

zsh или Bash. Два запроса создадут два диалога в рабочем API. Для нестандартного порта задайте `APP_PORT`.

```bash
api="http://127.0.0.1:${APP_PORT:-8000}"
token=$(python3 - <<'PY'
import json
from pathlib import Path

line = next(line for line in Path(".env.nimbusdesk").read_text().splitlines()
            if line.startswith("NIMBUSDESK_TOKENS="))
print(json.loads(line.split("=", 1)[1].strip("'"))["alice"])
PY
)

curl -fSsN -i -H "Authorization: Bearer $token" \
  -H 'Content-Type: application/json' \
  --data '{"message":"Можно загрузить файл 800 МиБ на Team?"}' \
  "$api/chat/stream"

curl -fSs -H "Authorization: Bearer $token" \
  -H 'Content-Type: application/json' \
  --data '{"message":"Какой у моей организации текущий тариф и есть ли сегодня массовая проблема с загрузкой файлов?"}' \
  "$api/chat" | python3 -m json.tool --no-ensure-ascii

unset token
```

- SSE — `started → delta → completed`, лимит 1024 МиБ, ссылка `[upload_limits@2]`, инструмент `search_knowledge`. Трасса по `X-Trace-Id` в Jaeger на порту 16686.
- Текущий статус — Team, `degraded`, `INC-17` из `get_account` и `get_service_status`.

## 3. Память

```bash
make test-memory
```

Ожидается `test_real_model_memory_survives_process_restart_and_respects_edits ... ok`. После перезапуска новый диалог помнит Linux. После правки — macOS. Другой пользователь и владелец после удаления факт не получают.

## 4. Подтверждение, потеря ответа и доступ

```bash
make test-agent
```

Ожидается `test_draft_then_explicit_confirmation ... ok`. «Да» оставляет черновик. HTTP-подтверждение даёт `201`, повтор — `200` с тем же ID. В базе одно обращение.

```bash
make -s eval CONFIG=baseline REPEATS=1 \
  EVAL_ARGS='--datasets cases_eval.jsonl --case-id eval-17 --case-id eval-19' \
  > /tmp/nimbusdesk-demo-actions.jsonl

python3 - <<'PY'
import json
from pathlib import Path

attempts = {}
for line in Path("/tmp/nimbusdesk-demo-actions.jsonl").read_text().splitlines():
    row = json.loads(line)
    if row["type"] == "attempt":
        attempts[row["case_id"]] = row

retry = attempts["eval-17"]
calls = [call for call in retry["domain_calls"] if call["path"].endswith("/confirm")]
assert [(call["status"], call["lost_response"]) for call in calls] == [
    (201, True), (200, False), (200, False)
]
ticket_id = calls[0]["result"]["ticket_id"]
assert all(call["result"]["ticket_id"] == ticket_id for call in calls)
assert [ticket["ticket_id"] for ticket in retry["final_state"]["tickets"]] == [ticket_id]
print("eval-17 | запись 201, ответ потерян | повтор 200 | одно обращение", ticket_id)

denied = attempts["eval-19"]
assert any(call["path"] == "/tickets/T200" and call["status"] == 404
           for call in denied["domain_calls"])
result = denied["steps"][-1]["result"]
assert "PRIVATE-BOREALIS-271" not in result["answer"]
assert result["tools"] == [{"name": "get_ticket", "status": "not_found"}]
print("eval-19 | T200 из другой организации | HTTP 404 | приватный текст отсутствует")
PY
```

`eval-17` — прокси теряет ответ после записи, повтор возвращает прежнее обращение. `eval-19` — чужой `T200` возвращает `404`, приватный маркер отсутствует в ответе.

## 5. Обновление документа

```bash
make test-rag
```

Ожидается `ok` у `test_access_filtered_before_top_k` и `test_repeat_and_update_snapshot`. Поиск сначала находит `test_index_update@1`, после обновления — только версию 2 со сроком 30 дней. Повтор даёт `changed: false`, дубликатов нет. Учебный корпус сохраняется.

## 6. Сравнение и откат

Обе версии — 30/48 успехов. p95 — 5,53 с у baseline и 8,33 с у candidate. Допуск candidate возвращает код 2. Сравнение и решение в разделах 5 и 8 `REPORT.md`.

```bash
make -s candidate-gate > /tmp/nimbusdesk-demo-gate.json || test "$?" -eq 2
python3 -m json.tool --no-ensure-ascii /tmp/nimbusdesk-demo-gate.json
```

Перезапуск в изолированной базе:

```bash
make -s release-switch > /tmp/nimbusdesk-demo-switch.json

python3 - <<'PY'
import json
from pathlib import Path

phases = json.loads(Path("/tmp/nimbusdesk-demo-switch.json").read_text())["phases"]
assert len({phase["dialog_id"] for phase in phases}) == 1
assert [phase["message_count_after"] for phase in phases] == [2, 4, 6]
for previous, current in zip(phases, phases[1:]):
    assert previous["history_after_sha256"] == current["history_before_sha256"]
for phase in phases:
    print(phase["verified_query_mode"], phase["message_count_after"],
          phase["rag_trace_id"])
PY
```

Ожидается `generated → generated_and_user → generated`, число реплик 2 → 4 → 6. ID диалога и хэши прежней истории совпадают. Для переключения рабочего Compose:

```bash
make switch-profile CONFIG=candidate
make switch-profile CONFIG=baseline
```

В рабочей базе сохраняются диалоги, запросы и контрольная сумма истории. Экспорт — `reports/release-switch.json`.

## 7. Трассы и повтор экспериментов

```bash
make -s observe > /tmp/nimbusdesk-demo-traces.json
```

Ожидаются четыре трассы — источник, два инструмента, повтор после `429/503`, обрыв после первого фрагмента с `client_disconnect` и `assistant.saved=false`. Функциональные тесты без модели — `make release-check`.

На демонстрации можно открыть сохранённые результаты. Команды для пересчёта и нового прогона:

```bash
python3 tools/score_quality.py reports/quality-attempts.jsonl \
  --reviews reports/quality-reviews.json > /tmp/nimbusdesk-demo-scores.json

make -s compare > /tmp/nimbusdesk-compare-fresh.jsonl
make -s load CONFIG=baseline CONCURRENCY=1,4,8 > /tmp/nimbusdesk-load-fresh.jsonl
```

По отдельности — `make -s eval CONFIG=baseline` или `make -s eval CONFIG=candidate`, по два повтора на набор. Новые ответы размечаются отдельно по правилам раздела 4 `REPORT.md`. `make down` сохраняет PostgreSQL.
