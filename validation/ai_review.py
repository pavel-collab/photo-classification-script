#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "anthropic",
#     "claude-agent-sdk",
# ]
# ///
"""
Валидация выборки силами Claude — второй, независимый от человека проход.

Claude умеет смотреть изображения, поэтому может пройти ту же выборку и
вынести по каждому фото вердикт «категория верна / неверна». Результат
пишется в отдельный файл (по умолчанию results_ai.tsv) в том же формате,
что и ручная разметка, поэтому metrics.py считает по нему те же метрики,
а `metrics.py --compare` показывает, где человек и Claude разошлись.

Три режима. Через Agent SDK — прогон работает на подписке Claude, API-ключ не
нужен вообще; изображение агент читает инструментом Read:

    uv run ai_review.py judge          прогон всей выборки
    uv run ai_review.py judge -n 5     то же на пяти фото — отладка промпта
    uv run ai_review.py judge -j 3     три фото параллельно

Через Batch API — вдвое дешевле обычных запросов, но нужны кредиты в Console:

    uv run ai_review.py submit         прогон всей выборки одним батчем
    uv run ai_review.py submit -n 5    то же на пяти фото — отладка промпта
    uv run ai_review.py fetch          забрать результаты, если батч готов
    uv run ai_review.py fetch --wait   дождаться и забрать
    uv run ai_review.py list           найти batch_id, если состояние потеряно

Ручной — команды выполняет сам Claude Code, читая превью своими глазами.
Пригодится, чтобы точечно пересмотреть спорные фото:

    ./ai_review.py prepare            уменьшенные копии фото — экономия токенов
    ./ai_review.py next -n 12         следующая пачка непросмотренных
    ...Claude читает превью и решает...
    ./ai_review.py add < вердикты     строки «path<TAB>verdict<TAB>категория»
    ./ai_review.py status             сколько осталось

Вердикт: ok — классификатор прав, bad — ошибся. Для bad третьим полем идёт
категория, которая верна на самом деле (можно оставить пустой).

Ручные команды не тянут внешних пакетов и запускаются обычным ./ai_review.py.
Обоим автоматическим режимам нужен uv run: judge — из-за claude-agent-sdk,
submit и fetch — из-за anthropic.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = HERE / ".cache_ai"
PREVIEW_PX = 640  # больше не нужно: категорию видно и на превью, а токенов уходит втрое меньше

MODEL = "claude-haiku-4-5"
MAX_TOKENS = 256  # ответ — короткий JSON из двух полей, с запасом на длинные названия
POLL_INTERVAL = 20
RESULT_HEADER = ("path", "category", "verdict", "true_category")

# Состояние батча живёт рядом со скриптом, а не в .cache_ai/: кэш превью
# документирован как удаляемый, а здесь единственная нить к оплаченному батчу.
BATCH_STATE = HERE / ".ai_batch.json"
LAST_BATCH = HERE / ".ai_batch_last.json"

# Haiku 4.5 — $1 и $5 за миллион токенов, в батче ровно половина.
PRICE_IN, PRICE_OUT = 0.50, 2.50

# Прогон через Agent SDK. Модель задаётся псевдонимом Claude Code, а не
# идентификатором API: псевдонимы поддержаны заведомо, полные id — не проверял.
JUDGE_MODEL = "haiku"
JUDGE_MAX_TURNS = 4  # Read, вызов инструмента и запас на одну оплошность
JUDGE_TIMEOUT = 180  # секунды на фото: зависший агент не должен встать поперёк прогона


# --- Чтение выборки и состояния ------------------------------------------


def read_tsv(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            if not line.strip():
                continue
            values = line.rstrip("\n").split("\t")
            values += [""] * (len(header) - len(values))
            rows.append(dict(zip(header, values)))
    return rows


def load_state(sample: Path, results: Path) -> tuple[list[dict], dict[str, dict]]:
    items = read_tsv(sample)
    done = {r["path"]: r for r in read_tsv(results)} if results.exists() else {}
    return items, done


def read_categories(path: Path) -> list[str]:
    """Канонические названия категорий — со слэшем, как их ждёт metrics.py."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            out.append(line.split("\t", 1)[1].strip())
    return out


# --- Превью ---------------------------------------------------------------


def preview_path(src: Path) -> Path:
    """Путь к уменьшенной копии; имя повторяет исходное, чтобы его было видно в выводе."""
    rel = src.relative_to(ROOT)
    return CACHE / rel.parent.name / f"{rel.stem}.jpg"


def make_preview(src: Path) -> Path | None:
    dst = preview_path(src)
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["sips", "-s", "format", "jpeg", "-Z", str(PREVIEW_PX), str(src), "--out", str(dst)],
            capture_output=True, check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return dst if dst.exists() else None


def ensure_preview(rel_path: str) -> Path | None:
    src = ROOT / rel_path
    dst = preview_path(src)
    return dst if dst.exists() else make_preview(src)


# --- Запись вердиктов -----------------------------------------------------


def apply_verdict(known: dict[str, dict], done: dict[str, dict],
                  path: str, verdict: str, true_category: str) -> str | None:
    """
    Проверяет вердикт и кладёт его в done. Возвращает причину отказа или None.

    Путь в причину не подставляется: `add` печатает его после текста, а `fetch`
    складывает проблемы в список, где путь идёт первым. Единая точка валидации
    для обоих режимов — правила должны быть одни.
    """
    item = known.get(path)
    if not item:
        return "Нет такого фото в выборке"
    if verdict not in ("ok", "bad"):
        return f"Вердикт должен быть ok или bad, получено «{verdict}»"
    done[path] = {
        "path": path,
        "category": item["category"],
        "verdict": verdict,
        "true_category": item["category"] if verdict == "ok" else true_category,
    }
    return None


def write_results(results: Path, items: list[dict], done: dict[str, dict]) -> None:
    """Перезаписывает файл целиком в порядке sample.tsv, атомарно."""
    order = {it["path"]: i for i, it in enumerate(items)}
    tmp = results.with_suffix(results.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write("\t".join(RESULT_HEADER) + "\n")
        for row in sorted(done.values(), key=lambda r: order.get(r["path"], 1 << 30)):
            f.write("\t".join(row[col] for col in RESULT_HEADER) + "\n")
    tmp.replace(results)


# --- Ручной цикл ----------------------------------------------------------


def cmd_prepare(args) -> int:
    items, _ = load_state(args.sample, args.results)
    made = failed = 0
    for item in items:
        src = ROOT / item["path"]
        if not src.is_file():
            failed += 1
            continue
        if make_preview(src):
            made += 1
        else:
            failed += 1
    print(f"Превью готовы: {made}, не удалось: {failed}")
    print(f"Каталог: {CACHE}")
    return 0


def cmd_next(args) -> int:
    items, done = load_state(args.sample, args.results)
    todo = [it for it in items if it["path"] not in done]
    if not todo:
        print("Все фото выборки уже просмотрены.", file=sys.stderr)
        return 0
    for item in todo[: args.number]:
        prev = ensure_preview(item["path"]) or ROOT / item["path"]
        print(f"{item['path']}\t{item['category']}\t{prev}")
    return 0


def cmd_add(args) -> int:
    items, done = load_state(args.sample, args.results)
    known = {it["path"]: it for it in items}

    added = bad_lines = 0
    lines = args.lines or sys.stdin.read().splitlines()
    for line in lines:
        if not line.strip():
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2:
            print(f"Пропущена строка без вердикта: {line}", file=sys.stderr)
            bad_lines += 1
            continue
        path, verdict = parts[0].strip(), parts[1].strip()
        true_category = parts[2].strip() if len(parts) > 2 else ""
        error = apply_verdict(known, done, path, verdict, true_category)
        if error:
            print(f"{error}: {path}", file=sys.stderr)
            bad_lines += 1
            continue
        added += 1

    write_results(args.results, items, done)
    print(f"Записано: {added}, отклонено: {bad_lines}, всего в файле: {len(done)} из {len(items)}")
    return 1 if bad_lines and not added else 0


# --- Запрос к модели ------------------------------------------------------


def build_schema(categories: list[str]) -> dict:
    """
    true_category обязательна всегда, даже при ok.

    Не из доверия к модели: enum структурно исключает пустое значение, а
    metrics.py выбрасывает из recall и матрицы ошибок любую строку с пустой
    истинной категорией. При ok ответ модели всё равно перезатирается
    предсказанной категорией — как и в ручном режиме.
    """
    return {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["ok", "bad"]},
            "true_category": {"type": "string", "enum": categories},
        },
        "required": ["verdict", "true_category"],
        "additionalProperties": False,
    }


def verdict_instructions(category: str, categories: list[str]) -> str:
    """
    Само задание, общее для обоих режимов.

    Описание от gemma сознательно не передаётся — иначе судья перестаёт быть
    независимым, а весь смысл сравнения двух разметок в независимости.
    """
    return (
        f"Классификатор отнёс эту фотографию к категории «{category}».\n"
        "Проверь, действительно ли она к ней относится.\n\n"
        f"Все категории: {', '.join(categories)}.\n\n"
        "Определи:\n"
        "— verdict: «ok», если категория верна, «bad», если нет;\n"
        "— true_category: категория, к которой фотография относится на самом деле. "
        f"Если verdict «ok» — продублируй «{category}». "
        "Выбирай «другое» только если ни одна другая не подходит."
    )


def build_prompt(category: str, categories: list[str]) -> str:
    """Текст для батча: изображение приложено к тому же сообщению."""
    return verdict_instructions(category, categories) + "\n\nОтветь строго по схеме, без пояснений."


def build_judge_prompt(preview: Path, category: str, categories: list[str]) -> str:
    """
    Текст для Agent SDK: изображение не приложить, агент читает его сам.

    query() принимает только строку, поэтому картинка попадает в модель через
    инструмент Read — тем же путём, каким её смотрит Claude Code вручную.
    """
    return (
        f"Открой изображение {preview} инструментом Read и рассмотри его.\n\n"
        + verdict_instructions(category, categories)
        + "\n\nЗатем вызови инструмент record_verdict с результатом. "
        "В текстовом ответе ничего писать не нужно."
    )


def build_request(custom_id: str, preview: Path, category: str,
                  categories: list[str], schema: dict) -> dict:
    """Один элемент батча. Превью уже JPEG после sips, поэтому media_type фиксированный."""
    data = base64.standard_b64encode(preview.read_bytes()).decode("ascii")
    return {
        "custom_id": custom_id,
        "params": {
            "model": MODEL,
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64",
                                                 "media_type": "image/jpeg", "data": data}},
                    {"type": "text", "text": build_prompt(category, categories)},
                ],
            }],
        },
    }


def parse_answer(content) -> dict:
    """Достаёт JSON из ответа. В батче messages.parse() недоступен — разбираем сами."""
    text = next(block.text for block in content if block.type == "text")
    return json.loads(text)


def make_client():  # noqa: ANN201
    """
    Ленивый импорт anthropic.

    prepare/next/add/status обходятся без пакета, и запускать их надо иметь
    возможность обычным ./ai_review.py. Импорт на уровне модуля сделал бы их
    зависимыми от uv run — тихий регресс для команд, которые не изменились.
    """
    try:
        import anthropic
    except ImportError:
        print("Нет пакета anthropic. Батчевые команды запускаются через uv:", file=sys.stderr)
        print("    uv run ai_review.py submit", file=sys.stderr)
        return None
    try:
        return anthropic.Anthropic()
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось создать клиента: {exc}", file=sys.stderr)
        return None


def api_failed(exc: Exception) -> int:
    """
    Сообщение вместо трейсбека.

    Клиент конструируется и без ключа — отсутствие аутентификации всплывает
    только на первом запросе, поэтому ловить приходится здесь, а не в
    make_client().
    """
    print(f"\nЗапрос к API не удался: {exc}", file=sys.stderr)
    print("Если дело в аутентификации — нужен ANTHROPIC_API_KEY в окружении "
          "либо профиль `ant auth login`.", file=sys.stderr)
    return 1


def smoke_test(client, params: dict) -> dict:
    """
    Один синхронный вызов теми же параметрами, что уйдут в батч.

    Ошибка в форме запроса иначе обнаружится через десятки минут ожидания,
    когда батч уже оплачен. Заодно даёт реальный расход токенов на одно фото —
    по нему считается оценка стоимости прогона, без захардкоженных прикидок.
    """
    message = client.messages.create(**params)
    answer = parse_answer(message.content)
    if answer.get("verdict") not in ("ok", "bad"):
        raise ValueError(f"неожиданный ответ модели: {answer!r}")
    return {
        "verdict": answer["verdict"],
        "true_category": answer.get("true_category", ""),
        "input": message.usage.input_tokens,
        "output": message.usage.output_tokens,
    }


# --- Состояние батча ------------------------------------------------------


def save_batch_state(state: dict) -> None:
    tmp = BATCH_STATE.with_suffix(BATCH_STATE.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(BATCH_STATE)


def load_batch_state() -> dict | None:
    if not BATCH_STATE.exists():
        return None
    try:
        return json.loads(BATCH_STATE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        print(f"Файл состояния {BATCH_STATE} не читается — считаю, что батча нет.",
              file=sys.stderr)
        return None


def archive_batch_state() -> None:
    """Откладываем, а не удаляем: полезно посмотреть, что было в прошлом батче."""
    if BATCH_STATE.exists():
        BATCH_STATE.replace(LAST_BATCH)


def result_error(result) -> str:
    """Текст ошибки из результата батча — вложенность двойная, поэтому мягко."""
    try:
        return f" — {result.result.error.error.message}"
    except AttributeError:
        return ""


def print_problems(problems: list[str], title: str) -> None:
    if not problems:
        return
    print(f"\n{title} ({len(problems)}):")
    for line in problems[:5]:
        print(f"  {line}")
    if len(problems) > 5:
        print(f"  …и ещё {len(problems) - 5}")


# --- Batch API ------------------------------------------------------------


def cmd_submit(args) -> int:
    items, done = load_state(args.sample, args.results)
    todo = [it for it in items if it["path"] not in done]
    if not todo:
        print("Нечего отправлять — вся выборка уже размечена.")
        return 0

    state = load_batch_state()
    if state and not args.force:
        print(f"Уже есть неразобранный батч {state['batch_id']} "
              f"(отправлен {state['created_at']}, фото: {len(state['rows'])}).", file=sys.stderr)
        print("Сначала ./ai_review.py fetch. Либо submit --force — но тогда прошлый "
              "батч будет забыт, а деньги за него уже потрачены.", file=sys.stderr)
        return 1

    categories = read_categories(args.categories)
    if not categories:
        print(f"Нет списка категорий {args.categories}. Сначала ./sample.py", file=sys.stderr)
        return 1

    if args.number:
        todo = todo[: args.number]

    schema = build_schema(categories)
    # custom_id — номер строки в sample.tsv: пути кириллические, со слэшами и
    # пробелами, а Batch API требует ^[a-zA-Z0-9_-]{1,64}$.
    order = {it["path"]: i for i, it in enumerate(items)}

    requests: list[dict] = []
    rows: dict[str, dict] = {}
    failed: list[str] = []
    for item in todo:
        preview = ensure_preview(item["path"])
        if preview is None:
            failed.append(f"{item['path']}: не удалось сделать превью")
            continue
        custom_id = str(order[item["path"]])
        requests.append(build_request(custom_id, preview, item["category"], categories, schema))
        rows[custom_id] = {"path": item["path"], "category": item["category"]}

    print_problems(failed, "Пропущено при подготовке превью")
    if not requests:
        print("Не удалось подготовить ни одного превью.", file=sys.stderr)
        return 1

    client = make_client()
    if client is None:
        return 1

    try:
        probe = smoke_test(client, requests[0]["params"])
    except Exception as exc:  # noqa: BLE001
        print("\nСмоук-тест не прошёл — батч не отправлен, деньги не потрачены.",
              file=sys.stderr)
        return api_failed(exc)

    count = len(requests)
    cost = (probe["input"] * count * PRICE_IN + probe["output"] * count * PRICE_OUT) / 1e6
    print(f"Смоук-тест прошёл: {probe['verdict']} → {probe['true_category']}")
    print(f"На фото: {probe['input']} входных + {probe['output']} выходных токенов.")
    print(f"К отправке: {count} фото, ориентировочно ${cost:.2f} ({MODEL}, батч — полцены).")

    try:
        batch = client.messages.batches.create(requests=requests)
    except Exception as exc:  # noqa: BLE001
        return api_failed(exc)
    # Печатаем id до записи состояния: если запись упадёт, id останется в терминале.
    print(f"\nБатч отправлен: {batch.id}")

    save_batch_state({
        "batch_id": batch.id,
        "model": MODEL,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sample": str(args.sample),
        "results": str(args.results),
        "rows": rows,
    })

    print("Обычно готово за 10-40 минут, крайний срок — 24 часа.\n")
    print("Дальше:")
    print("  ./ai_review.py status            — не блокирует, ключ не нужен")
    print("  uv run ai_review.py fetch        — забрать, если готово")
    print("  uv run ai_review.py fetch --wait — подождать и забрать")
    return 0


def wait_for_batch(client, batch_id: str, wait: bool, poll_interval: int):  # noqa: ANN201
    """
    Ждёт готовности батча. Вернёт батч либо None — «не готов, ждать не просили».

    Сетевые исключения наружу не глушим: обёртку держит вызывающий, чтобы
    сообщение об ошибке было одинаковым во всех командах.
    """
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status == "ended":
            return batch
        counts = batch.request_counts
        line = (f"{batch.processing_status}: готово {counts.succeeded}, "
                f"в работе {counts.processing}, ошибок {counts.errored}")
        if not wait:
            print(f"Батч {batch_id} ещё не готов — {line}")
            print("Зайдите позже или запустите с --wait.")
            return None
        print(f"  {line} — ждём {poll_interval} с")
        time.sleep(poll_interval)


def cmd_fetch(args) -> int:
    state = load_batch_state()

    if args.batch_id:
        batch_id = args.batch_id
        matches = bool(state) and state["batch_id"] == batch_id
        rows = state["rows"] if matches else None
        if rows is None:
            print("ВНИМАНИЕ: снэпшота для этого батча нет, поэтому custom_id будет "
                  "истолкован как номер строки в текущем sample.tsv. Проверить "
                  "привязку нечем — если выборку перегенерировали после отправки, "
                  "вердикты молча лягут на чужие фото. Безопасно только пока "
                  "sample.tsv не менялся с момента submit.", file=sys.stderr)
    elif state:
        batch_id, rows = state["batch_id"], state["rows"]
    else:
        print(f"Нет активного батча ({BATCH_STATE}).", file=sys.stderr)
        print("Отправьте новый: uv run ai_review.py submit", file=sys.stderr)
        print("Или найдите потерянный: uv run ai_review.py list, "
              "затем fetch --batch-id msgbatch_…", file=sys.stderr)
        return 1

    client = make_client()
    if client is None:
        return 1

    try:
        batch = wait_for_batch(client, batch_id, args.wait, args.poll_interval)
    except Exception as exc:  # noqa: BLE001
        return api_failed(exc)
    if batch is None:
        return 0

    items, done = load_state(args.sample, args.results)
    known = {it["path"]: it for it in items}
    by_index = {str(i): it for i, it in enumerate(items)}

    added = stale = 0
    problems: list[str] = []
    interrupted = False
    try:
        for result in client.messages.batches.results(batch_id):
            custom_id = result.custom_id
            # Снэпшот держит путь и категорию текстом, поэтому не зависит от
            # текущего sample.tsv. Без него остаётся только номер строки.
            snapshot = rows.get(custom_id) if rows is not None else by_index.get(custom_id)
            if snapshot is None:
                problems.append(f"custom_id {custom_id}: не понял, к какому фото относится")
                continue

            kind = result.result.type
            if kind != "succeeded":
                problems.append(f"{snapshot['path']}: {kind}{result_error(result)}")
                continue

            # Фото могло выпасть из выборки или переехать в другую категорию, пока
            # шёл батч. Записывать такой вердикт нельзя: metrics.py считает по всему
            # файлу и получил бы фото, которого в выборке уже нет.
            # Смысл есть только со снэпшотом: без него snapshot взят из того же
            # items, что и known, и сравнивать было бы не с чем.
            if rows is not None:
                current = known.get(snapshot["path"])
                if current is None or current["category"] != snapshot["category"]:
                    stale += 1
                    continue

            try:
                answer = parse_answer(result.result.message.content)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{snapshot['path']}: не разобрал ответ ({exc})")
                continue

            error = apply_verdict(known, done, snapshot["path"],
                                 answer.get("verdict", ""), answer.get("true_category", ""))
            if error:
                problems.append(f"{snapshot['path']}: {error}")
                continue
            added += 1
    except Exception as exc:  # noqa: BLE001
        # Разобранное всё равно сохраняем, а состояние батча не архивируем:
        # результаты живут 29 дней, повторный fetch доберёт остальное.
        problems.append(f"обрыв при чтении результатов: {exc}")
        interrupted = True

    write_results(args.results, items, done)
    if rows is not None and not interrupted:
        archive_batch_state()

    counts = batch.request_counts
    print(f"Батч {batch_id}: завершён.")
    print(f"Успешно: {counts.succeeded}   ошибок: {counts.errored}   "
          f"отменено: {counts.canceled}   истекло: {counts.expired}")
    print(f"Записано: {added}, всего в файле: {len(done)} из {len(items)}")
    if stale:
        print(f"Пропущено как не совпавшие с текущей выборкой: {stale}")
    print_problems(problems, "Без вердикта")
    if problems or stale:
        print("\nЭти фото остались непросмотренными — повторный submit возьмёт только их.")
    print(f"\nМетрики: ./metrics.py --results {args.results.name}")
    return 0


def cmd_list(args) -> int:
    client = make_client()
    if client is None:
        return 1
    try:
        batches = list(client.messages.batches.list(limit=args.number))
    except Exception as exc:  # noqa: BLE001
        return api_failed(exc)
    if not batches:
        print("Батчей в этом воркспейсе не было.")
        return 0
    print(f"{'ID':<30}{'создан':<21}{'статус':<13}готово/всего")
    for batch in batches:
        counts = batch.request_counts
        total = (counts.succeeded + counts.errored + counts.canceled
                 + counts.expired + counts.processing)
        created = str(batch.created_at)[:19].replace("T", " ")
        print(f"{batch.id:<30}{created:<21}{batch.processing_status:<13}"
              f"{counts.succeeded}/{total}")
    return 0


# --- Прогон через Agent SDK -----------------------------------------------


async def judge_one(preview: Path, category: str, categories: list[str],
                    schema: dict, model: str, timeout: int) -> dict:
    """
    Один вердикт через Agent SDK — путь, работающий на подписке, без API-ключа.

    Инструмент и сервер создаются заново на каждое фото: обработчик замыкает
    словарь, куда складывает ответ, и это единственный способ ничего не
    перепутать при параллельном прогоне.

    Схема та же, что в батчевом режиме, поэтому enum категорий гарантирует
    корректное значение так же, как output_config у Messages API.
    """
    from claude_agent_sdk import ClaudeAgentOptions, create_sdk_mcp_server, query, tool

    captured: dict = {}

    @tool("record_verdict", "Записать вердикт по фотографии", schema)
    async def record_verdict(args: dict) -> dict:
        captured.update(args)
        return {"content": [{"type": "text", "text": "Вердикт записан."}]}

    server = create_sdk_mcp_server(name="judge", version="1.0.0", tools=[record_verdict])
    options = ClaudeAgentOptions(
        cwd=str(ROOT),
        model=model,
        mcp_servers={"judge": server},
        allowed_tools=["Read", "mcp__judge__record_verdict"],
        permission_mode="dontAsk",  # всё, чего нет в allowed_tools, запрещено
        max_turns=JUDGE_MAX_TURNS,
    )
    prompt = build_judge_prompt(preview, category, categories)

    async def run() -> None:
        async for _message in query(prompt=prompt, options=options):
            pass

    await asyncio.wait_for(run(), timeout=timeout)
    if not captured:
        raise ValueError("модель не вызвала record_verdict")
    return captured


async def run_judging(todo: list[dict], items: list[dict], known: dict[str, dict],
                      done: dict[str, dict], categories: list[str], schema: dict,
                      args) -> tuple[int, list[str]]:
    """Гоняет пачку фото через судью, сохраняя файл после каждого вердикта."""
    semaphore = asyncio.Semaphore(args.jobs)
    lock = asyncio.Lock()
    total = len(todo)
    problems: list[str] = []
    added = position = 0

    async def one(item: dict) -> None:
        nonlocal added, position
        async with semaphore:
            try:
                # sips синхронный: без to_thread он останавливал бы весь цикл
                # событий, и на холодном кэше параллельность свелась бы к нулю.
                preview = await asyncio.to_thread(ensure_preview, item["path"])
                if preview is None:
                    raise RuntimeError("не удалось сделать превью")
                answer = await judge_one(preview, item["category"], categories,
                                         schema, args.model, args.timeout)
            except Exception as exc:  # noqa: BLE001
                async with lock:
                    position += 1
                    problems.append(f"{item['path']}: {type(exc).__name__}: {exc}")
                return

            async with lock:
                position += 1
                try:
                    error = apply_verdict(known, done, item["path"],
                                          answer.get("verdict", ""),
                                          answer.get("true_category", ""))
                    if error:
                        problems.append(f"{item['path']}: {error}")
                        return
                    # Пишем после каждого фото: обрыв на сотом не должен стоить
                    # первых девяноста девяти.
                    write_results(args.results, items, done)
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"{item['path']}: не удалось записать ({exc})")
                    return
                added += 1
                mark = ("ok" if answer.get("verdict") == "ok"
                        else f"bad → {answer.get('true_category', '?')}")
                print(f"  [{position}/{total}] {item['path']} — {mark}")

    # return_exceptions: одно непойманное исключение не должно ронять прогон
    # и обесценивать уже полученные вердикты.
    results = await asyncio.gather(*(one(item) for item in todo), return_exceptions=True)
    problems.extend(f"сбой задачи: {type(r).__name__}: {r}"
                    for r in results if isinstance(r, BaseException))
    return added, problems


def cmd_judge(args) -> int:
    # У пользователя может быть включён глобальный SessionEnd-хук (например,
    # компилятор памяти). Каждая порождённая SDK сессия Claude Code запустила бы
    # его заново — по фоновому процессу на фото. Переменная гасит такие хуки:
    # именно её они и проверяют.
    os.environ.setdefault("CLAUDE_INVOKED_BY", "photo_validation")

    if args.jobs < 1:
        print(f"--jobs должно быть не меньше 1, получено {args.jobs}", file=sys.stderr)
        return 1

    items, done = load_state(args.sample, args.results)
    todo = [it for it in items if it["path"] not in done]
    if not todo:
        print("Нечего судить — вся выборка уже размечена.")
        return 0

    categories = read_categories(args.categories)
    if not categories:
        print(f"Нет списка категорий {args.categories}. Сначала ./sample.py", file=sys.stderr)
        return 1

    try:
        import claude_agent_sdk  # noqa: F401
    except ImportError:
        print("Нет пакета claude-agent-sdk. Запускайте через uv:", file=sys.stderr)
        print("    uv run ai_review.py judge", file=sys.stderr)
        return 1

    if args.number:
        todo = todo[: args.number]

    known = {it["path"]: it for it in items}
    schema = build_schema(categories)

    print(f"Судья: {args.model}, потоков: {args.jobs}, фото: {len(todo)}")
    try:
        added, problems = asyncio.run(
            run_judging(todo, items, known, done, categories, schema, args)
        )
    except KeyboardInterrupt:
        print("\nПрервано. Размеченное сохранено, повторный judge продолжит с того же места.",
              file=sys.stderr)
        return 1

    print(f"\nЗаписано: {added}, всего в файле: {len(done)} из {len(items)}")
    print_problems(problems, "Без вердикта")
    if problems:
        print("\nЭти фото остались непросмотренными — повторный judge возьмёт только их.")
    print(f"\nМетрики: ./metrics.py --results {args.results.name}")
    return 0


# --- Статус ---------------------------------------------------------------


def cmd_status(args) -> int:
    items, done = load_state(args.sample, args.results)
    ok = sum(1 for r in done.values() if r["verdict"] == "ok")
    bad = sum(1 for r in done.values() if r["verdict"] == "bad")
    print(f"Выборка: {len(items)} фото")
    print(f"Просмотрено Claude: {len(done)}  (верно {ok}, неверно {bad})")
    print(f"Осталось: {len(items) - len(done)}")
    print(f"Файл: {args.results}")

    # Намеренно офлайн: status должен работать без ключа и без uv.
    state = load_batch_state()
    if state:
        print(f"\nАктивный батч: {state['batch_id']}")
        print(f"Отправлен: {state['created_at']}   фото в батче: {len(state['rows'])}")
        print("Забрать результаты: uv run ai_review.py fetch")
    return 0


# --- CLI ------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Валидация выборки силами Claude.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--sample", type=Path, default=HERE / "sample.tsv")
    parser.add_argument("--results", type=Path, default=HERE / "results_ai.tsv")
    parser.add_argument("--categories", type=Path, default=HERE / "categories.tsv")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare", help="создать уменьшенные копии всех фото выборки")

    p_next = sub.add_parser("next", help="следующая пачка непросмотренных фото")
    p_next.add_argument("-n", "--number", type=int, default=12)

    p_add = sub.add_parser("add", help="записать вердикты (по строке на фото, из stdin)")
    p_add.add_argument("lines", nargs="*", help="строки вида path<TAB>verdict<TAB>категория")

    p_submit = sub.add_parser("submit", help="отправить непросмотренные фото одним батчем")
    p_submit.add_argument("-n", "--number", type=int, default=None,
                          help="ограничить число фото (для отладки промпта)")
    p_submit.add_argument("--force", action="store_true",
                          help="отправить, даже если прошлый батч не разобран")

    p_fetch = sub.add_parser("fetch", help="забрать результаты батча в results_ai.tsv")
    p_fetch.add_argument("--wait", action="store_true", help="дождаться готовности батча")
    p_fetch.add_argument("--poll-interval", type=int, default=POLL_INTERVAL,
                         help=f"пауза между проверками, секунды (по умолчанию {POLL_INTERVAL})")
    p_fetch.add_argument("--batch-id", default=None,
                         help="забрать конкретный батч, если состояние потеряно")

    p_list = sub.add_parser("list", help="последние батчи — найти потерянный batch_id")
    p_list.add_argument("-n", "--number", type=int, default=10)

    p_judge = sub.add_parser("judge", help="прогон через Agent SDK — работает на подписке")
    p_judge.add_argument("-n", "--number", type=int, default=None,
                         help="ограничить число фото (для отладки промпта)")
    p_judge.add_argument("-j", "--jobs", type=int, default=1,
                         help="сколько фото судить параллельно (по умолчанию 1)")
    p_judge.add_argument("--model", default=JUDGE_MODEL,
                         help=f"псевдоним модели Claude Code (по умолчанию {JUDGE_MODEL})")
    p_judge.add_argument("--timeout", type=int, default=JUDGE_TIMEOUT,
                         help=f"предел на одно фото, секунды (по умолчанию {JUDGE_TIMEOUT})")

    sub.add_parser("status", help="сколько просмотрено и сколько осталось")

    args = parser.parse_args()
    return {"prepare": cmd_prepare, "next": cmd_next, "add": cmd_add,
            "submit": cmd_submit, "fetch": cmd_fetch, "list": cmd_list,
            "judge": cmd_judge, "status": cmd_status}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
