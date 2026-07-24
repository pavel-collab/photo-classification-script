#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "httpx>=0.27",
#     "rich>=13.7",
#     "pyyaml>=6.0",
# ]
# ///
"""
Photo Classifier — классификация фотографий по категориям через Ollama VLM.

Скрипт берёт каталог с фотографиями, по сети обращается к Ollama (мультимодальная
модель) и раскладывает снимки по заданным категориям. Результат — JSON-словарь
{путь_к_фото: {"category": категория, "description": короткое описание}}.

Запуск (зависимости ставит uv автоматически):
    uv run photo_classifier.py                 # интерактивное меню
    uv run photo_classifier.py <каталог>       # сразу классифицировать каталог
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
from pathlib import Path

import httpx
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

console = Console()

# --- Константы -------------------------------------------------------------

CONFIG_PATH = Path(__file__).with_name("config.yaml")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff"}
# Категория-«запаска» на случай, если фото не подходит ни под одну заданную.
FALLBACK_CATEGORY = "другое"
# Значение limit, означающее «обрабатывать все фото без ограничения».
LIMIT_UNLIMITED = "n"

DEFAULT_CONFIG = {
    "host": "http://localhost:11434",
    "model": "qwen2.5vl:7b",
    "limit": LIMIT_UNLIMITED,
    "categories": [
        "на природе",
        "в общежитии",
        "на лекции в институте",
        "в городе",
    ],
}

# --- Работа с конфигурацией ------------------------------------------------


def load_config() -> dict:
    """Читает config.yaml; если файла нет — создаёт с настройками по умолчанию."""
    if not CONFIG_PATH.exists():
        save_config(DEFAULT_CONFIG)
        console.print(
            f"[yellow]Создан файл конфигурации по умолчанию:[/] {CONFIG_PATH}"
        )
        return dict(DEFAULT_CONFIG)

    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # Мягко подставляем недостающие ключи, чтобы старый конфиг не ронял скрипт.
    for key, value in DEFAULT_CONFIG.items():
        cfg.setdefault(key, value)
    return cfg


def save_config(cfg: dict) -> None:
    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def parse_limit(value) -> int | None:
    """
    Приводит значение limit к числу или None (без ограничения).

    Значение «n» (без учёта регистра), пустая строка или неположительное
    число означают «обрабатывать все фото». Иначе — максимальное количество.
    """
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ("", LIMIT_UNLIMITED):
            return None
        try:
            value = int(value)
        except ValueError:
            return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def normalize_host(host: str) -> str:
    """Приводит host к виду http://хост:порт без завершающего слэша."""
    host = host.strip().rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host


# --- Обращение к Ollama ----------------------------------------------------


def check_connection(host: str) -> tuple[bool, str]:
    """Пингует Ollama через /api/tags. Возвращает (доступен, сообщение)."""
    try:
        r = httpx.get(f"{normalize_host(host)}/api/tags", timeout=10)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        return True, f"доступно моделей: {len(models)}"
    except Exception as exc:  # noqa: BLE001 — хотим показать любую ошибку связи
        return False, str(exc)


def extract_metrics(resp: dict) -> dict:
    """
    Достаёт метрики вызова из ответа Ollama.

    Ollama отдаёт длительности в наносекундах — переводим их в миллисекунды.
    input_tokens (prompt_eval_count) включает токены изображения, поэтому для
    vision-моделей оно заметно больше output_tokens (eval_count).
    """
    ns_to_ms = lambda ns: round(ns / 1e6, 1) if ns else 0.0  # noqa: E731

    input_tokens = resp.get("prompt_eval_count", 0) or 0
    output_tokens = resp.get("eval_count", 0) or 0
    eval_duration = resp.get("eval_duration", 0) or 0
    tok_per_sec = (
        round(output_tokens / eval_duration * 1e9, 1)
        if eval_duration and output_tokens
        else None
    )

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_ms": ns_to_ms(resp.get("total_duration", 0)),
        "load_ms": ns_to_ms(resp.get("load_duration", 0)),
        "prompt_eval_ms": ns_to_ms(resp.get("prompt_eval_duration", 0)),
        "eval_ms": ns_to_ms(eval_duration),
        "tok_per_sec": tok_per_sec,
    }


def classify_image(
    host: str, model: str, image_path: Path, categories: list[str], timeout: float
) -> tuple[str, str, dict]:
    """
    Отправляет одно фото в Ollama и возвращает (категория, описание, метрики).

    Категорию модель обязана выбрать из enum (categories + «другое») — это
    гарантирует, что ответ всегда попадёт в один из известных классов.
    Описание — короткая (одна строка) характеристика содержимого снимка.
    Метрики — токены и длительности вызова (см. extract_metrics).
    """
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    allowed = categories + [FALLBACK_CATEGORY]

    prompt = (
        "Определи, к какой одной категории относится эта фотография.\n"
        "Доступные категории: " + ", ".join(allowed) + ".\n"
        f"Если ни одна не подходит, выбери «{FALLBACK_CATEGORY}».\n"
        "Также дай очень короткое (одна строка, до 10 слов) описание того, "
        "что изображено на фотографии, на русском языке.\n"
        "Ответь строго в JSON."
    )

    # Structured output: жёстко ограничиваем ответ схемой с enum категорий.
    schema = {
        "type": "object",
        "properties": {
            "category": {"type": "string", "enum": allowed},
            "description": {"type": "string"},
        },
        "required": ["category", "description"],
    }

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": [b64]}],
        "stream": False,
        "format": schema,
        "options": {"temperature": 0},
    }

    r = httpx.post(f"{normalize_host(host)}/api/chat", json=payload, timeout=timeout)
    r.raise_for_status()
    resp = r.json()
    content = resp["message"]["content"]
    data = json.loads(content)

    category = data.get("category", FALLBACK_CATEGORY)
    if category not in allowed:
        category = FALLBACK_CATEGORY
    # Описание сворачиваем в одну строку на случай, если модель вернёт перенос.
    description = " ".join(str(data.get("description", "")).split())
    return category, description, extract_metrics(resp)


# --- Сбор файлов и запуск классификации ------------------------------------


def collect_images(directory: Path, recursive: bool) -> list[Path]:
    walker = directory.rglob("*") if recursive else directory.glob("*")
    return sorted(p for p in walker if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def run_classification(
    cfg: dict,
    directory: Path,
    recursive: bool,
    output: Path,
    stats_output: Path | None = None,
) -> dict:
    host, model, categories = cfg["host"], cfg["model"], cfg["categories"]
    limit_view = parse_limit(cfg.get("limit"))
    limit_str = "нет" if limit_view is None else str(limit_view)

    console.print(
        Panel(
            f"[bold]Каталог:[/] {directory}\n"
            f"[bold]Ollama:[/] {normalize_host(host)}\n"
            f"[bold]Модель:[/] {model}\n"
            f"[bold]Лимит фото:[/] {limit_str}\n"
            f"[bold]Категории:[/] {', '.join(categories)}",
            title="[bold cyan]Параметры запуска[/]",
            border_style="cyan",
        )
    )

    ok, msg = check_connection(host)
    if not ok:
        console.print(f"[bold red]✗ Нет связи с Ollama:[/] {msg}")
        console.print("[yellow]Проверь параметр host в конфигурации.[/]")
        return {}
    console.print(f"[green]✓ Ollama на связи[/] ([dim]{msg}[/])")

    images = collect_images(directory, recursive)
    if not images:
        console.print(f"[yellow]В каталоге не найдено изображений[/] ({directory})")
        return {}

    limit = parse_limit(cfg.get("limit"))
    if limit is not None and len(images) > limit:
        console.print(
            f"[green]Найдено фотографий:[/] {len(images)} "
            f"[dim](ограничение limit={limit}, берём первые {limit})[/]\n"
        )
        images = images[:limit]
    else:
        console.print(f"[green]Найдено фотографий:[/] {len(images)}\n")

    results: dict[str, dict[str, str]] = {}
    metrics_per_photo: dict[str, dict] = {}
    errors: list[tuple[str, str]] = []

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )
    with progress:
        task = progress.add_task("[cyan]Классификация...", total=len(images))
        for img in images:
            progress.update(task, description=f"[cyan]{img.name}")
            try:
                category, description, metrics = classify_image(
                    host, model, img, categories, timeout=120
                )
                results[str(img)] = {
                    "category": category,
                    "description": description,
                }
                metrics_per_photo[str(img)] = metrics
            except Exception as exc:  # noqa: BLE001
                results[str(img)] = {"category": FALLBACK_CATEGORY, "description": ""}
                errors.append((img.name, str(exc)))
            progress.advance(task)

    with output.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    _print_summary(results, categories, errors, output)

    stats_path = stats_output or output.with_name(f"{output.stem}_stats.json")
    write_stats(metrics_per_photo, model, stats_path)
    return results


def _print_summary(
    results: dict[str, dict[str, str]],
    categories: list[str],
    errors: list[tuple[str, str]],
    output: Path,
) -> None:
    table = Table(title="Итоги классификации", border_style="cyan")
    table.add_column("Категория", style="bold")
    table.add_column("Фото", justify="right", style="green")

    counts: dict[str, int] = {}
    for item in results.values():
        cat = item["category"]
        counts[cat] = counts.get(cat, 0) + 1

    for cat in categories + [FALLBACK_CATEGORY]:
        if counts.get(cat):
            table.add_row(cat, str(counts[cat]))
    console.print()
    console.print(table)

    if errors:
        console.print(
            f"\n[yellow]⚠ Ошибок при обработке: {len(errors)}[/] "
            "(отнесены к «другое»)"
        )
        for name, err in errors[:5]:
            console.print(f"  [dim]• {name}: {err}[/]")
        if len(errors) > 5:
            console.print(f"  [dim]… и ещё {len(errors) - 5}[/]")

    console.print(f"\n[bold green]✓ Результат сохранён:[/] {output}")


# --- Статистика вызовов Ollama ---------------------------------------------


def build_summary(metrics_per_photo: dict[str, dict], model: str) -> dict:
    """Агрегирует per-photo метрики в сводку по всему прогону."""
    n = len(metrics_per_photo)
    if n == 0:
        return {"model": model, "photos": 0}

    input_tokens = sum(m["input_tokens"] for m in metrics_per_photo.values())
    output_tokens = sum(m["output_tokens"] for m in metrics_per_photo.values())
    total_ms = sum(m["total_ms"] for m in metrics_per_photo.values())
    eval_ms = sum(m["eval_ms"] for m in metrics_per_photo.values())

    # Средняя скорость генерации по всему прогону: все выходные токены на всё
    # время генерации (устойчивее, чем среднее из пофотных tok_per_sec).
    avg_tok_per_sec = (
        round(output_tokens / eval_ms * 1000, 1) if eval_ms else None
    )

    slowest_path, slowest = max(
        metrics_per_photo.items(), key=lambda kv: kv[1]["total_ms"]
    )

    return {
        "model": model,
        "photos": n,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "ollama_total_ms": round(total_ms, 1),
        "avg_ms_per_photo": round(total_ms / n, 1),
        "avg_tok_per_sec": avg_tok_per_sec,
        "slowest_photo": {
            "path": slowest_path,
            "total_ms": slowest["total_ms"],
        },
    }


def write_stats(
    metrics_per_photo: dict[str, dict], model: str, stats_path: Path
) -> None:
    """Считает сводку, сохраняет stats.json и печатает итоговую таблицу."""
    summary = build_summary(metrics_per_photo, model)

    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"summary": summary, "per_photo": metrics_per_photo},
            f,
            ensure_ascii=False,
            indent=2,
        )

    _print_stats(summary, stats_path)


def _fmt_ms(ms: float) -> str:
    """Форматирует миллисекунды в человекочитаемый вид (с / м с)."""
    seconds = ms / 1000
    if seconds < 60:
        return f"{seconds:.1f} с"
    minutes, sec = divmod(int(seconds), 60)
    return f"{minutes} м {sec} с"


def _print_stats(summary: dict, stats_path: Path) -> None:
    if summary.get("photos", 0) == 0:
        console.print(
            "\n[yellow]Статистика недоступна: ни одного успешного вызова.[/]"
        )
        return

    table = Table(title="Статистика вызовов Ollama", border_style="magenta")
    table.add_column("Метрика", style="bold")
    table.add_column("Значение", justify="right", style="magenta")

    table.add_row("Модель", str(summary["model"]))
    table.add_row("Успешных вызовов", str(summary["photos"]))
    table.add_row("Общее время (Ollama)", _fmt_ms(summary["ollama_total_ms"]))
    table.add_row("Среднее на фото", _fmt_ms(summary["avg_ms_per_photo"]))
    table.add_row("Input токенов", f"{summary['input_tokens']:,}".replace(",", " "))
    table.add_row(
        "Output токенов", f"{summary['output_tokens']:,}".replace(",", " ")
    )
    speed = summary["avg_tok_per_sec"]
    table.add_row("Скорость генерации", f"{speed} ток/с" if speed else "—")
    slowest = summary["slowest_photo"]
    table.add_row(
        "Самое медленное",
        f"{Path(slowest['path']).name} ({_fmt_ms(slowest['total_ms'])})",
    )

    console.print()
    console.print(table)
    console.print(f"[bold green]✓ Статистика сохранена:[/] {stats_path}")


# --- Раскладка фото по каталогам -------------------------------------------


def category_to_dirname(category: str) -> str:
    """
    Превращает название категории в безопасное имя каталога.

    Разделители пути («/», «\\») заменяются на дефис, лишние пробелы
    схлопываются. Например «праздник / вечеринка» → «праздник - вечеринка».
    """
    name = category.replace("/", "-").replace("\\", "-")
    name = " ".join(name.split())
    return name or FALLBACK_CATEGORY


def _unique_target(target: Path) -> Path:
    """Подбирает несуществующее имя, добавляя _1, _2… при коллизии имён."""
    if not target.exists():
        return target
    stem, suffix = target.stem, target.suffix
    i = 1
    while True:
        candidate = target.with_name(f"{stem}_{i}{suffix}")
        if not candidate.exists():
            return candidate
        i += 1


def load_results(path: Path) -> dict:
    """Читает JSON с результатами классификации."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _extract_category(info) -> str:
    """
    Достаёт категорию из записи результата.

    Поддерживает и новый формат {"category": ..., "description": ...},
    и старый, где значением была просто строка-категория.
    """
    if isinstance(info, dict):
        return info.get("category", FALLBACK_CATEGORY)
    return str(info)


def organize_photos(
    results: dict,
    dest_root: Path,
    move: bool = True,
) -> tuple[int, list[tuple[str, str]]]:
    """
    Раскладывает фото по подкаталогам dest_root/<категория> из результатов.

    move=True — переносит файлы, move=False — копирует. Возвращает
    (сколько успешно обработано, список ошибок [(имя, причина)]).
    """
    processed = 0
    errors: list[tuple[str, str]] = []

    for src_str, info in results.items():
        src = Path(src_str)
        category = _extract_category(info)
        if not src.exists():
            errors.append((src.name, "файл не найден"))
            continue

        target_dir = dest_root / category_to_dirname(category)
        target_dir.mkdir(parents=True, exist_ok=True)
        target = _unique_target(target_dir / src.name)
        try:
            if move:
                shutil.move(str(src), str(target))
            else:
                shutil.copy2(str(src), str(target))
            processed += 1
        except Exception as exc:  # noqa: BLE001
            errors.append((src.name, str(exc)))

    return processed, errors


def run_organize(results: dict, dest_root: Path, move: bool) -> None:
    """Запускает раскладку и печатает сводку по каталогам."""
    if not results:
        console.print("[yellow]Нет данных для раскладки.[/]")
        return

    counts: dict[str, int] = {}
    for info in results.values():
        cat = category_to_dirname(_extract_category(info))
        counts[cat] = counts.get(cat, 0) + 1

    verb = "перенос" if move else "копирование"
    console.print(
        Panel(
            f"[bold]Куда:[/] {dest_root}\n"
            f"[bold]Режим:[/] {verb}\n"
            f"[bold]Каталогов:[/] {len(counts)}",
            title="[cyan]Раскладка по каталогам[/]",
            border_style="cyan",
        )
    )

    processed, errors = organize_photos(results, dest_root, move=move)

    table = Table(title="Разложено по каталогам", border_style="cyan")
    table.add_column("Каталог", style="bold")
    table.add_column("Фото", justify="right", style="green")
    for cat in sorted(counts):
        table.add_row(cat, str(counts[cat]))
    console.print()
    console.print(table)

    if errors:
        console.print(f"\n[yellow]⚠ Не удалось обработать: {len(errors)}[/]")
        for name, err in errors[:5]:
            console.print(f"  [dim]• {name}: {err}[/]")
        if len(errors) > 5:
            console.print(f"  [dim]… и ещё {len(errors) - 5}[/]")

    action = "перенесено" if move else "скопировано"
    console.print(f"\n[bold green]✓ Успешно {action}:[/] {processed}")


# --- Интерактивное меню ----------------------------------------------------


def banner() -> None:
    console.print(
        Panel(
            "[bold magenta]PHOTO CLASSIFIER[/]\n"
            "[dim]Классификация фотографий через Ollama VLM[/]",
            border_style="magenta",
            expand=False,
        )
    )


def show_config(cfg: dict) -> None:
    ok, msg = check_connection(cfg["host"])
    status = f"[green]● на связи[/] ([dim]{msg}[/])" if ok else "[red]● недоступен[/]"
    console.print(
        Panel(
            f"[bold]host:[/]  {cfg['host']}   {status}\n"
            f"[bold]model:[/] {cfg['model']}\n"
            f"[bold]категорий:[/] {len(cfg['categories'])}",
            title="[cyan]Текущая конфигурация[/]",
            border_style="cyan",
        )
    )


def edit_categories(cfg: dict) -> None:
    """Интерактивное редактирование списка категорий."""
    while True:
        table = Table(title="Категории", border_style="cyan")
        table.add_column("#", justify="right", style="dim")
        table.add_column("Название", style="bold")
        for i, cat in enumerate(cfg["categories"], 1):
            table.add_row(str(i), cat)
        console.print(table)

        console.print(
            "[cyan]a[/] — добавить   "
            "[cyan]d[/] — удалить   "
            "[cyan]e[/] — изменить   "
            "[cyan]q[/] — назад"
        )
        action = Prompt.ask("Действие", choices=["a", "d", "e", "q"], default="q")

        if action == "q":
            break
        elif action == "a":
            name = Prompt.ask("Новая категория").strip()
            if name:
                cfg["categories"].append(name)
        elif action == "d":
            idx = IntPrompt.ask("Номер для удаления", default=0)
            if 1 <= idx <= len(cfg["categories"]):
                removed = cfg["categories"].pop(idx - 1)
                console.print(f"[yellow]Удалено:[/] {removed}")
        elif action == "e":
            idx = IntPrompt.ask("Номер для изменения", default=0)
            if 1 <= idx <= len(cfg["categories"]):
                new = Prompt.ask(
                    "Новое название", default=cfg["categories"][idx - 1]
                ).strip()
                if new:
                    cfg["categories"][idx - 1] = new

        save_config(cfg)


def edit_connection(cfg: dict) -> None:
    cfg["host"] = normalize_host(
        Prompt.ask("Хост Ollama", default=cfg["host"])
    )
    cfg["model"] = Prompt.ask("Модель", default=cfg["model"])
    save_config(cfg)
    ok, msg = check_connection(cfg["host"])
    if ok:
        console.print(f"[green]✓ Связь есть[/] ([dim]{msg}[/])")
    else:
        console.print(f"[red]✗ Нет связи:[/] {msg}")


def _prompt_organize(results: dict, default_dest: Path) -> None:
    """Спрашивает параметры раскладки и запускает её."""
    dest_raw = Prompt.ask(
        "Каталог назначения (внутри создадутся папки-категории)",
        default=str(default_dest),
    ).strip().strip('"')
    dest_root = Path(dest_raw).expanduser()
    move = Confirm.ask(
        "Переносить файлы? (нет — копировать)", default=True
    )
    run_organize(results, dest_root, move=move)


def interactive_menu(cfg: dict) -> None:
    while True:
        banner()
        show_config(cfg)
        console.print(
            "\n[bold]Меню:[/]\n"
            "  [cyan]1[/] — Классифицировать каталог\n"
            "  [cyan]2[/] — Разложить фото по папкам (из result.json)\n"
            "  [cyan]3[/] — Настроить категории\n"
            "  [cyan]4[/] — Настроить подключение (host / model)\n"
            "  [cyan]5[/] — Выход"
        )
        choice = Prompt.ask(
            "Выбор", choices=["1", "2", "3", "4", "5"], default="1"
        )

        if choice == "1":
            raw = Prompt.ask("Путь к каталогу с фотографиями").strip().strip('"')
            directory = Path(raw).expanduser()
            if not directory.is_dir():
                console.print(f"[red]Каталог не найден:[/] {directory}")
                continue
            recursive = Confirm.ask("Искать во вложенных папках?", default=False)
            out_raw = Prompt.ask("Файл результата", default="result.json").strip()
            results = run_classification(
                cfg, directory, recursive, Path(out_raw).expanduser()
            )
            if results and Confirm.ask(
                "\nРазложить фото по папкам-категориям?", default=False
            ):
                _prompt_organize(results, directory)
            console.print()
            Prompt.ask("[dim]Enter — продолжить[/]", default="")
        elif choice == "2":
            res_raw = Prompt.ask(
                "Файл с результатами классификации", default="result.json"
            ).strip().strip('"')
            res_path = Path(res_raw).expanduser()
            if not res_path.is_file():
                console.print(f"[red]Файл не найден:[/] {res_path}")
                continue
            try:
                results = load_results(res_path)
            except Exception as exc:  # noqa: BLE001
                console.print(f"[red]Не удалось прочитать JSON:[/] {exc}")
                continue
            _prompt_organize(results, Path.cwd())
            console.print()
            Prompt.ask("[dim]Enter — продолжить[/]", default="")
        elif choice == "3":
            edit_categories(cfg)
        elif choice == "4":
            edit_connection(cfg)
        elif choice == "5":
            console.print("[magenta]Пока![/]")
            break


# --- Точка входа -----------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Классификация фотографий по категориям через Ollama VLM."
    )
    parser.add_argument(
        "directory",
        nargs="?",
        help="Каталог с фотографиями. Без него откроется интерактивное меню.",
    )
    parser.add_argument(
        "-o", "--output", default="result.json", help="JSON-файл с результатом."
    )
    parser.add_argument(
        "--stats",
        help="JSON-файл со статистикой вызовов "
        "(по умолчанию — <output>_stats.json).",
    )
    parser.add_argument(
        "-r", "--recursive", action="store_true", help="Искать во вложенных папках."
    )
    parser.add_argument(
        "--organize",
        action="store_true",
        help="После классификации разложить фото по папкам-категориям.",
    )
    parser.add_argument(
        "--dest",
        help="Каталог назначения для раскладки (по умолчанию — исходный каталог).",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="При раскладке копировать файлы, а не переносить.",
    )
    args = parser.parse_args()

    cfg = load_config()

    if args.directory is None:
        try:
            interactive_menu(cfg)
        except (KeyboardInterrupt, EOFError):
            console.print("\n[magenta]Прервано.[/]")
        return

    directory = Path(args.directory).expanduser()
    if not directory.is_dir():
        console.print(f"[red]Каталог не найден:[/] {directory}")
        sys.exit(1)
    stats_output = Path(args.stats).expanduser() if args.stats else None
    results = run_classification(
        cfg,
        directory,
        args.recursive,
        Path(args.output).expanduser(),
        stats_output=stats_output,
    )

    if args.organize and results:
        dest_root = Path(args.dest).expanduser() if args.dest else directory
        run_organize(results, dest_root, move=not args.copy)


if __name__ == "__main__":
    main()
