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


def classify_image(
    host: str, model: str, image_path: Path, categories: list[str], timeout: float
) -> tuple[str, str]:
    """
    Отправляет одно фото в Ollama и возвращает (категория, описание).

    Категорию модель обязана выбрать из enum (categories + «другое») — это
    гарантирует, что ответ всегда попадёт в один из известных классов.
    Описание — короткая (одна строка) характеристика содержимого снимка.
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
    content = r.json()["message"]["content"]
    data = json.loads(content)

    category = data.get("category", FALLBACK_CATEGORY)
    if category not in allowed:
        category = FALLBACK_CATEGORY
    # Описание сворачиваем в одну строку на случай, если модель вернёт перенос.
    description = " ".join(str(data.get("description", "")).split())
    return category, description


# --- Сбор файлов и запуск классификации ------------------------------------


def collect_images(directory: Path, recursive: bool) -> list[Path]:
    walker = directory.rglob("*") if recursive else directory.glob("*")
    return sorted(p for p in walker if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def run_classification(
    cfg: dict, directory: Path, recursive: bool, output: Path
) -> None:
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
        return
    console.print(f"[green]✓ Ollama на связи[/] ([dim]{msg}[/])")

    images = collect_images(directory, recursive)
    if not images:
        console.print(f"[yellow]В каталоге не найдено изображений[/] ({directory})")
        return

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
                category, description = classify_image(
                    host, model, img, categories, timeout=120
                )
                results[str(img)] = {
                    "category": category,
                    "description": description,
                }
            except Exception as exc:  # noqa: BLE001
                results[str(img)] = {"category": FALLBACK_CATEGORY, "description": ""}
                errors.append((img.name, str(exc)))
            progress.advance(task)

    with output.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    _print_summary(results, categories, errors, output)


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


def interactive_menu(cfg: dict) -> None:
    while True:
        banner()
        show_config(cfg)
        console.print(
            "\n[bold]Меню:[/]\n"
            "  [cyan]1[/] — Классифицировать каталог\n"
            "  [cyan]2[/] — Настроить категории\n"
            "  [cyan]3[/] — Настроить подключение (host / model)\n"
            "  [cyan]4[/] — Выход"
        )
        choice = Prompt.ask("Выбор", choices=["1", "2", "3", "4"], default="1")

        if choice == "1":
            raw = Prompt.ask("Путь к каталогу с фотографиями").strip().strip('"')
            directory = Path(raw).expanduser()
            if not directory.is_dir():
                console.print(f"[red]Каталог не найден:[/] {directory}")
                continue
            recursive = Confirm.ask("Искать во вложенных папках?", default=False)
            out_raw = Prompt.ask("Файл результата", default="result.json").strip()
            run_classification(cfg, directory, recursive, Path(out_raw).expanduser())
            console.print()
            Prompt.ask("[dim]Enter — продолжить[/]", default="")
        elif choice == "2":
            edit_categories(cfg)
        elif choice == "3":
            edit_connection(cfg)
        elif choice == "4":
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
        "-r", "--recursive", action="store_true", help="Искать во вложенных папках."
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
    run_classification(cfg, directory, args.recursive, Path(args.output).expanduser())


if __name__ == "__main__":
    main()
