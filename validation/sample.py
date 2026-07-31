#!/usr/bin/env python3
"""
Готовит выборку фото для ручной валидации классификатора.

Читает разложенные каталоги data/<категория>/, берёт из каждой случайную
подвыборку и пишет sample.tsv (path, category, description) и categories.tsv
(индекс, категория) — их дальше читают web.py и ai_review.py.

Использование:
    ./sample.py                      — по 20 фото из каждой категории
    ./sample.py -n 50                — по 50 из каждой
    ./sample.py -n 30 --seed 7
    ./sample.py -c "в городе" -c еда  — только указанные категории (подстрока)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
FALLBACK_CATEGORY = "другое"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".gif", ".bmp", ".tiff"}


def category_to_dirname(category: str) -> str:
    """То же преобразование, что и в photo_classifier.py."""
    name = category.replace("/", "-").replace("\\", "-")
    return " ".join(name.split()) or FALLBACK_CATEGORY


def load_categories(config_path: Path) -> list[str]:
    """Читает список категорий из config.yaml без внешних зависимостей."""
    categories: list[str] = []
    in_block = False
    for line in config_path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^categories\s*:", line):
            in_block = True
            continue
        if in_block:
            m = re.match(r"^\s*-\s+(.*\S)\s*$", line)
            if m:
                categories.append(m.group(1).strip().strip("\"'"))
            elif line.strip() and not line.startswith((" ", "\t", "-")):
                break
    if FALLBACK_CATEGORY not in categories:
        categories.append(FALLBACK_CATEGORY)
    return categories


def load_descriptions(results_path: Path) -> dict[str, str]:
    """Мапа «имя файла → описание» из result.json (пути там дореорганизационные)."""
    if not results_path.exists():
        return {}
    try:
        data = json.loads(results_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    out: dict[str, str] = {}
    for src, info in data.items():
        if isinstance(info, dict):
            desc = info.get("description", "")
        else:
            desc = ""
        out.setdefault(Path(src).name, desc)
    return out


def description_for(path: Path, descriptions: dict[str, str]) -> str:
    """Ищет описание по имени файла, учитывая суффиксы _1, _2 от коллизий имён."""
    if path.name in descriptions:
        return descriptions[path.name]
    stripped = re.sub(r"_\d+$", "", path.stem) + path.suffix
    return descriptions.get(stripped, "")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Формирует выборку фото для ручной валидации.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-n", "--per-category", type=int, default=20,
                        help="сколько фото брать из каждой категории (по умолчанию 20)")
    parser.add_argument("--seed", type=int, default=42, help="сид случайной выборки")
    parser.add_argument("-c", "--category", action="append", default=[],
                        help="ограничить категории (подстрока, можно повторять)")
    parser.add_argument("--data", type=Path, default=ROOT / "data",
                        help="корень с разложенными каталогами (по умолчанию data/)")
    parser.add_argument("--out", type=Path, default=HERE / "sample.tsv",
                        help="куда писать выборку (по умолчанию validation/sample.tsv)")
    args = parser.parse_args()

    categories = load_categories(ROOT / "config.yaml")
    if args.category:
        needles = [c.lower() for c in args.category]
        categories = [c for c in categories
                      if any(n in c.lower() for n in needles)]
        if not categories:
            print("Ни одна категория не подошла под фильтр.", file=sys.stderr)
            return 1

    descriptions = load_descriptions(ROOT / "result.json")
    rng = random.Random(args.seed)

    rows: list[tuple[str, str, str]] = []
    empty: list[str] = []
    for category in categories:
        directory = args.data / category_to_dirname(category)
        if not directory.is_dir():
            empty.append(category)
            continue
        files = sorted(p for p in directory.iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            empty.append(category)
            continue
        picked = rng.sample(files, min(args.per_category, len(files)))
        picked.sort()
        for path in picked:
            desc = description_for(path, descriptions).replace("\t", " ").replace("\n", " ")
            rows.append((str(path.relative_to(ROOT)), category, desc))
        print(f"  {category}: {len(picked)} из {len(files)}")

    if not rows:
        print("Нечего валидировать: не найдено ни одного файла.", file=sys.stderr)
        return 1

    with args.out.open("w", encoding="utf-8") as f:
        f.write("path\tcategory\tdescription\n")
        for row in rows:
            f.write("\t".join(row) + "\n")

    # Нумерация с 1; в web.py категориям 1..9 отвечают одноимённые клавиши,
    # десятой — клавиша 0, остальным (если категорий больше) — ввод номера.
    cats_path = args.out.parent / "categories.tsv"
    with cats_path.open("w", encoding="utf-8") as f:
        for i, category in enumerate(categories, start=1):
            f.write(f"{i}\t{category}\n")

    if empty:
        print(f"\nПустые/отсутствующие каталоги: {', '.join(empty)}")
    print(f"\nВыборка: {len(rows)} фото → {args.out}")
    print(f"Категории: {len(categories)} → {cats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
