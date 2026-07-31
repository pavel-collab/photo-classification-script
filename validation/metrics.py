#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "matplotlib",
# ]
# ///
"""
Считает метрики классификатора по результатам ручной валидации (results.tsv).

Использование:
    ./metrics.py               — сводка в терминал
    ./metrics.py --json m.json — дополнительно выгрузить метрики в JSON
    ./metrics.py --no-matrix   — без матрицы ошибок
    uv run metrics.py --plots  — плюс графики в PNG (нужен matplotlib)

Важно про интерпретацию: выборка стратифицирована по ПРЕДСКАЗАННОЙ категории
(из каждого каталога взято поровну), поэтому precision по категории оценивается
честно, а recall и общая accuracy смещены — их стоит читать как метрики по
выборке, а не по всему архиву. Взвешенная accuracy (по размеру каталогов)
пересчитывается автоматически, если рядом есть каталоги data/<категория>.

Сводка в терминал работает на чистой стандартной библиотеке. matplotlib нужен
только для --plots и подтягивается лениво, поэтому обычный прогон остаётся без
внешних зависимостей.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FALLBACK_CATEGORY = "другое"

BOLD, DIM, GREEN, RED, CYAN, RESET = "\033[1m", "\033[2m", "\033[32m", "\033[31m", "\033[36m", "\033[0m"

# Палитра графиков. Два цвета серий (precision, recall) проверены на различимость
# при дальтонизме; F1 на графики не выносится — он производный от этих двух и
# остаётся в таблице терминала и в JSON.
SURFACE = "#fcfcfb"      # фон полотна
PAGE = "#f9f9f7"         # фон фигуры и «нет данных» в матрице
INK = "#0b0b0b"          # основной текст
INK_2 = "#52514e"        # подписи значений
MUTED = "#898781"        # оси, примечания
GRIDLINE = "#e1e0d9"
AXIS = "#c3c2b7"
PRECISION_COLOR = "#2a78d6"
RECALL_COLOR = "#eb6834"
# Одна синяя шкала, светлое → тёмное: чем больше доля, тем темнее ячейка матрицы.
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
             "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]


def category_to_dirname(category: str) -> str:
    name = category.replace("/", "-").replace("\\", "-")
    return " ".join(name.split()) or FALLBACK_CATEGORY


def read_results(path: Path) -> list[dict]:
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


def read_categories(path: Path) -> list[str]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            out.append(line.split("\t", 1)[1].strip())
    return out


def dir_sizes(categories: list[str]) -> dict[str, int]:
    """Сколько фото классификатор реально положил в каждый каталог."""
    sizes = {}
    for category in categories:
        directory = ROOT / "data" / category_to_dirname(category)
        if directory.is_dir():
            sizes[category] = sum(1 for p in directory.iterdir() if p.is_file())
    return sizes


def bar(value: float, width: int = 20) -> str:
    filled = round(value * width)
    return "█" * filled + "·" * (width - filled)


def print_comparison(rows: list[dict], other_path: Path) -> dict | None:
    """
    Сравнивает две независимые разметки одной выборки.

    Согласие двух проверяющих — это оценка того, насколько вообще устойчива
    ручная валидация: если люди (или человек и модель) расходятся на 20%,
    точность классификатора нельзя мерить точнее этой величины.
    """
    if not other_path.exists():
        print(f"\n{RED}Нет файла для сравнения: {other_path}{RESET}")
        return None

    mine = {r["path"]: r for r in rows}
    theirs = {r["path"]: r for r in read_results(other_path)}
    common = [p for p in mine if p in theirs]

    print(f"\n{BOLD}Сравнение с {other_path.name}{RESET}")
    if not common:
        print(f"  {DIM}Пересечения нет: размечены разные фото.{RESET}")
        return None

    agree = [p for p in common if mine[p]["verdict"] == theirs[p]["verdict"]]
    rate = len(agree) / len(common)
    print(f"  Общих фото: {len(common)}   согласие: {BOLD}{rate:.1%}{RESET}  {bar(rate)}")

    both_bad_same = sum(
        1 for p in common
        if mine[p]["verdict"] == theirs[p]["verdict"] == "bad"
        and mine[p].get("true_category") and mine[p].get("true_category") == theirs[p].get("true_category")
    )
    both_bad = sum(1 for p in common if mine[p]["verdict"] == theirs[p]["verdict"] == "bad")
    if both_bad:
        print(f"  {DIM}Из {both_bad} общих ошибок в {both_bad_same} совпала и истинная категория.{RESET}")

    disagreements = [p for p in common if mine[p]["verdict"] != theirs[p]["verdict"]]
    if disagreements:
        print(f"\n  {BOLD}Расхождения ({len(disagreements)}){RESET} "
              f"{DIM}— их стоит пересмотреть глазами{RESET}")
        def mark(row: dict) -> str:
            if row["verdict"] == "ok":
                return f"{GREEN}верно{RESET}"
            true = row.get("true_category", "")
            return f"{RED}неверно{RESET}" + (f" → {CYAN}{true}{RESET}" if true else "")

        for path in disagreements[:20]:
            a, b = mine[path], theirs[path]
            print(f"    {path}  {DIM}(классификатор: {a['category']}){RESET}")
            print(f"      эта разметка: {mark(a)}       {other_path.name}: {mark(b)}")
        if len(disagreements) > 20:
            print(f"    {DIM}…и ещё {len(disagreements) - 20}{RESET}")

    # Согласие по категориям — по той, что выдал классификатор: обе разметки
    # видели одно и то же предсказание, поэтому такое разбиение общее для них.
    by_category: dict[str, dict] = {}
    for path in common:
        cell = by_category.setdefault(mine[path]["category"], {"common": 0, "agree": 0})
        cell["common"] += 1
        if mine[path]["verdict"] == theirs[path]["verdict"]:
            cell["agree"] += 1
    for cell in by_category.values():
        cell["agreement"] = cell["agree"] / cell["common"]

    return {"common": len(common), "agreement": rate,
            "disagreements": disagreements,
            "per_category": by_category,
            "file_name": other_path.name}


def _figure(plt, width: float, height: float):
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    fig.patch.set_facecolor(PAGE)
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    return fig, ax


def _frame(fig, title: str, subtitle: str, note: str = "") -> None:
    """
    Заголовок, подзаголовок и примечание — по левому краю фигуры.

    Не по левому краю осей: у горизонтальных баров подписи категорий отжимают
    ось далеко вправо, и заголовок при ней читается как центрированный, а
    длинный подзаголовок вылезает за пределы картинки.
    """
    height = fig.get_size_inches()[1]
    top = (0.42 if subtitle else 0.28) / height
    bottom = (0.14 + 0.15 * (note.count("\n") + 1)) / height if note else 0.0

    fig.text(0.012, 1 - 0.13 / height, title, ha="left", va="top",
             fontsize=13, fontweight="semibold", color=INK)
    if subtitle:
        fig.text(0.012, 1 - 0.36 / height, subtitle, ha="left", va="top",
                 fontsize=9, color=MUTED)
    if note:
        fig.text(0.012, 0.08 / height, note, ha="left", va="bottom",
                 fontsize=8, color=MUTED, linespacing=1.5)

    fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - bottom - top))


def _share_axis(ax) -> None:
    """Ось долей 0–100% с тонкой сеткой, уходящей за марки."""
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.xaxis.grid(True, color=GRIDLINE, linewidth=1)
    ax.set_axisbelow(True)


def plot_confusion(plt, np, path, used, matrix, per_category, subtitle):
    """
    Матрица ошибок: цвет — доля от истинной категории, число — сколько фото.

    Цветом идёт именно доля, а не количество: категории представлены в выборке
    поровну по предсказанию, но не по истине, и абсолютные числа в строках с
    разным размером сравнивать нельзя.
    """
    from matplotlib.colors import LinearSegmentedColormap

    n = len(used)
    counts = np.array([[matrix[t].get(p, 0) for p in used] for t in used], dtype=float)
    row_totals = counts.sum(axis=1)
    with np.errstate(invalid="ignore"):
        frac = np.where(row_totals[:, None] > 0, counts / row_totals[:, None], np.nan)

    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    cmap.set_under(SURFACE)   # ноль не красим — пусто читается быстрее нуля
    cmap.set_bad(PAGE)        # строка без фото этой истинной категории

    fig, ax = _figure(plt, 3.6 + 0.62 * n, 2.6 + 0.52 * n)
    im = ax.imshow(frac, cmap=cmap, vmin=1e-9, vmax=1.0)

    ax.set_xticks(range(n), labels=[c for c in used], rotation=35, ha="right")
    ax.set_yticks(range(n), labels=[
        f"{c}  ({int(row_totals[i])})" if row_totals[i] else f"{c}  (—)"
        for i, c in enumerate(used)])
    ax.set_xlabel("что выдал классификатор", color=INK_2, fontsize=10, labelpad=10)
    ax.set_ylabel("истинная категория  (фото в выборке)", color=INK_2, fontsize=10, labelpad=10)

    # Разделяет ячейки цветом полотна — рамок вокруг ячеек нет.
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)

    for i in range(n):
        for j in range(n):
            value = counts[i][j]
            if not value:
                continue
            share = frac[i][j]
            ax.text(j, i, f"{int(value)}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if share >= 0.55 else INK)

    bar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    bar.set_label("доля фото истинной категории", color=INK_2, fontsize=9)
    bar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    bar.ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    bar.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    bar.outline.set_visible(False)

    _frame(fig, "Матрица ошибок", subtitle,
           "Пустая ячейка — ни одного фото. Число в ячейке — сколько фото, "
           "цвет — какую долю строки они составляют.")
    fig.savefig(path, dpi=200, facecolor=PAGE)
    plt.close(fig)
    return path


def plot_per_category(plt, np, path, per_category, subtitle):
    """Precision и recall по категориям, отсортированные по precision."""
    items = [(c, m) for c, m in per_category.items()
             if m["n_predicted"] or m["n_true_in_sample"]]
    items.sort(key=lambda x: (x[1]["precision"] is None, x[1]["precision"] or 0))

    labels = [c for c, _ in items]
    y = np.arange(len(items))
    height = 0.34   # два бара в слоте шириной 1 — между парами остаётся воздух

    fig, ax = _figure(plt, 9.5, 1.9 + 0.52 * len(items))
    ax.barh(y + height / 2 + 0.02, [m["precision"] or 0 for _, m in items],
            height=height, color=PRECISION_COLOR, label="precision")
    ax.barh(y - height / 2 - 0.02, [m["recall"] or 0 for _, m in items],
            height=height, color=RECALL_COLOR, label="recall")

    # Подписываются только значения precision: он честен на этой выборке,
    # а число у каждого бара превратило бы график в таблицу.
    for i, (_, m) in enumerate(items):
        if m["precision"] is None:
            continue
        ax.annotate(f"{m['precision']:.0%}", xy=(m["precision"], i + height / 2 + 0.02),
                    xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK_2)

    ax.set_yticks(y, labels=[
        f"{c}   n={per_category[c]['n_predicted']}" for c in labels], fontsize=10)
    ax.tick_params(axis="y", labelcolor=INK)
    _share_axis(ax)
    ax.set_ylim(-0.7, len(items) - 0.3)

    legend = ax.legend(loc="lower right", bbox_to_anchor=(1, 1.005),
                       frameon=False, fontsize=9, ncols=2)
    for text in legend.get_texts():
        text.set_color(INK_2)

    _frame(fig, "Precision и recall по категориям", subtitle,
           "n — сколько фото этой категории проверено.\n"
           "Precision честен: фото в каталогах отбирались случайно.\n"
           "Recall смещён — выборка стратифицирована по предсказанию, "
           "и редкие категории представлены в ней сильнее, чем в архиве.")
    fig.savefig(path, dpi=200, facecolor=PAGE)
    plt.close(fig)
    return path


def plot_confusions(plt, np, path, matrix, subtitle, limit=12):
    """Частые путаницы: какие пары категорий классификатор смешивает."""
    errors = [(t, p, n) for t, row in matrix.items() for p, n in row.items() if t != p]
    if not errors:
        return None
    errors.sort(key=lambda x: x[2])
    errors = errors[-limit:]

    y = np.arange(len(errors))
    fig, ax = _figure(plt, 9.5, 1.9 + 0.34 * len(errors))
    ax.barh(y, [n for _, _, n in errors], height=0.55, color=PRECISION_COLOR)
    for i, (_, _, n) in enumerate(errors):
        ax.annotate(str(n), xy=(n, i), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK_2)

    ax.set_yticks(y, labels=[f"{t}  →  {p}" for t, p, _ in errors], fontsize=10)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("фото", color=INK_2, fontsize=10)
    ax.xaxis.grid(True, color=GRIDLINE, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(n for _, _, n in errors) * 1.12)
    ax.margins(y=0.02)

    _frame(fig, "Частые путаницы", subtitle,
           "Слева — куда фото относится на самом деле, справа — куда его положил классификатор.")
    fig.savefig(path, dpi=200, facecolor=PAGE)
    plt.close(fig)
    return path


def plot_agreement(plt, np, path, comparison, subtitle):
    """Согласие двух разметок — потолок точности, с которой вообще можно мерить."""
    per_category = comparison["per_category"]
    items = [(c, v) for c, v in per_category.items() if v["common"]]
    if not items:
        return None
    items.sort(key=lambda x: x[1]["agreement"])

    y = np.arange(len(items))
    fig, ax = _figure(plt, 9.5, 2.1 + 0.42 * len(items))
    ax.barh(y, [v["agreement"] for _, v in items], height=0.55, color=PRECISION_COLOR)
    for i, (_, v) in enumerate(items):
        ax.annotate(f"{v['agreement']:.0%}", xy=(v["agreement"], i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK_2)

    ax.set_yticks(y, labels=[f"{c}   n={v['common']}" for c, v in items], fontsize=10)
    ax.tick_params(axis="y", labelcolor=INK)
    _share_axis(ax)
    ax.set_ylim(-0.7, len(items) - 0.4)

    overall = comparison["agreement"]
    ax.axvline(overall, color=AXIS, linewidth=1)
    ax.annotate(f"в среднем {overall:.0%}", xy=(overall, len(items) - 0.6),
                xytext=(6, 0), textcoords="offset points",
                fontsize=9, color=INK_2, va="center")

    _frame(fig, "Согласие двух разметок", subtitle,
           "Точность классификатора нельзя измерить точнее, чем сходятся между собой "
           "две независимые разметки.\n"
           "Категории внизу списка — там, где стоит пересмотреть спорные фото глазами.")
    fig.savefig(path, dpi=200, facecolor=PAGE)
    plt.close(fig)
    return path


def build_plots(out_dir: Path, *, used: list[str], per_category: dict, matrix: dict,
                total: int, accuracy: float, weighted: float | None,
                source_name: str, comparison: dict | None) -> list[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print(f"\n{RED}Для --plots нужен matplotlib.{RESET} "
              f"Запустите {BOLD}uv run metrics.py --plots{RESET} — зависимость объявлена "
              f"в шапке файла и поставится сама.", file=sys.stderr)
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    subtitle = f"{source_name} · проверено {total} фото · accuracy по выборке {accuracy:.0%}"
    if weighted is not None:
        subtitle += f" · с поправкой на размер каталогов {weighted:.0%}"

    written = []
    if used:
        written.append(plot_confusion(plt, np, out_dir / "confusion-matrix.png",
                                      used, matrix, per_category, subtitle))
    written.append(plot_per_category(plt, np, out_dir / "per-category.png",
                                     per_category, subtitle))
    confusions = plot_confusions(plt, np, out_dir / "confusions.png", matrix, subtitle)
    if confusions:
        written.append(confusions)
    if comparison:
        agreement = plot_agreement(plt, np, out_dir / "agreement.png", comparison,
                                   f"{source_name} против {comparison['file_name']} · "
                                   f"общих фото {comparison['common']}")
        if agreement:
            written.append(agreement)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Метрики по результатам ручной валидации.")
    parser.add_argument("--results", type=Path, default=HERE / "results.tsv")
    parser.add_argument("--json", type=Path, default=None, help="выгрузить метрики в JSON")
    parser.add_argument("--no-matrix", action="store_true",
                        help="не печатать матрицу ошибок в терминал (на графики не влияет)")
    parser.add_argument("--compare", type=Path, default=None,
                        help="вторая разметка (например results_ai.tsv) — показать расхождения")
    parser.add_argument("--plots", type=Path, nargs="?", const=HERE / "plots", default=None,
                        metavar="DIR", help="построить графики в PNG (по умолчанию в plots/)")
    args = parser.parse_args()

    if not args.results.exists():
        print(f"Нет файла {args.results}. Сначала разметьте выборку: ./web.py", file=sys.stderr)
        return 1

    rows = read_results(args.results)
    if not rows:
        print("В results.tsv нет оценок.", file=sys.stderr)
        return 1

    categories = read_categories(HERE / "categories.tsv")
    seen = [r["category"] for r in rows] + [r.get("true_category", "") for r in rows]
    for c in seen:
        if c and c not in categories:
            categories.append(c)

    predicted = Counter()          # сколько проверено фото с этой предсказанной категорией
    correct = Counter()            # из них верных
    true_total = Counter()         # сколько фото на самом деле этой категории (среди размеченных)
    true_found = Counter()         # из них найдено классификатором
    matrix: dict[str, Counter] = defaultdict(Counter)
    unknown_true = 0

    for row in rows:
        pred = row["category"]
        verdict = row["verdict"]
        true = row.get("true_category", "").strip()
        predicted[pred] += 1
        if verdict == "ok":
            correct[pred] += 1
            true = true or pred
        if true:
            true_total[true] += 1
            matrix[true][pred] += 1
            if verdict == "ok":
                true_found[true] += 1
        else:
            unknown_true += 1

    total = sum(predicted.values())
    total_correct = sum(correct.values())
    accuracy = total_correct / total if total else 0.0

    print(f"\n{BOLD}Валидация классификатора{RESET}  {DIM}({args.results.name}){RESET}")
    print(f"Проверено фото: {BOLD}{total}{RESET}   "
          f"верно: {GREEN}{total_correct}{RESET}   ошибок: {RED}{total - total_correct}{RESET}")
    print(f"Accuracy по выборке: {BOLD}{accuracy:.1%}{RESET}  {bar(accuracy)}")
    if unknown_true:
        print(f"{DIM}У {unknown_true} ошибок не указана истинная категория — "
              f"они не входят в recall и матрицу.{RESET}")

    # Взвешенная accuracy: precision каждой категории × её доля в архиве.
    sizes = dir_sizes(categories)
    weighted = None
    if sizes:
        covered = {c: n for c, n in sizes.items() if predicted.get(c)}
        denom = sum(covered.values())
        if denom:
            weighted = sum(
                (correct[c] / predicted[c]) * n for c, n in covered.items()
            ) / denom
            print(f"Accuracy с поправкой на размер каталогов: {BOLD}{weighted:.1%}{RESET}  {bar(weighted)}")

    per_category = {}
    print(f"\n{BOLD}По категориям{RESET}  "
          f"{DIM}precision — доля верных среди отнесённых сюда; "
          f"recall — доля найденных из тех, что сюда относятся{RESET}\n")
    header = f"  {'категория':<26}{'n':>4}  {'precision':>10}  {'recall':>8}  {'F1':>6}"
    print(BOLD + header + RESET)
    for category in categories:
        n = predicted.get(category, 0)
        tp = correct.get(category, 0)
        prec = tp / n if n else None
        rec_denom = true_total.get(category, 0)
        rec = true_found.get(category, 0) / rec_denom if rec_denom else None
        f1 = (2 * prec * rec / (prec + rec)) if prec and rec else None
        per_category[category] = {
            "n_predicted": n,
            "n_correct": tp,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "n_true_in_sample": rec_denom,
            "dir_size": sizes.get(category),
        }
        if not n and not rec_denom:
            continue
        if prec is None:
            prec_cell = f"{'—':>10}"
        else:
            color = GREEN if prec >= 0.8 else RED if prec < 0.5 else ""
            prec_cell = f"{color}{prec:>10.0%}{RESET if color else ''}"
        rec_cell = f"{rec:>8.0%}" if rec is not None else f"{'—':>8}"
        f1_cell = f"{f1:>6.2f}" if f1 is not None else f"{'—':>6}"
        print(f"  {category:<26}{n:>4}  {prec_cell}  {rec_cell}  {f1_cell}")

    used = [c for c in categories if true_total.get(c) or predicted.get(c)] if matrix else []

    if not args.no_matrix and matrix:
        print(f"\n{BOLD}Матрица ошибок{RESET}  {DIM}строка — истинная категория, "
              f"столбец — что выдал классификатор{RESET}\n")
        width = max((len(c) for c in used), default=10)
        head = "  " + " " * width + " " + " ".join(f"{i + 1:>4}" for i in range(len(used)))
        print(DIM + head + RESET)
        for i, true_cat in enumerate(used, start=1):
            cells = []
            for pred_cat in used:
                v = matrix[true_cat].get(pred_cat, 0)
                if not v:
                    cells.append(f"{DIM}{'·':>4}{RESET}")
                elif true_cat == pred_cat:
                    cells.append(f"{GREEN}{v:>4}{RESET}")
                else:
                    cells.append(f"{RED}{v:>4}{RESET}")
            print(f"{i:>2}{CYAN}{true_cat:<{width}}{RESET} " + " ".join(cells))

        errors = [(t, p, n) for t, row in matrix.items() for p, n in row.items() if t != p]
        errors.sort(key=lambda x: -x[2])
        if errors:
            print(f"\n{BOLD}Частые путаницы{RESET}")
            for true_cat, pred_cat, n in errors[:8]:
                print(f"  {n:>3}×  {CYAN}{true_cat}{RESET} {DIM}→{RESET} {RED}{pred_cat}{RESET}")

    comparison = None
    if args.compare:
        comparison = print_comparison(rows, args.compare)

    if args.plots is not None:
        written = build_plots(
            args.plots,
            used=used,
            per_category=per_category,
            matrix=matrix,
            total=total,
            accuracy=accuracy,
            weighted=weighted,
            source_name=args.results.name,
            comparison=comparison,
        )
        if written:
            print(f"\n{BOLD}Графики{RESET}  {DIM}{args.plots}{RESET}")
            for path in written:
                print(f"  {path.name}")

    if args.json:
        payload = {
            "total": total,
            "correct": total_correct,
            "accuracy": accuracy,
            "accuracy_weighted": weighted,
            "unknown_true_category": unknown_true,
            "per_category": per_category,
            "confusion_matrix": {t: dict(row) for t, row in matrix.items()},
        }
        if comparison:
            payload["comparison"] = {
                "file": str(args.compare),
                "common": comparison["common"],
                "agreement": comparison["agreement"],
                "disagreements": comparison["disagreements"],
                "per_category": comparison["per_category"],
            }
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nМетрики сохранены: {args.json}")

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
