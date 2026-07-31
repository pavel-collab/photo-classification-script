#!/usr/bin/env python3
"""
Веб-интерфейс для ручной валидации классификатора.

Поднимает локальный сервер (только стандартная библиотека), открывает браузер
и показывает фото из sample.tsv в полном качестве вместе с категорией, которую
присвоил классификатор. Вердикты сразу пишутся в results.tsv — тот же формат,
который читает metrics.py.

Использование:
    ./web.py                       — открыть браузер и размечать
    ./web.py --port 8800
    ./web.py --results results_ai.tsv   — писать в другой файл
    ./web.py --host 0.0.0.0        — открыть доступ с телефона в локальной сети
    ./web.py --no-browser          — не открывать браузер автоматически

Клавиши в браузере: пробел или → — верно, x — неверно, цифра — верная
категория, ← — вернуться и переголосовать, s — пропустить, d — описание.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = HERE / ".cache"
PREVIEW_PX = 1600  # по этой стороне ужимаем фото для показа; оригинал доступен по ссылке

PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Валидация классификатора</title>
<style>
  :root {
    --bg: #f6f6f4; --fg: #1a1a1a; --dim: #6b6b6b; --line: #dcdcd8;
    --ok: #1f8a4c; --bad: #c33c3c; --accent: #2f6fd0; --card: #ffffff;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #17181a; --fg: #ececec; --dim: #9a9a9a; --line: #2e3033;
      --ok: #4ec27d; --bad: #ef6b6b; --accent: #6ea8f5; --card: #202225;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--fg);
    font: 15px/1.45 -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif;
    height: 100dvh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap;
    padding: 10px 16px; border-bottom: 1px solid var(--line);
  }
  .counter { color: var(--dim); font-variant-numeric: tabular-nums; }
  .category { font-size: 20px; font-weight: 600; }
  .score { margin-left: auto; color: var(--dim); font-variant-numeric: tabular-nums; }
  .score b.ok { color: var(--ok); } .score b.bad { color: var(--bad); }
  .bar { height: 3px; background: var(--line); }
  .bar > i { display: block; height: 100%; background: var(--accent); transition: width .15s; }
  main {
    flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center;
    padding: 12px; position: relative;
  }
  main img {
    max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 6px;
    background: var(--card); box-shadow: 0 1px 10px rgba(0,0,0,.18);
  }
  .desc {
    position: absolute; left: 50%; bottom: 14px; transform: translateX(-50%);
    max-width: min(760px, 92%); padding: 8px 14px; border-radius: 8px;
    background: rgba(0,0,0,.72); color: #fff; font-size: 14px; text-align: center;
  }
  footer { border-top: 1px solid var(--line); padding: 10px 16px 14px; }
  .buttons { display: flex; gap: 10px; flex-wrap: wrap; }
  button {
    font: inherit; padding: 10px 16px; border-radius: 8px; cursor: pointer;
    border: 1px solid var(--line); background: var(--card); color: var(--fg);
  }
  button:hover { border-color: var(--accent); }
  button.ok { border-color: var(--ok); color: var(--ok); font-weight: 600; }
  button.bad { border-color: var(--bad); color: var(--bad); font-weight: 600; }
  button.ghost { color: var(--dim); }
  .cats { display: none; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
  .cats.show { display: flex; }
  .cats button { padding: 8px 12px; }
  .cats .key {
    display: inline-block; min-width: 18px; margin-right: 6px;
    color: var(--accent); font-variant-numeric: tabular-nums;
  }
  .hint { margin-top: 8px; color: var(--dim); font-size: 13px; }
  .done { text-align: center; padding: 40px 16px; }
  .done code {
    display: inline-block; margin-top: 10px; padding: 8px 12px;
    background: var(--card); border: 1px solid var(--line); border-radius: 6px;
  }
  a { color: var(--accent); }
</style>
</head>
<body>
<header>
  <span class="counter" id="counter"></span>
  <span class="category" id="category"></span>
  <span class="score" id="score"></span>
</header>
<div class="bar"><i id="bar" style="width:0"></i></div>
<main>
  <img id="photo" alt="">
  <div class="desc" id="desc" hidden></div>
</main>
<footer>
  <div class="buttons">
    <button class="ok" id="btn-ok">✓ Верно <span class="key">пробел</span></button>
    <button class="bad" id="btn-bad">✗ Неверно <span class="key">x</span></button>
    <button class="ghost" id="btn-cats">Категории <span class="key">c</span></button>
    <button class="ghost" id="btn-back">← Назад</button>
    <button class="ghost" id="btn-skip">Пропустить</button>
    <button class="ghost" id="btn-desc">Описание модели</button>
    <button class="ghost" id="btn-full">Оригинал</button>
  </div>
  <div class="cats" id="cats"></div>
  <div class="hint" id="hint"></div>
</footer>
<script>
let state = null, idx = 0, awaitingCategory = false, catsPinned = false;

const $ = id => document.getElementById(id);
const photo = $('photo');

async function load() {
  state = await (await fetch('/api/state')).json();
  buildCategories();
  idx = state.items.findIndex(it => !it.verdict);
  if (idx < 0) idx = state.items.length;
  render();
}

function buildCategories() {
  $('cats').innerHTML = '';
  state.categories.forEach((cat, i) => {
    const key = i === 9 ? '0' : (i < 9 ? String(i + 1) : '');
    const b = document.createElement('button');
    b.innerHTML = `<span class="key">${key || '·'}</span>${cat}`;
    b.onclick = () => submit('bad', cat);
    $('cats').appendChild(b);
  });
}

function render() {
  const total = state.items.length;
  const graded = state.items.filter(it => it.verdict).length;
  const ok = state.items.filter(it => it.verdict === 'ok').length;
  const bad = state.items.filter(it => it.verdict === 'bad').length;
  $('score').innerHTML = `верно <b class="ok">${ok}</b> · неверно <b class="bad">${bad}</b>`;
  $('bar').style.width = (graded / total * 100) + '%';

  if (idx >= total) {
    document.querySelector('main').innerHTML =
      `<div class="done"><h2>Готово — размечено ${graded} из ${total}</h2>
       <p>Метрики считаются командой:</p><code>./metrics.py</code></div>`;
    $('counter').textContent = `${graded}/${total}`;
    $('category').textContent = '';
    $('cats').classList.remove('show');
    $('hint').textContent = 'Можно закрыть вкладку — сервер остановится по Ctrl+C в терминале.';
    return;
  }

  const it = state.items[idx];
  $('counter').textContent = `${idx + 1}/${total}`;
  $('category').textContent = it.category;
  photo.src = `/photo/${idx}`;
  $('desc').hidden = true;
  $('desc').textContent = it.description || 'описание отсутствует';
  awaitingCategory = false;
  $('cats').classList.toggle('show', catsPinned);
  updateHint();

  for (let n = 1; n <= 3; n++) {           // предзагрузка следующих кадров
    if (idx + n < total) new Image().src = `/photo/${idx + n}`;
  }
}

async function submit(verdict, trueCategory) {
  const it = state.items[idx];
  it.verdict = verdict;
  it.true_category = verdict === 'ok' ? it.category : (trueCategory || '');
  await fetch('/api/verdict', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({path: it.path, verdict, true_category: it.true_category}),
  });
  idx++;
  render();
}

function updateHint() {
  const it = state.items[idx];
  if (awaitingCategory) {
    $('hint').textContent = 'Какая категория верна? Цифра или кнопка; Enter — не указывать, Esc — отмена.';
  } else if (catsPinned) {
    $('hint').textContent = 'Список категорий: цифра рядом с названием — её номер. '
      + 'Клик по категории сразу отмечает фото неверным и указывает её как верную.';
  } else if (it && it.verdict) {
    $('hint').textContent = `Этому фото уже поставлена оценка: ${it.verdict === 'ok' ? 'верно' : 'неверно'}`
      + `${it.true_category && it.verdict === 'bad' ? ' → ' + it.true_category : ''}. Ответ можно изменить.`;
  } else {
    $('hint').textContent = 'Правильно ли классификатор определил категорию этого фото?';
  }
}

function askCategory() {
  awaitingCategory = true;
  $('cats').classList.add('show');
  updateHint();
}

function toggleCats() {
  catsPinned = !catsPinned;
  awaitingCategory = false;
  $('cats').classList.toggle('show', catsPinned);
  updateHint();
}

$('btn-ok').onclick = () => submit('ok');
$('btn-bad').onclick = () => askCategory();
$('btn-cats').onclick = () => toggleCats();
$('btn-skip').onclick = () => { idx = Math.min(idx + 1, state.items.length); render(); };
$('btn-back').onclick = () => { idx = Math.max(idx - 1, 0); render(); };
$('btn-desc').onclick = () => { $('desc').hidden = !$('desc').hidden; };
$('btn-full').onclick = () => window.open(`/photo/${idx}?full=1`, '_blank');

document.addEventListener('keydown', e => {
  if (idx >= state.items.length) return;
  if (awaitingCategory) {
    if (/^[0-9]$/.test(e.key)) {
      const n = e.key === '0' ? 10 : Number(e.key);
      const cat = state.categories[n - 1];
      if (cat) { e.preventDefault(); submit('bad', cat); }
      return;
    }
    if (e.key === 'Enter') { e.preventDefault(); submit('bad', ''); return; }
    if (e.key === 'Escape') {
      awaitingCategory = false;
      $('cats').classList.toggle('show', catsPinned);
      updateHint();
      return;
    }
    return;
  }
  switch (e.key) {
    case ' ': case 'ArrowRight': case 'Enter': e.preventDefault(); submit('ok'); break;
    case 'x': case 'X': case 'ч': case 'Ч': e.preventDefault(); askCategory(); break;
    case 'c': case 'C': case 'с': case 'С': toggleCats(); break;
    case 'ArrowLeft': e.preventDefault(); idx = Math.max(idx - 1, 0); render(); break;
    case 's': case 'S': case 'ы': case 'Ы': idx = Math.min(idx + 1, state.items.length); render(); break;
    case 'd': case 'D': case 'в': case 'В': $('desc').hidden = !$('desc').hidden; break;
    case 'f': case 'F': case 'а': case 'А': window.open(`/photo/${idx}?full=1`, '_blank'); break;
  }
});

load();
</script>
</body>
</html>
"""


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


class Store:
    """Выборка вместе с вердиктами; пишет results.tsv целиком, чтобы можно было переголосовать."""

    def __init__(self, sample: Path, results: Path, categories: Path):
        self.results = results
        self.lock = threading.Lock()
        self.items = [
            {"path": r["path"], "category": r["category"],
             "description": r.get("description", ""), "verdict": "", "true_category": ""}
            for r in read_tsv(sample)
        ]
        self.by_path = {it["path"]: it for it in self.items}
        self.categories = [
            line.split("\t", 1)[1].strip()
            for line in categories.read_text(encoding="utf-8").splitlines()
            if "\t" in line
        ] if categories.exists() else sorted({it["category"] for it in self.items})

        if results.exists():
            for row in read_tsv(results):
                item = self.by_path.get(row["path"])
                if item:
                    item["verdict"] = row.get("verdict", "")
                    item["true_category"] = row.get("true_category", "")

    def set_verdict(self, path: str, verdict: str, true_category: str) -> bool:
        with self.lock:
            item = self.by_path.get(path)
            if not item or verdict not in ("ok", "bad"):
                return False
            item["verdict"] = verdict
            item["true_category"] = true_category
            tmp = self.results.with_suffix(self.results.suffix + ".tmp")
            with tmp.open("w", encoding="utf-8") as f:
                f.write("path\tcategory\tverdict\ttrue_category\n")
                for it in self.items:
                    if it["verdict"]:
                        f.write(f"{it['path']}\t{it['category']}\t{it['verdict']}\t{it['true_category']}\n")
            tmp.replace(self.results)
            return True


def preview(src: Path) -> Path:
    """
    Уменьшённая копия для показа в браузере.

    Заодно решает вопрос HEIC, который Chrome не открывает: sips приводит
    любой формат к JPEG.
    """
    CACHE.mkdir(exist_ok=True)
    key = hashlib.sha1(f"{src}:{src.stat().st_mtime_ns}:{PREVIEW_PX}".encode()).hexdigest()[:16]
    dst = CACHE / f"{key}.jpg"
    if dst.exists():
        return dst
    try:
        subprocess.run(
            ["sips", "-s", "format", "jpeg", "-Z", str(PREVIEW_PX), str(src), "--out", str(dst)],
            capture_output=True, check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return src
    return dst if dst.exists() else src


def make_handler(store: Store):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # тихий сервер: прогресс виден в браузере
            pass

        def _send(self, code: int, body: bytes, content_type: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                payload = json.dumps({"categories": store.categories, "items": store.items},
                                     ensure_ascii=False).encode("utf-8")
                self._send(200, payload, "application/json; charset=utf-8",
                           {"Cache-Control": "no-store"})
            elif url.path.startswith("/photo/"):
                self.send_photo(url)
            else:
                self._send(404, b"", "text/plain")

        def send_photo(self, url):
            try:
                index = int(url.path.rsplit("/", 1)[1])
                item = store.items[index]
            except (ValueError, IndexError):
                self._send(404, "нет такого фото".encode("utf-8"), "text/plain; charset=utf-8")
                return
            src = ROOT / item["path"]
            if not src.is_file():
                self._send(404, b"file missing", "text/plain")
                return
            full = parse_qs(url.query).get("full", ["0"])[0] == "1"
            path = src if full else preview(src)
            data = path.read_bytes()
            ctype = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "application/octet-stream"
            if path.suffix.lower() == ".png":
                ctype = "image/png"
            self._send(200, data, ctype, {"Cache-Control": "max-age=3600"})

        def do_POST(self):
            if urlparse(self.path).path != "/api/verdict":
                self._send(404, b"", "text/plain")
                return
            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send(400, b'{"ok":false}', "application/json")
                return
            ok = store.set_verdict(
                str(payload.get("path", "")),
                str(payload.get("verdict", "")),
                str(payload.get("true_category", "")),
            )
            self._send(200 if ok else 400,
                       json.dumps({"ok": ok}).encode(), "application/json")

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Веб-интерфейс ручной валидации.")
    parser.add_argument("--sample", type=Path, default=HERE / "sample.tsv")
    parser.add_argument("--results", type=Path, default=HERE / "results.tsv")
    parser.add_argument("--categories", type=Path, default=HERE / "categories.tsv")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1",
                        help="0.0.0.0 — открыть доступ с других устройств в локальной сети")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if not args.sample.exists():
        print(f"Нет файла {args.sample}. Сначала сформируйте выборку: ./sample.py -n 20",
              file=sys.stderr)
        return 1

    store = Store(args.sample, args.results, args.categories)
    graded = sum(1 for it in store.items if it["verdict"])
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))

    url = f"http://{'127.0.0.1' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}/"
    print(f"Валидация: {len(store.items)} фото, уже размечено {graded}")
    print(f"Открыто: {url}")
    if args.host == "0.0.0.0":
        print("Доступно всем в локальной сети — с телефона откройте http://<ip-мака>:%d/" % args.port)
    print("Результаты: %s\nОстановить: Ctrl+C" % args.results)

    if not args.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено. Метрики: ./metrics.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
