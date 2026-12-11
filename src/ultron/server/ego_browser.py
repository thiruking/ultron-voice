"""Drive the ego lite browser (the user's real, logged-in browser) from Ultron.

ego lite is controlled by the ``ego-browser`` CLI, which runs a Node.js script
against a *task space* (a small set of tabs it owns). Every call here writes one
script, runs it, and reads a JSON line back, so Ultron's browser tools can open,
read, click and type in the same browser the user is signed into.

Enable with ``ULTRON_BROWSER=ego`` (default is Ultron's own Edge window).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import uuid
from typing import Any
from urllib.parse import urlparse

_BASE = os.path.join(os.path.expanduser("~"), ".openjarvis", "ego")
_SPACE_FILE = os.path.join(_BASE, "space.json")
_MARK = "ULTRON_EGO:"
_LOCK = threading.Lock()

_DEFAULT_EXE = os.path.expanduser(
    r"~\.local\share\ego\active_version_dir\ego-browser.exe"
)


def enabled() -> bool:
    return os.environ.get("ULTRON_BROWSER", "").strip().lower() == "ego"


def available() -> bool:
    return enabled() and bool(_exe())


def _exe() -> str | None:
    return shutil.which("ego-browser") or (_DEFAULT_EXE if os.path.exists(_DEFAULT_EXE) else None)


def _space_id() -> int | None:
    try:
        with open(_SPACE_FILE, encoding="utf-8") as fh:
            return int(json.load(fh).get("id"))
    except Exception:
        return None


def _save_space(space: Any) -> None:
    try:
        os.makedirs(_BASE, exist_ok=True)
        with open(_SPACE_FILE, "w", encoding="utf-8") as fh:
            json.dump({"id": int(space)}, fh)
    except Exception:
        pass


def _prelude() -> str:
    space = _space_id()
    return f"""
const wanted = {json.dumps(space)};
const spaces = await listTaskSpaces();
const found =
  (wanted !== null ? spaces.find((s) => s.id === wanted) : null) ||
  spaces.find((s) => s.name === "ultron") ||
  null;
let task = null;
if (found) {{
  // A finished task can't be resumed with taskSpace(); the space is the user's
  // again, so claim it (the user has effectively asked Ultron to keep going) and
  // fall back to a fresh space only if the claim is refused.
  try {{
    task = found.ownership === "user" ? await takeOverTaskSpace(found.id) : await taskSpace(found.id);
  }} catch (e) {{
    try {{ task = await claimTaskSpace(found.id); }} catch (e2) {{ task = null; }}
  }}
}}
if (!task) {{
  try {{ task = await taskSpace("ultron"); }} catch (e) {{ task = null; }}
}}
if (!task) {{
  // The old task was finished (the user took the space back), so open a fresh one
  // with a new name instead of asking for approval to resume a dead task.
  task = await taskSpace("ultron " + new Date().toISOString().slice(0, 16));
}}
const page = task.page("p1");
const emit = (value) => console.log("ULTRON_EGO:" + JSON.stringify(value));
"""


def _run_js(body: str, timeout: float = 90) -> dict[str, Any]:
    exe = _exe()
    if not exe:
        raise RuntimeError("ego-browser is not installed")
    os.makedirs(os.path.join(_BASE, "scripts"), exist_ok=True)
    path = os.path.join(_BASE, "scripts", f"t-{uuid.uuid4().hex[:10]}.mjs")
    script = "try {\n" + _prelude() + body + "\n} catch (err) {\n" + (
        '  console.log("ULTRON_EGO:" + JSON.stringify({ error: String(err && err.message || err) }));\n'
    ) + "}\n"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(script)
    try:
        with _LOCK:
            proc = subprocess.run(
                [exe, "nodejs", "-e", f"await import('file:///{path.replace(os.sep, '/')}')"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for line in reversed(out.splitlines()):
        if line.strip().startswith(_MARK):
            data = json.loads(line.strip()[len(_MARK) :])
            if isinstance(data.get("space"), int):
                _save_space(data["space"])
            return data
    raise RuntimeError(f"ego browser call failed: {out.strip()[-400:] or 'no output'}")


def goto(url: str) -> str:
    data = _run_js(
        f"const url = {json.dumps(url)};\n"
        "try { await page.evaluate(() => { try { window.onbeforeunload = null; } catch (e) {} }); } catch (e) {}\n"
        "let note = '';\n"
        "try { await page.goto(url, { timeout: 12000, waitUntil: 'commit' }); }\n"
        "catch (e) {\n"
        "  note = String(e && e.message || e);\n"
        "  try { await page.goto(url, { timeout: 12000, waitUntil: 'commit' }); note = ''; } catch (e2) { note = String(e2 && e2.message || e2); }\n"
        "}\n"
        "if (note) {\n"
        "  const now = await page.url();\n"
        "  if (!String(now).startsWith('http')) { emit({ error: note }); }\n"
        "  else { emit({ space: task.spaceId, title: await page.title().catch(() => ''), url: now }); }\n"
        "} else {\n"
        "  let host = ''; try { host = new URL(url).hostname; } catch (e) {}\n"
        "  let title = '';\n"
        "  for (let i = 0; i < 5; i++) {\n"
        "    title = await page.title().catch(() => '');\n"
        "    if (title && title !== host && !title.startsWith('www.')) break;\n"
        "    await page.waitForTimeout(250);\n"
        "  }\n"
        "  emit({ space: task.spaceId, title, url: await page.url() });\n"
        "}\n",
        timeout=60,
    )
    if data.get("error"):
        raise RuntimeError(data["error"])
    title = data.get("title") or urlparse(url).hostname or url
    return f"Opened {title} in the ego browser."


def read() -> dict[str, Any]:
    data = _run_js(
        "const snap = String(await page.snapshot({ scope: 'full_page' }));\n"
        "emit({ space: task.spaceId, title: await page.title(), url: await page.url(),"
        " snapshot: snap.slice(0, 12000) });\n",
        timeout=120,
    )
    if data.get("error"):
        raise RuntimeError(data["error"])
    return {
        "title": data.get("title", ""),
        "url": data.get("url", ""),
        "text": data.get("snapshot", ""),
    }


def click(text: str) -> str:
    data = _run_js(
        f"const target = {json.dumps(text)};\n"
        "const quoted = 'text=' + JSON.stringify(target);\n"
        "let err = '';\n"
        "try { await page.click(quoted, { timeout: 10000, label: 'click ' + target }); }\n"
        "catch (e) { try { await page.click('text=' + target, { timeout: 8000, label: 'click ' + target }); }"
        " catch (e2) { err = String(e2 && e2.message || e2); } }\n"
        "if (err) emit({ error: err });\n"
        "else emit({ space: task.spaceId, title: await page.title(), url: await page.url() });\n",
        timeout=120,
    )
    if data.get("error"):
        return f"I couldn't find “{text}” on this page."
    return f"Clicked “{text}”. Now on: {data.get('title', '')}."


def fill(field: str, text: str, press_enter: bool = False) -> str:
    data = _run_js(
        f"const field = {json.dumps(field)};\n"
        f"const value = {json.dumps(text)};\n"
        "const sels = [\n"
        "  'loc=role:textbox[name*=\"' + field + '\"]',\n"
        "  'css=input[placeholder*=\"' + field + '\"]',\n"
        "  'css=textarea[placeholder*=\"' + field + '\"]',\n"
        "  'loc=role:searchbox[name*=\"' + field + '\"]',\n"
        "  'loc=role:combobox[name*=\"' + field + '\"]',\n"
        "  'css=input[name*=\"' + field + '\"]',\n"
        "];\n"
        "let used = null;\n"
        "for (const sel of sels) {\n"
        "  try { await page.fill(sel, value, { timeout: 4000 }); used = sel; break; } catch (e) {}\n"
        "}\n"
        f"if (!used) emit({{ error: 'no field' }});\n"
        "else {\n"
        + ("  try { await page.press(used, 'Enter', { timeout: 4000 }); } catch (e) {}\n" if press_enter else "")
        + "  emit({ space: task.spaceId, ok: true });\n}\n"
    )
    if data.get("error"):
        return f"I couldn't find a field called {field} on this page."
    return f"Typed into {field}."


def press(key: str) -> str:
    data = _run_js(
        f"await page.keyboard.press({json.dumps(key)});\n"
        "emit({ space: task.spaceId, ok: true });\n"
    )
    if data.get("error"):
        raise RuntimeError(data["error"])
    return f"Pressed {key}."
