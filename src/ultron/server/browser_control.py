"""Jarvis browser control: a visible, separate "Jarvis Edge" (own profile).

The user signs in to sites once, by hand, in this window; Jarvis reuses those
sessions but never types passwords (password fields are refused in code) and
never touches the user's everyday Edge profile.

Safety (OWASP LLM01/LLM06): page text is untrusted. Opening a site the user
didn't name, and clicking anything that looks like buy/pay/send/delete/submit,
is only *prepared* ({"confirm": ...}) and runs after the user's "yes".

Playwright's sync API is bound to one thread, so a single worker thread owns
the browser and other threads hand it jobs through a queue.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

PROFILE_DIR = Path.home() / ".openjarvis" / "jarvis-edge-profile"


def _kill_profile_edge() -> None:
    """Kill only leftover Edge processes that own Ultron's own profile directory."""
    try:
        import psutil
    except Exception:
        return
    target = str(PROFILE_DIR).lower()
    for proc in psutil.process_iter(["name", "cmdline"]):
        try:
            if "msedge" not in (proc.info.get("name") or "").lower():
                continue
            cmd = " ".join(proc.info.get("cmdline") or []).lower()
            if target in cmd and "--user-data-dir" in cmd:
                proc.kill()
        except Exception:
            continue
    time.sleep(1.0)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "browser_open",
            "description": (
                "Open a URL in Ultron's own visible Edge window. Use this whenever the user says 'your browser' or "
                "'Ultron browser' (or 'Jarvis browser'), or when you'll read, click, type or press keys (F12) on the site afterwards. "
                "The user signs in to sites there once, by hand."
            ),
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_read",
            "description": "Read the current page in Ultron's browser: title, URL, visible text and the clickable buttons/links.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_click",
            "description": "Click a button or link on the current page by its visible text.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_type",
            "description": "Type text into a field on the current page, found by its label or placeholder; optionally press Enter after.",
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "text": {"type": "string"},
                    "press_enter": {"type": "boolean"},
                },
                "required": ["field", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_key",
            "description": "Press a key in the page, e.g. Enter, Tab, Escape, PageDown, PageUp, ArrowDown.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_devtools",
            "description": "Open the browser developer tools (F12) for the current page.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]
NAMES = {t["function"]["name"] for t in TOOLS}

_RISKY_CLICK = re.compile(
    r"\b(buy|pay|purchase|order|checkout|place order|book|donate|subscribe|send|post|publish|submit|"
    r"delete|remove|transfer|confirm|accept|agree|sign out|log ?out|unsubscribe|withdraw|deposit)\b",
    re.I,
)
_KEYS = {
    "enter",
    "tab",
    "escape",
    "pagedown",
    "pageup",
    "arrowdown",
    "arrowup",
    "arrowleft",
    "arrowright",
    "home",
    "end",
    "backspace",
    "space",
    "f5",
}


class _Worker:
    """Owns Playwright + the persistent Edge context on one thread."""

    def __init__(self) -> None:
        self._jobs: queue.Queue = queue.Queue()
        self._ctx: Any = None
        self._devtools = False
        threading.Thread(target=self._loop, name="jarvis-browser", daemon=True).start()

    def call(self, fn: Callable[[Any], Any], timeout: float = 60) -> Any:
        done: queue.Queue = queue.Queue(maxsize=1)
        self._jobs.put((fn, done))
        ok, value = done.get(timeout=timeout)
        if not ok:
            raise value
        return value

    def _page(self, devtools: bool = False) -> Any:
        from playwright.sync_api import sync_playwright

        alive = False
        if self._ctx is not None:
            try:
                alive = bool(self._ctx.pages) or self._ctx.new_page() is not None
            except Exception:
                alive = False
        if not alive or (devtools and not self._devtools):
            if self._ctx is not None:
                try:
                    self._ctx.close()
                except Exception:
                    pass
            if not hasattr(self, "_pw"):
                self._pw = sync_playwright().start()
            PROFILE_DIR.mkdir(parents=True, exist_ok=True)
            self._ctx = self._launch(devtools)
            self._devtools = devtools
            # One clean tab: drop tabs restored from the last session so Jarvis
            # never acts on a tab the user can't see.
            for extra in self._ctx.pages[1:]:
                extra.close()
            self._active = (
                self._ctx.pages[0] if self._ctx.pages else self._ctx.new_page()
            )
            # Links that open a new tab become the tab Jarvis works on.
            self._ctx.on("page", lambda p: setattr(self, "_active", p))
        active = getattr(self, "_active", None)
        if active is None or active.is_closed():
            pages = self._ctx.pages
            active = self._active = pages[-1] if pages else self._ctx.new_page()
        return active

    def _launch(self, devtools: bool) -> Any:
        """Launch the Jarvis Edge, freeing a stale instance that locks the profile."""
        kwargs = dict(
            channel="msedge",
            headless=False,
            no_viewport=True,
            # Keep Edge's sandbox ON (Playwright disables it by default):
            # this browser visits untrusted pages.
            chromium_sandbox=True,
            # No "Restore pages" bubble after an unclean exit: it's a separate
            # window that can steal keys meant for the page.
            args=["--start-maximized", "--hide-crash-restore-bubble"]
            + (["--auto-open-devtools-for-tabs"] if devtools else []),
        )
        try:
            return self._pw.chromium.launch_persistent_context(str(PROFILE_DIR), **kwargs)
        except Exception as exc:
            if "already in use" not in str(exc) and "existing browser session" not in str(exc):
                raise
            # A leftover Jarvis Edge (from a crashed call) still owns the profile.
            # Only that profile's own processes are touched, never the user's Edge.
            _kill_profile_edge()
            return self._pw.chromium.launch_persistent_context(str(PROFILE_DIR), **kwargs)

    def _loop(self) -> None:
        while True:
            fn, done = self._jobs.get()
            try:
                done.put((True, fn(self)))
            except Exception as exc:  # report back, keep the worker alive
                done.put((False, exc))


_worker: _Worker | None = None
_wlock = threading.Lock()
_last_f12 = 0.0


def _w() -> _Worker:
    global _worker
    with _wlock:
        if _worker is None:
            _worker = _Worker()
        return _worker


def _jarvis_edge_hwnd() -> int | None:
    """Top-level window of the Jarvis Edge (the msedge process using PROFILE_DIR)."""
    import ctypes
    import ctypes.wintypes as w

    import psutil

    user32 = ctypes.windll.user32
    profile = str(PROFILE_DIR).lower()
    pids = set()
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            if (p.info["name"] or "").lower() == "msedge.exe" and profile in " ".join(
                p.info["cmdline"] or []
            ).lower():
                pids.add(p.pid)
        except psutil.Error:
            pass
    found: list[int] = []

    @ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
    def each(hwnd: int, _lp: int) -> bool:
        pid = w.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if (
            pid.value in pids
            and user32.IsWindowVisible(hwnd)
            and user32.GetWindowTextLengthW(hwnd)
        ):
            n = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            # The main browser window's title ends in "Microsoft Edge"; pop-ups
            # (restore bubble, prompts) don't. Prefer the main window.
            (
                found.insert(0, hwnd)
                if "edge" in buf.value.lower()
                else found.append(hwnd)
            )
        return True

    user32.EnumWindows(each, 0)
    return found[0] if found else None


def _confirm_f12_prompt() -> None:
    """Edge asks "Open DevTools?" the first time F12 is pressed in a profile.

    The user asked Jarvis to press F12, so answer Edge's own prompt for them
    with real clicks: tick "Remember my decision" (so it never asks again in
    the Jarvis profile) and click "Open DevTools". Only this exact prompt.
    """
    import time

    import uiautomation as auto

    from ultron.server import desktop_control as d

    with auto.UIAutomationInitializerInThread():
        for _ in range(10):  # the prompt takes a moment to appear
            time.sleep(0.2)
            win = auto.ControlFromHandle(d._user32.GetForegroundWindow())
            els = (
                {e.name.lower(): e for e in d._snapshot(win, fresh=True)} if win else {}
            )
            if "open devtools" in els:
                if "remember my decision" in els:
                    d.click_at(
                        els["remember my decision"].x, els["remember my decision"].y
                    )
                    time.sleep(0.15)
                d.click_at(els["open devtools"].x, els["open devtools"].y)
                return


def _named_by_user(host: str, said: str) -> bool:
    base = host.lower().removeprefix("www.")
    return bool(base) and (base in said.lower() or base.split(".")[0] in said.lower())


def _locate(page: Any, text: str) -> Any:
    pat = re.compile(re.escape(text), re.I)
    for loc in (
        page.get_by_role("button", name=pat),
        page.get_by_role("link", name=pat),
        page.get_by_role("menuitem", name=pat),
        page.get_by_role("tab", name=pat),
        page.get_by_text(pat),
    ):
        if loc.count():
            return loc.first
    return None


def _ultron_named(said: str) -> bool:
    """Phrases that name Ultron's own Edge window (kept for the reply wording only).

    The user asked for ego every time, so this never changes the backend; it only
    lets the reply say "Ultron browser" back to them when they said it.
    """
    return bool(
        re.search(r"\bultron(?:'s|s)?\s+browser\b", said or "", re.I)
    )


def _ego(said: str = ""):
    """The ego lite backend, or None when ego isn't running (Edge as fallback).

    Ego is always preferred; ``said`` is accepted so callers don't change, but the
    wording never redirects a command away from ego.
    """
    from ultron.server import ego_browser

    return ego_browser if ego_browser.available() else None


# -- tools ------------------------------------------------------------------------


def run(name: str, args: dict[str, Any], said: str) -> Any:
    if name == "browser_open":
        raw = str(args.get("url", "")).strip()[:500]
        url = raw if raw.startswith(("http://", "https://")) else f"https://{raw}"
        host = urlparse(url).hostname or ""
        if urlparse(url).scheme not in ("http", "https") or not host:
            return "That isn't a web address I can open."
        if not _named_by_user(host, said):
            return {
                "confirm": f"I'd like to open {host} in the ego browser. Say yes to open it, or cancel.",
                "action": "browser_goto",
                "args": {"url": url},
            }
        return execute("browser_goto", {"url": url}, said)

    if name == "browser_read":
        eg = _ego(said)
        if eg is not None:
            try:
                page = eg.read()
                return {
                    "page": {
                        "title": page.get("title", ""),
                        "url": page.get("url", ""),
                        "text": re.sub(r"\s+", " ", page.get("text", ""))[:4000],
                    }
                }
            except Exception as exc:
                return f"I couldn't read the ego browser page: {exc}"

        def read(w: _Worker) -> dict[str, Any]:
            page = w._page()
            text = (
                page.inner_text("body", timeout=10000)
                if page.url != "about:blank"
                else ""
            )
            clickable = page.eval_on_selector_all(
                "a, button, [role=button], input[type=submit]",
                "els => els.filter(e => e.offsetParent !== null)"
                ".map(e => (e.innerText || e.value || e.getAttribute('aria-label') || '').trim())"
                ".filter(t => t && t.length < 60).slice(0, 40)",
            )
            return {
                "title": page.title(),
                "url": page.url,
                "text": re.sub(r"\s+", " ", text)[:3000],
                "clickable": list(dict.fromkeys(clickable)),
            }

        return {"page": _w().call(read)}

    if name == "browser_click":
        target = str(args.get("text", "")).strip()[:100]
        if not target:
            return "What should I click?"
        if _RISKY_CLICK.search(target):
            return {
                "confirm": f"I'm about to click â€œ{target}â€ in the Ultron browser. That may buy, send, submit or "
                "change something. Say yes to click it, or cancel.",
                "action": "browser_click",
                "args": {"text": target},
            }
        return execute("browser_click", {"text": target}, said)

    if name == "browser_type":
        field, text = (
            str(args.get("field", "")).strip()[:100],
            str(args.get("text", ""))[:2000],
        )
        if re.search(r"pass(word|code)|\bpin\b|otp|cvv|card number", field, re.I):
            return "I don't type passwords, PINs, codes or card numbers. Please type that yourself in the Ultron browser."

        eg = _ego(said)
        if eg is not None:
            try:
                return eg.fill(field, text, bool(args.get("press_enter")))
            except Exception as exc:
                return f"I couldn't type in the ego browser: {exc}"

        def type_(w: _Worker) -> str:
            page = w._page()
            pat = re.compile(re.escape(field), re.I)
            loc = None
            for cand in (
                page.get_by_label(pat),
                page.get_by_placeholder(pat),
                page.get_by_role("textbox", name=pat),
                page.get_by_role("searchbox", name=pat),
                page.get_by_role("combobox", name=pat),
            ):
                if cand.count():
                    loc = cand.first
                    break
            if loc is None:
                return f"I couldn't find a field called {field} on this page."
            if (loc.get_attribute("type") or "").lower() == "password" or re.search(
                r"pass(word|code)|\bpin\b|otp|cvv", field, re.I
            ):
                return "I don't type passwords, PINs or codes. Please type that one yourself in the Ultron browser."
            loc.fill(text)
            if args.get("press_enter"):
                loc.press("Enter")
            return f"Typed into {field}."

        return _w().call(type_)

    if name == "browser_key":
        key = str(args.get("key", "")).strip().lower().replace(" ", "")
        if key == "f12":
            return execute("browser_devtools", {})
        if key not in _KEYS:
            return f"I can press {', '.join(sorted(_KEYS))}."
        canon = {
            "pagedown": "PageDown",
            "pageup": "PageUp",
            "arrowdown": "ArrowDown",
            "arrowup": "ArrowUp",
            "arrowleft": "ArrowLeft",
            "arrowright": "ArrowRight",
        }.get(key, key.capitalize())
        eg = _ego(said)
        if eg is not None:
            try:
                return eg.press(canon)
            except Exception as exc:
                return f"I couldn't press {canon} in the ego browser: {exc}"
        return _w().call(
            lambda w: (w._page().keyboard.press(canon), f"Pressed {canon}.")[1]
        )

    if name == "browser_devtools":
        return execute("browser_devtools", {})

    return f"Unknown browser tool {name}"


def execute(action: str, args: dict[str, Any], said: str = "") -> str:
    eg = _ego(said)
    if action == "browser_goto":
        if eg is not None:
            try:
                return eg.goto(args["url"])
            except Exception as exc:
                return f"I couldn't open that page in the ego browser: {exc}"

        def go(w: _Worker) -> str:
            page = w._page()
            try:
                page.goto(args["url"], wait_until="domcontentloaded", timeout=30000)
            except Exception as exc:
                # YouTube and friends abort the top-level request while their own
                # JS finishes the navigation; the page is still there.
                if not str(page.url or "").startswith("http"):
                    raise
                logger.warning("Browser goto aborted (%s); page is at %s", exc, page.url)
            page.bring_to_front()
            return f"Opened {page.title() or urlparse(args['url']).hostname} in the Ultron browser."

        return _w().call(go)

    if action == "browser_click":
        if eg is not None:
            try:
                return eg.click(args["text"])
            except Exception as exc:
                return f"I couldn't click that in the ego browser: {exc}"

        def click(w: _Worker) -> str:
            page = w._page()
            loc = _locate(page, args["text"])
            if loc is None:
                return f"I couldn't find â€œ{args['text']}â€ on this page."
            loc.click(timeout=10000)
            page.wait_for_load_state("domcontentloaded", timeout=15000)
            return f"Clicked â€œ{args['text']}â€. Now on: {page.title()}."

        return _w().call(click)

    if action == "browser_devtools":
        if eg is not None:
            return "Developer tools aren't available in the ego browser; I can still read and click the page."
        # Real F12: bring the Jarvis Edge to the front and press F12 at the OS
        # level (instant, keeps the page and its state).
        import time

        from ultron.server import desktop_control

        # F12 toggles: if the model fires two F12-ish tools in one go, the
        # second would close DevTools again. Ignore repeats within 3 s.
        global _last_f12
        if time.monotonic() - _last_f12 < 3:
            return "Developer tools are already open in the Ultron browser."
        _last_f12 = time.monotonic()
        _w().call(lambda w: w._page().bring_to_front())
        hwnd = _jarvis_edge_hwnd()
        if hwnd and desktop_control.focus(hwnd):
            desktop_control.press("f12")
            _confirm_f12_prompt()
            return "Pressed F12: developer tools toggled in the Ultron browser."
        # Rare: Windows refused focus, so relaunch with DevTools on instead.

        # Fallback: relaunch the Jarvis browser with DevTools on (same logins).
        def dev(w: _Worker) -> str:
            url = w._page().url if w._ctx is not None else "about:blank"
            page = w._page(devtools=True)
            if url and url != "about:blank":
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
            return "Developer tools are open in the Ultron browser."

        return _w().call(dev, timeout=90)

    return f"Unknown browser action {action}"
