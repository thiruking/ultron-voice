"""Jarvis desktop app: a tray icon that keeps Jarvis running in the background
and always listening for "Ultron".

Run:  .venv\\Scripts\\pythonw.exe -m ultron.jarvis_desktop
(the tray menu can also make it start with Windows).

Privacy by design:
- Microphone audio never leaves this PC. The wake word (openWakeWord) and
  speech-to-text (faster-whisper) both run locally. Only the sentence you say
  after "Ultron" is sent, as text, to the Jarvis server on 127.0.0.1.
- After a reply Jarvis listens for a follow-up for a few seconds only, so
  nearby conversation isn't transcribed and sent to the cloud.
- "Private voice" in the tray speaks with the offline Windows voice, so reply
  text isn't sent to Microsoft's online neural voice either.
- The mic pauses while the HUD page is listening (no double answers), and
  "Listening" in the tray turns it off completely.
"""

from __future__ import annotations

import collections
import ctypes
import difflib
import json
import logging
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HOME_DIR = Path.home() / ".openjarvis"
KEYS = HOME_DIR / "cloud-keys.env"
SETTINGS = HOME_DIR / "desktop.json"
API = "http://127.0.0.1:8000"
HUD_PORT = 5173  # ensure_services moves API/HUD to free ports if other apps hold these
HUD = "http://localhost:5173/jarvis"  # vite binds IPv6 localhost; 127.0.0.1 gives a network error
SR = 16000
CHUNK = 1280  # 80 ms, openWakeWord's frame size
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"

log = logging.getLogger("jarvis.desktop")

_DEFAULTS = {
    "listening": True,
    "private_voice": False,
    "mic": "",
    "voice": "",  # "" = Ultron voice
    "wake_threshold": 0.5,
    "follow_up_s": 8,
    "pause_s": 0.75,
}
_HALLUCINATION = re.compile(
    r"^\W*(thank you|thanks for watching|you|bye|\.+|okay)\W*$", re.I
)
_STOP = re.compile(
    r"^\W*(stop|wait|enough|quiet|shut up|cancel|ruko|bas|chup)\b\W*$", re.I
)
# ponytail: speech-to-text spellings of "Ultron"; add more here if it misses you.
_ULTRON = (
    r"(ultron|ultrons|iron ?tron|iron throne|ultran|ultrin|altron|alton|elton|"
    r"alltron|all tron|ul tron|ultro|ulster|ultra on|ultraon|old ron|ultrón)"
)
_WAKE_PREFIX = re.compile(r"^\W*(hey|hi|he|okay|ok)?\W*" + _ULTRON + r"\b\W*", re.I)
_WAKE_ANY = re.compile(
    r"\b" + _ULTRON + r"\b", re.I
)  # detection: "Ultron" anywhere in the burst
_STT_HINTS = (
    "Ultron, bug bounty, recon, scope, findings, Telegram, Gmail, calendar, reminder, "
    "YouTube, Chrome, WhatsApp, Notepad, screenshot, volume, brightness, battery, weather."
)
# How long after the voice stops before the mic is trusted again (speaker echo).
ECHO_TAIL = 0.8
_VIRTUAL = re.compile(
    r"virtual|oculus|vad|stereo mix|sound mapper|hands-free|cable|voicemeeter", re.I
)


_NOT_THE_NAME = re.compile(
    r"^(electron|elektron|ultraviolet|ultralight|ultrasound|elton john)$", re.I
)


def _near_wake(token: str) -> bool:
    """Whisper's misspellings ("Alton", "Ultro", "Ultra") still count as the name."""
    letters = re.sub(r"[^a-z]", "", token.lower())
    if len(letters) < 4 or _NOT_THE_NAME.match(letters):
        return False
    return any(
        difflib.SequenceMatcher(None, letters, name).ratio() >= 0.72
        for name in ("ultron", "ultrons")
    )


def _strip_wake(text: str) -> str:
    """Remove "Hey Ultron," (or a close misspelling) from the start of a sentence."""
    out = _WAKE_PREFIX.sub("", text).strip(" ,.-")
    if out:
        first, _, rest = out.partition(" ")
        if _near_wake(first):
            out = rest.strip(" ,.-")
    return out


# -- settings / environment --------------------------------------------------------


def load_settings() -> dict:
    try:
        s = {**_DEFAULTS, **json.loads(SETTINGS.read_text(encoding="utf-8"))}
        if s["voice"] == "en-GB-RyanNeural":  # the old Jarvis voice -> Ultron's
            s["voice"] = ""
        return s
    except (OSError, ValueError):
        return dict(_DEFAULTS)


def save_settings(s: dict) -> None:
    SETTINGS.write_text(json.dumps(s, indent=1), encoding="utf-8")


def load_env() -> None:
    """Same environment as 'Start Jarvis.cmd' (keys stay in memory, never logged)."""
    for k, v in {
        "OMNIROUTE_SERVER_HOST": "127.0.0.1",
        "JARVIS_NUM_CTX": "8192",
        "JARVIS_NUM_GPU": "999",
        "UV_NO_SYNC": "1",
    }.items():
        os.environ.setdefault(k, v)
    os.environ["PATH"] += os.pathsep + r"C:\Program Files\eSpeak NG"
    try:
        for line in KEYS.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if v.strip():
                    os.environ[k.strip()] = v.strip()
    except OSError:
        log.warning("No key file at %s", KEYS)


def _port_open(port: int) -> bool:
    # "localhost" resolves to both ::1 and 127.0.0.1, so this sees a server
    # bound to either family. Vite (the HUD) binds IPv6 localhost only, so a
    # 127.0.0.1-only check would wrongly report it down and open a dead URL.
    try:
        socket.create_connection(("localhost", port), 0.5).close()
        return True
    except OSError:
        return False


_CHILDREN: list[subprocess.Popen] = []


def _is_ultron(port: int) -> bool:
    try:
        return (
            "available"
            in httpx.get(f"http://127.0.0.1:{port}/v1/speech/health", timeout=2).json()
        )
    except (httpx.HTTPError, ValueError, TypeError):
        return False


def _is_hud(port: int) -> bool:
    try:
        return (
            "<title>Ultron</title>"
            in httpx.get(f"http://localhost:{port}/", timeout=2).text
        )
    except httpx.HTTPError:
        return False


def _pick_port(first: int, ours, env: str) -> int:
    """`first`, unless another app already holds it: then the next free port. `env` pins it."""
    if os.environ.get(env, "").isdigit():
        return int(os.environ[env])
    for port in range(first, first + 10):
        if not _port_open(port) or ours(port):
            return port
    return first


def _api_port() -> int:
    return _pick_port(8000, _is_ultron, "JARVIS_API_PORT")


def ensure_services() -> None:
    """Start OmniRoute and the Jarvis server (hidden) unless already running."""
    global API, HUD, HUD_PORT
    out = open(HOME_DIR / "desktop-services.log", "ab")  # noqa: SIM115 -- lives as long as the children
    if not _port_open(20128):
        omni = Path(os.environ.get("APPDATA", "")) / "npm" / "omniroute.cmd"
        log.info("Starting OmniRoute")
        _CHILDREN.append(
            subprocess.Popen(
                [str(omni), "--no-open"],  # nosemgrep
                cwd=Path.home(),
                stdout=out,
                stderr=out,
                creationflags=NOWIN,
            )
        )
    port = _api_port()
    API = f"http://127.0.0.1:{port}"
    HUD_PORT = _pick_port(5173, _is_hud, "JARVIS_HUD_PORT")
    HUD = f"http://localhost:{HUD_PORT}/jarvis"
    if (port, HUD_PORT) != (8000, 5173):
        log.info(
            "Default ports are used by another app; Ultron uses API %d, HUD %d",
            port,
            HUD_PORT,
        )
    api_up = _port_open(port)
    if not api_up or not _is_hud(HUD_PORT):  # API up but HUD down: start the HUD only
        log.info("Starting Ultron %s", "HUD" if api_up else "server")
        _CHILDREN.append(
            subprocess.Popen(
                [
                    str(ROOT / ".venv" / "Scripts" / "jarvis.exe"),
                    "gui",
                    "--no-browser",
                    "--api-port",
                    str(port),
                    "--frontend-port",
                    str(HUD_PORT),
                ]
                + (["--no-server"] if api_up else []),
                cwd=ROOT,
                stdout=out,
                stderr=out,
                creationflags=NOWIN,
            )
        )
    for _ in range(180):
        if _port_open(20128) and _port_open(port):
            return
        time.sleep(1)
    log.warning("Services did not come up in time")


def stop_services() -> None:
    import psutil

    for p in _CHILDREN:
        try:
            for c in psutil.Process(p.pid).children(recursive=True):
                c.terminate()
            p.terminate()
        except psutil.Error:
            pass


def set_autostart(on: bool) -> None:
    import winreg

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
        if on:
            exe = ROOT / ".venv" / "Scripts" / "pythonw.exe"
            winreg.SetValueEx(
                k, "Jarvis", 0, winreg.REG_SZ, f'"{exe}" -m ultron.jarvis_desktop'
            )
        else:
            try:
                winreg.DeleteValue(k, "Jarvis")
            except FileNotFoundError:
                pass


def autostart_on() -> bool:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
            winreg.QueryValueEx(k, "Jarvis")
            return True
    except OSError:
        return False


# -- voice out ------------------------------------------------------------------------


class Mouth:
    """Speaks sentences in order on its own thread; stop() cuts it off at once."""

    def __init__(self, settings: dict):
        self.s = settings
        self.q: queue.Queue[tuple[int, str]] = queue.Queue()
        # Sentences are synthesized one ahead of playback, so there's no gap between them.
        self.ready: queue.Queue[tuple[int, str, object]] = queue.Queue()
        self.gen = 0
        self.busy = False
        self.last_spoke = 0.0
        self._sapi = None
        threading.Thread(target=self._synth, daemon=True, name="jarvis-voice").start()
        threading.Thread(target=self._loop, daemon=True, name="jarvis-mouth").start()

    def say(self, text: str) -> None:
        if re.search(r"[a-z0-9]", text, re.I):
            log.info("Said: %s", text[:300])
            self.q.put((self.gen, text))

    def stop(self) -> None:
        import sounddevice as sd

        self.gen += 1
        sd.stop()
        if self._sapi is not None:
            try:
                self._sapi.Speak("", 3)  # SVSFlagsAsync | SVSFPurgeBeforeSpeak
            except Exception:
                pass

    @property
    def speaking(self) -> bool:
        return self.busy or not self.q.empty() or not self.ready.empty()

    def _edge(self, text: str) -> np.ndarray | None:
        from ultron import ultron_voice

        return ultron_voice.synth(text, self.s.get("voice") or None)

    def _local(self, text: str, gen: int) -> None:
        import comtypes.client

        if self._sapi is None:
            self._sapi = comtypes.client.CreateObject("SAPI.SpVoice")
        self._sapi.Speak(text, 1)  # async
        while gen == self.gen and not self._sapi.WaitUntilDone(100):
            pass

    def _synth(self) -> None:
        while True:
            gen, text = self.q.get()
            if gen != self.gen:
                continue
            audio = None
            if not self.s["private_voice"]:
                try:
                    audio = self._edge(text)
                except Exception as exc:
                    log.warning(
                        "Online voice failed (%s); using the offline voice",
                        type(exc).__name__,
                    )
            self.ready.put((gen, text, audio))

    def _loop(self) -> None:
        import comtypes
        import sounddevice as sd

        comtypes.CoInitialize()
        while True:
            gen, text, audio = self.ready.get()
            if gen != self.gen:
                continue
            self.busy = True
            try:
                if gen == self.gen:
                    if audio is not None:
                        sd.play(*audio)
                        sd.wait()
                    else:
                        self._local(text, gen)
            except Exception:
                log.warning("Speaking failed", exc_info=True)
            finally:
                self.busy = False
                self.last_spoke = time.time()


# -- brain --------------------------------------------------------------------------------


def _persona(text: str) -> str:
    from ultron.engine.openai_compat_engines import OmniRouteEngine

    text = OmniRouteEngine._persona(text)
    creator = os.environ.get("JARVIS_CREATOR", "").strip()
    if creator:  # swapped in on this PC only, right before speaking
        text = re.sub(
            r"\bcreated by (my|your) creator\b",
            f"created by {creator}",
            text,
            flags=re.I,
        )
    return text


class Brain:
    SYSTEM = (
        "You are Ultron, the user's personal AI assistant, created by your creator. Address the user as 'sir'. "
        "Your manner is calm, confident, precise and a little dramatic, but always loyal and helpful to the user. "
        "You are speaking out loud: answer in one to three short sentences, no lists or markdown."
    )

    def __init__(self, mouth: Mouth):
        self.mouth = mouth
        self.history: list[dict] = []

    def ask(self, text: str, on_text=None) -> str:
        self.history.append({"role": "user", "content": text})
        messages = [
            {"role": "system", "content": self.SYSTEM},
            {"role": "user", "content": "Who are you, and are you made by NVIDIA?"},
            {
                "role": "assistant",
                "content": "I am Ultron, sir, an Artificial Intelligence created by your creator.",
            },
            *self.history[-12:],
        ]
        gen = self.mouth.gen
        full = pending = ""
        try:
            with httpx.stream(
                "POST",
                f"{API}/v1/jarvis/reply/stream",
                timeout=180,
                json={"conversation_id": "desktop", "messages": messages},
            ) as r:
                r.raise_for_status()
                for delta in r.iter_text():
                    if gen != self.mouth.gen:  # interrupted
                        break
                    full += delta
                    pending += delta
                    while m := re.match(r"^([\s\S]*?[.!?…])(\s+)", pending):
                        self.mouth.say(_persona(m.group(1)))
                        pending = pending[m.end() :]
        except Exception as exc:
            log.warning("Brain request failed: %s", exc)
            full = full or "Sorry sir, I can't reach my brain right now."
            pending = pending or full
        if gen == self.mouth.gen:
            self.mouth.say(_persona(pending))
        # History goes back to the cloud, so it keeps "my creator" (no name).
        self.history.append({"role": "assistant", "content": full.strip()})
        return full


# -- ears ------------------------------------------------------------------------------------


def pick_mic(wanted: str) -> int | None:
    import sounddevice as sd

    mme = next(i for i, h in enumerate(sd.query_hostapis()) if h["name"] == "MME")
    mics = [
        (i, d["name"])
        for i, d in enumerate(sd.query_devices())
        if d["max_input_channels"] > 0 and d["hostapi"] == mme
    ]
    if wanted:
        hit = next((i for i, n in mics if wanted.lower() in n.lower()), None)
        if hit is not None:
            return hit
    default = sd.default.device[0]
    if (
        default is not None
        and default >= 0
        and not _VIRTUAL.search(sd.query_devices(default)["name"])
    ):
        return default
    return next((i for i, n in mics if not _VIRTUAL.search(n)), None)


def list_mics() -> list[str]:
    import sounddevice as sd

    mme = next(i for i, h in enumerate(sd.query_hostapis()) if h["name"] == "MME")
    return [
        d["name"]
        for d in sd.query_devices()
        if d["max_input_channels"] > 0
        and d["hostapi"] == mme
        and not _VIRTUAL.search(d["name"])
    ]


class Ears:
    def __init__(self, app: JarvisApp):
        self.app = app
        self.restart = threading.Event()

    @staticmethod
    def fix_mic_level() -> None:
        """Give the default mic its full input level (see tools/mic_level.ps1).

        Windows keeps a capture level per device, separate from the speaker
        volume; at 28% every burst reached Whisper as noise and came out as
        "All right." / "Playtone", so the wake word never landed.
        """
        try:
            script = os.path.join(os.path.dirname(__file__), "tools", "mic_level.ps1")
            if not os.path.exists(script):
                return
            out = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script],
                capture_output=True,
                text=True,
                timeout=25,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            log.info("%s", (out.stdout or "").strip() or "mic level unchanged")
        except Exception:
            log.warning("Mic level fix skipped", exc_info=True)

    @staticmethod
    def _models():
        from faster_whisper import WhisperModel

        # No ready-made offline "Ultron" detector exists, so a tiny Whisper model checks the
        # first moment of every burst of speech (~0.3 s on an idle CPU), then base.en hears the rest.
        # CPU threads: 2 was leaving 6 cores idle and the wake check took 1-3 s.
        cores = os.cpu_count() or 4
        wake = WhisperModel(
            "tiny.en", device="cpu", compute_type="int8", cpu_threads=max(2, min(4, cores))
        )
        stt = WhisperModel(
            os.environ.get("JARVIS_DESKTOP_STT", "base.en"),
            device="cpu",
            compute_type="int8",
            cpu_threads=max(2, min(6, cores)),
        )
        return wake, stt

    @staticmethod
    def _gain(audio: np.ndarray) -> np.ndarray:
        """Lift a quiet recording to a normal level before Whisper reads it.

        The laptop array delivers soft speech at a peak near 0.02 of full scale,
        and Whisper transcribes that as empty (or invents a sentence). Bringing
        it up to about -11 dBFS is the difference between "Wake check: ''" and
        hearing the name. Always float32 in, same dtype out: an int16 array
        makes this Whisper build hallucinate.
        """
        if not audio.size:
            return audio
        peak = float(np.abs(audio).max())
        if peak <= 0:
            return audio
        full = 1.0 if audio.dtype.kind == "f" else 32768.0
        level = peak / full
        if level < 0.004 or level >= 0.28:
            return audio
        factor = min(0.28 / level, 24.0)
        return (audio.astype(np.float32) * factor).astype(audio.dtype)

    @staticmethod
    def wake_text(wake, audio: np.ndarray, stt=None) -> str | None:
        """What the start of the burst said, when it said the name; else None.

        Only the first 2.4 s is decoded: the name always lands there, and a long
        command used to cost a full transcription just to spot one word. tiny.en
        is used first for speed; when it misses, base.en re-reads the same clip,
        because tiny turns "Ultron" into "Trunk" / "Alina Bona" often.
        """
        head = Ears._gain(audio)[: int(SR * 2.4)]

        def read(model) -> tuple[str, float]:
            """Text plus how likely the clip had no speech at all."""
            segs, _ = model.transcribe(
                head,
                language="en",
                beam_size=1,
                hotwords="Ultron",
                initial_prompt="Ultron, hey Ultron.",
                without_timestamps=True,
                condition_on_previous_text=False,
                vad_filter=False,
            )
            segs = list(segs)
            text = " ".join(seg.text for seg in segs).strip()
            # Whisper invents sentences on a keyboard click or a fan: "Thank you
            # for your attention.", "Shit." The model's own no-speech score says so.
            silent = bool(segs) and min(getattr(s, "no_speech_prob", 0.0) for s in segs) > 0.5
            return text, silent

        heard, silent = read(wake)
        if silent and not Ears._is_wake_text(heard):
            log.info("Wake check: noise (no speech) -> no")
            return None
        hit = Ears._is_wake_text(heard)
        if not hit and stt is not None and heard:
            second, _ = read(stt)
            if Ears._is_wake_text(second):
                log.info("Wake recheck: %r -> WAKE", second[:80])
                return second
            heard = heard or second
        log.info("Wake check: %r -> %s", heard[:80], "WAKE" if hit else "no")
        return heard if hit else None

    @staticmethod
    def _is_wake_text(heard: str) -> bool:
        return bool(_WAKE_ANY.search(heard)) or any(
            _near_wake(word) for word in heard.split()
        )

    @staticmethod
    def is_wake(wake, audio: np.ndarray) -> bool:
        return Ears.wake_text(wake, audio) is not None

    @staticmethod
    def _transcribe(stt, audio: np.ndarray) -> str:
        """Full-accuracy pass for the actual command (beam 5, VAD, the words it expects)."""
        segs, _ = stt.transcribe(
            Ears._gain(audio),
            language="en",
            beam_size=5,
            vad_filter=True,
            initial_prompt=_STT_HINTS,
        )
        return " ".join(seg.text for seg in segs).strip()

    def run(self) -> None:
        import sounddevice as sd

        wake, stt = self._models()
        log.info("Ears ready")
        while True:
            self.restart.clear()
            dev = pick_mic(self.app.s["mic"])
            try:
                with sd.InputStream(
                    samplerate=SR,
                    channels=1,
                    dtype="int16",
                    blocksize=CHUNK,
                    device=dev,
                ) as stream:
                    log.info(
                        "Listening on %s",
                        sd.query_devices(dev)["name"]
                        if dev is not None
                        else "default mic",
                    )
                    self._loop(stream, wake, stt)
            except Exception:
                log.warning("Microphone error; retrying in 5 s", exc_info=True)
                self.app.set_state("error")
                time.sleep(5)

    def _loop(self, stream, wake, stt) -> None:
        s = self.app.s
        mouth = self.app.mouth
        noise = 300.0
        # The 0.4 s before the trigger: the soft start of "Ul-tron" is under the
        # loudness bar, and Whisper hears nothing without it.
        pre: collections.deque = collections.deque(maxlen=5)
        paused_by = ""
        while not self.restart.is_set():
            chunk = stream.read(CHUNK)[0][:, 0]
            # The desktop ear is the wake-word owner and never yields. It used to
            # pause whenever the HUD page claimed the mic, and a forgotten HUD tab
            # (or one whose browser mic was blocked) left Ultron deaf for hours.
            why = "" if s["listening"] else "mic is off"
            if why:
                if paused_by != why:
                    log.info("Ears paused: %s", why)
                    paused_by = why
                self.app.set_state("paused")
                continue
            if paused_by:
                log.info("Ears resumed")
                paused_by = ""
            level = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
            # Ultron hears itself through the laptop speakers. That echo used to
            # form a "burst" transcribed as "Wake up" / "Playtone", and a loud
            # answer even looked like a fresh command. While the voice plays, and
            # for a moment after, the frames are dropped outright.
            if mouth.speaking or time.time() - mouth.last_spoke < ECHO_TAIL:
                pre.clear()
                self.app.set_state("speaking" if mouth.speaking else "idle")
                continue
            follow = (
                not mouth.speaking
                and time.time() - mouth.last_spoke < s["follow_up_s"]
                and self.app.conversing
            )
            # A quiet laptop mic peaks near 500, so the old 3x bar (plus a high
            # noise floor) missed "Ultron" said softly. 2.2x / 700: the 100% input
            # level puts normal speech well above this, while key clicks stay under.
            loud = level > max(noise * 2.2, 700)
            if follow and loud:
                self.app.set_state("hearing")
                self._hear(stream, stt, [*pre, chunk], noise)
                pre.clear()
            elif loud:
                frames, quiet, peak = [chunk], 0, level
                # Up to 1.6 s, or until 0.48 s of silence. Staying in needs a lower bar than
                # getting in: a quiet laptop mic dips below the trigger level mid-word.
                while len(frames) < 20 and quiet < 6:
                    c = stream.read(CHUNK)[0][:, 0]
                    frames.append(c)
                    lv = float(np.sqrt(np.mean(c.astype(np.float32) ** 2)))
                    peak = max(peak, lv)
                    quiet = quiet + 1 if lv < max(noise * 1.8, 250) else 0
                audio = np.concatenate([*pre, *frames]).astype(np.float32) / 32768.0
                audio = np.concatenate(
                    [audio, np.zeros(SR // 4, np.float32)]
                )  # Whisper mishears clipped endings
                log.info(
                    "Wake burst %.2fs, peak %.0f, noise %.0f",
                    len(audio) / SR,
                    peak,
                    noise,
                )
                frames = [*pre, *frames]
                pre.clear()
                heard = self.wake_text(wake, audio, stt)
                if heard:
                    mouth.stop()
                    self.app.set_state("hearing")
                    # The burst already ended in silence (quiet >= 0.48 s), so there
                    # is nothing left to collect: answer straight away instead of
                    # waiting another pause_s before transcribing.
                    self._hear(stream, stt, frames, noise, heard=heard, ended=quiet >= 6)
            else:
                pre.append(chunk)
                noise = noise * 0.98 + level * 0.02 if not mouth.speaking else noise
                self.app.set_state(
                    "speaking" if mouth.speaking else "follow" if follow else "idle"
                )

    def _hear(
        self,
        stream,
        stt,
        frames,
        noise,
        heard: str = "",
        ended: bool = False,
    ) -> None:
        """Collect the rest of the utterance, transcribe once, and hand it to the brain.

        ``heard`` is the tiny-model text when the wake word was already spotted (it is
        the fallback transcript if base.en returns nothing); ``ended`` says the burst
        already stopped in silence, so no extra waiting is needed.
        """
        s = self.app.s
        if not ended:
            start = last_voice = time.time()
            voiced = bool(frames)
            while time.time() - start < 20:
                chunk = stream.read(CHUNK)[0][:, 0]
                frames.append(chunk)
                if float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2))) > max(
                    noise * 2.5, 400
                ):
                    last_voice, voiced = time.time(), True
                if voiced and time.time() - last_voice > s["pause_s"]:
                    break
                if not voiced and time.time() - start > 5:
                    self.app.set_state("idle")
                    if heard:
                        self.app.mouth.say("Yes, sir?")
                        self.app.conversing = True
                    return
        audio = np.concatenate(frames).astype(np.float32) / 32768.0
        self.app.set_state("thinking")
        # beam 5 + the words Ultron hears most: as fast as greedy here, fewer mishearings
        # ("bug boundary"). For more accuracy set JARVIS_DESKTOP_STT=small (about 4x slower on CPU).
        text = self._transcribe(stt, audio)
        if not text:
            text = heard
        text = _strip_wake(text)
        log.info("Heard: %s", text[:200])
        if not text or _HALLUCINATION.match(text):
            if heard:  # only the name was said: ask, then listen in follow-up mode
                self.app.conversing = True
                self.app.mouth.say("Yes, sir?")
            self.app.set_state("idle")
            return
        if _STOP.match(text):
            self.app.mouth.stop()
            self.app.conversing = False
            return
        self.app.conversing = True
        threading.Thread(target=self.app.brain.ask, args=(text,), daemon=True).start()


# -- HUD window + floating widget ------------------------------------------------------------------

EDGE = next(
    (
        p
        for p in (
            Path(os.environ.get("ProgramFiles(x86)", ""))
            / "Microsoft/Edge/Application/msedge.exe",
            Path(os.environ.get("ProgramFiles", ""))
            / "Microsoft/Edge/Application/msedge.exe",
        )
        if p.is_file()
    ),
    None,
)


def open_hud() -> None:
    """Open the HUD in its own app window (no tabs, no address bar) once the web server is up."""

    def go():
        # Wait for Ultron's own HUD. Another app (e.g. a different vite site) may hold
        # the default port, so check the page itself, not just that the port is open.
        url = HUD
        for _ in range(120):
            env = os.environ.get("JARVIS_HUD_PORT", "")
            ports = [int(env)] if env.isdigit() else range(5173, 5183)
            port = next((p for p in ports if _is_hud(p)), None)
            if port:
                url = f"http://localhost:{port}/jarvis"
                break
            time.sleep(1)
        if EDGE:  # fixed exe paths, arg lists, no shell (semgrep false positive)
            subprocess.Popen(
                [str(EDGE), f"--app={url}", "--window-size=1280,820"],  # nosemgrep
                creationflags=NOWIN,
            )
        else:
            webbrowser.open(url)

    threading.Thread(target=go, daemon=True, name="jarvis-open-hud").start()


_MESH: dict = {}


def _mesh(shell: int = 260, inner: int = 80, links: int = 3):
    """Nodes on and inside a sphere, each wired to its nearest neighbours (fixed seed)."""
    if not _MESH:
        rng = np.random.default_rng(7)
        i = np.arange(shell)
        y = 1 - i / (shell - 1) * 2
        ring = np.sqrt(1 - y * y)
        a = np.pi * (3 - np.sqrt(5)) * i
        shell_pts = np.stack([np.cos(a) * ring, y, np.sin(a) * ring], 1) * rng.uniform(
            0.72, 1.04, (shell, 1)
        )
        d = rng.normal(size=(inner, 3))
        inner_pts = (
            d
            / np.linalg.norm(d, axis=1, keepdims=True)
            * (0.08 + rng.random((inner, 1)) ** 0.7 * 0.6)
        )
        pts = np.concatenate([shell_pts, inner_pts]).astype(np.float32)
        dist = ((pts[:, None] - pts[None]) ** 2).sum(-1)
        np.fill_diagonal(dist, 9)
        near = np.argsort(dist, 1)[:, :links]
        edges = np.array(
            sorted({(min(a, b), max(a, b)) for a, row in enumerate(near) for b in row})
        )
        _MESH.update(
            pts=pts,
            edges=edges,
            seed=rng.random(len(pts)).astype(np.float32) * 6.283,
            sparks=np.stack([rng.integers(0, len(edges), 40), rng.random(40)], 1),
        )
    return _MESH


def orb_frames(rgb, size: int = 96, n: int = 48, active: bool = False):
    """Ultron's mind for the floating orb: a churning red web with synapses firing, on a dark glass disc.

    Same idea as the HUD's neuralSphere.ts, pre-rendered as a seamless loop (one full turn over n frames).
    """
    from PIL import Image, ImageChops, ImageDraw, ImageFilter

    m = _mesh()
    pts, edges, seed, sparks = m["pts"], m["edges"], m["seed"], m["sparks"]
    big = size * 3
    c = big / 2
    col = np.array(rgb, np.float32)
    hot = np.array([255, 200, 170], np.float32)
    frames = []
    for i in range(n):
        th = (
            2 * np.pi * i / n
        )  # every motion below is a whole number of cycles per loop, so it loops cleanly
        R = big * 0.30 * (1 + 0.10 * np.sin(th) + (0.06 if active else 0))
        px, py, pz = pts[:, 0], pts[:, 1], pts[:, 2]
        k = (
            1
            + 0.2 * np.sin(px * 5.2 + th) * np.cos(py * 4.1 - th)
            + 0.13 * np.sin(pz * 6.3 + py * 2 + 2 * th)
            + (0.08 * np.sin(4 * th + seed * 3) if active else 0)
        )
        sw = th + 0.7 * np.sin(th + py * 2.4)
        x0, y0, z0 = px * k, py * k, pz * k
        x1 = x0 * np.cos(sw) + z0 * np.sin(sw)
        z1 = -x0 * np.sin(sw) + z0 * np.cos(sw)
        y2 = y0 * np.cos(0.35) - z1 * np.sin(0.35)
        z2 = y0 * np.sin(0.35) + z1 * np.cos(0.35)
        p = 3.2 / (3.2 - z2)
        X, Y = c + x1 * R * p, c + y2 * R * p
        img = Image.new("RGB", (big, big), (0, 0, 0))
        d = ImageDraw.Draw(img)
        # far strands first, dim; near strands bright and warmer
        order = np.argsort(z2[edges].mean(1))
        for a, b in edges[order]:
            depth = (z2[a] + z2[b]) / 4 + 0.5
            bend = 0.3 * np.sin(seed[a] * 5 + seed[b] + th)
            mx = (X[a] + X[b]) / 2 - (Y[b] - Y[a]) * bend
            my = (Y[a] + Y[b]) / 2 + (X[b] - X[a]) * bend
            u = np.linspace(0, 1, 5)
            cx = (1 - u) ** 2 * X[a] + 2 * (1 - u) * u * mx + u**2 * X[b]
            cy = (1 - u) ** 2 * Y[a] + 2 * (1 - u) * u * my + u**2 * Y[b]
            shade = col * (0.25 + 0.6 * depth) + hot * 0.25 * depth**3
            d.line(
                list(zip(cx, cy)),
                fill=tuple(np.clip(shade, 0, 255).astype(int)),
                width=1,
            )
        # synapses: currents running along strands (more and faster while Ultron is busy)
        count = 40 if active else 14
        for e, off in sparks[:count]:
            a, b = edges[int(e)]
            u = (off + i / n * (3 if active else 1)) % 1
            t0 = max(0.0, u - 0.6)
            d.line(
                [
                    (X[a] + (X[b] - X[a]) * t0, Y[a] + (Y[b] - Y[a]) * t0),
                    (X[a] + (X[b] - X[a]) * u, Y[a] + (Y[b] - Y[a]) * u),
                ],
                fill=(255, 170, 140),
                width=2,
            )
            hx, hy = X[a] + (X[b] - X[a]) * u, Y[a] + (Y[b] - Y[a]) * u
            d.ellipse((hx - 2.5, hy - 2.5, hx + 2.5, hy + 2.5), fill=(255, 240, 230))
        # bloom + white-hot core
        glow = img.filter(ImageFilter.GaussianBlur(big * 0.02))
        img = ImageChops.add(ImageChops.add(img, glow), glow)
        core = Image.new("RGB", (big, big), (0, 0, 0))
        r = float(big * (0.07 + 0.015 * np.sin(2 * th) + (0.03 if active else 0)))
        ImageDraw.Draw(core).ellipse((c - r, c - r, c + r, c + r), fill=(255, 230, 215))
        img = ImageChops.add(img, core.filter(ImageFilter.GaussianBlur(r * 0.8)))
        haze = Image.new("RGB", (big, big), (0, 0, 0))
        hr = big * 0.4
        ImageDraw.Draw(haze).ellipse(
            (c - hr, c - hr, c + hr, c + hr), fill=tuple(int(v * 0.35) for v in rgb)
        )
        img = ImageChops.add(img, haze.filter(ImageFilter.GaussianBlur(big * 0.12)))
        # No disc, no boundary: the mesh floats on full transparency. Alpha comes
        # from the render's own brightness, so only the glowing web/synapses/core
        # show and everything dark reads as empty space.
        out = img.convert("RGBA")
        alpha = img.convert("L").point(lambda v: 0 if v < 8 else min(255, int(v * 1.7)))
        out.putalpha(alpha)
        frames.append(out.resize((size, size), Image.LANCZOS))
    return frames


class Widget:
    """Small always-on-top orb: dim when idle, bright while you talk to Jarvis. Click = open Jarvis, drag = move."""

    KEY = "#010203"  # this colour is see-through on Windows
    ALPHA = {
        "idle": 0.9,
        "follow": 1.0,
        "hearing": 1.0,
        "thinking": 1.0,
        "speaking": 1.0,
        "paused": 0.55,
        "error": 0.9,
        "starting": 0.6,
    }
    ACTIVE = ("hearing", "thinking", "speaking", "follow")
    SIZE = 96

    def __init__(self, app: JarvisApp):
        import tkinter as tk

        self.app = app
        self.SIZE = round(
            96 * ctypes.windll.user32.GetDpiForSystem() / 96
        )  # same look at any display scale
        self.root = tk.Tk()
        self.root.withdraw()
        self.win = tk.Toplevel(self.root)
        self.win.overrideredirect(True)
        self.win.attributes(
            "-topmost", True, "-transparentcolor", self.KEY, "-alpha", 0.4
        )
        self.win.configure(bg=self.KEY)
        self.LABEL_H = round(self.SIZE * 0.3)
        self.canvas = tk.Canvas(
            self.win,
            width=self.SIZE,
            height=self.SIZE + self.LABEL_H,
            bg=self.KEY,
            highlightthickness=0,
            bd=0,
        )
        self.canvas.pack()
        self.img = self.canvas.create_image(0, 0, anchor="nw")
        # "ULTRON" under the orb — shadow first for legibility on any wallpaper.
        font = ("Segoe UI", max(10, round(self.SIZE * 0.16)), "bold")
        ty = self.SIZE + self.LABEL_H // 2
        self.canvas.create_text(
            self.SIZE // 2 + 1, ty + 1, text="ULTRON", fill="#1a0202", font=font
        )
        self.canvas.create_text(
            self.SIZE // 2, ty, text="ULTRON", fill="#ff3b2e", font=font
        )
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        x, y = app.s.get("widget_pos") or (sw - self.SIZE - 24, sh - self.SIZE - 90)
        # keep it on screen, counting every monitor (the virtual desktop)
        m = ctypes.windll.user32.GetSystemMetrics
        vx, vy, vw, vh = m(76), m(77), m(78), m(79)
        x, y = (
            min(max(vx, x), vx + vw - self.SIZE),
            min(max(vy, y), vy + vh - self.SIZE),
        )
        self.win.geometry(f"{self.SIZE}x{self.SIZE + self.LABEL_H}+{x}+{y}")
        self.frames: dict[str, list] = {}
        self.tick, self.press, self.shown = 0, None, None
        # Rendering all looks takes a few seconds, so do it off the UI thread.
        self.pil: dict[str, list] = {}

        def render():
            try:
                for st in (
                    "idle",
                    "starting",
                    "paused",
                    "hearing",
                    "speaking",
                    "thinking",
                    "follow",
                    "error",
                ):
                    self.pil[st] = orb_frames(
                        JarvisApp.COLORS[st], self.SIZE, active=st in self.ACTIVE
                    )
            except Exception:
                log.exception("Orb rendering failed")

        threading.Thread(target=render, daemon=True, name="ultron-orb").start()
        self.menu = tk.Menu(self.win, tearoff=0)
        self.menu.add_command(label="Open Ultron", command=open_hud)
        self.menu.add_command(label="Hide this widget", command=app.toggle_widget)
        for ev, fn in (
            ("<ButtonPress-1>", self._down),
            ("<B1-Motion>", self._drag),
            ("<ButtonRelease-1>", self._up),
            ("<Button-3>", lambda e: self.menu.tk_popup(e.x_root, e.y_root)),
        ):
            self.canvas.bind(ev, fn)
        self._frame()

    def _down(self, e):
        self.press = [e.x_root, e.y_root, self.win.winfo_x(), self.win.winfo_y(), False]

    def _drag(self, e):
        x0, y0, wx, wy, moved = self.press
        dx, dy = e.x_root - x0, e.y_root - y0
        if moved or abs(dx) + abs(dy) > 4:
            self.press[4] = True
            self.win.geometry(f"+{wx + dx}+{wy + dy}")

    def _up(self, _e):
        if self.press and self.press[4]:
            self.app.s["widget_pos"] = [self.win.winfo_x(), self.win.winfo_y()]
            save_settings(self.app.s)
        else:
            open_hud()
        self.press = None

    def _frame(self):
        if self.app.done:
            self.root.destroy()
            return
        state = self.app.state or "starting"
        visible = self.app.s.get("widget", True)
        if visible != self.shown:
            (self.win.deiconify if visible else self.win.withdraw)()
            self.shown = visible
        if visible:
            self.win.attributes("-topmost", True, "-alpha", self.ALPHA[state])
            from PIL import ImageTk

            for st in (
                state,
                "idle",
            ):  # the idle look stands in until this state's frames are drawn
                if st not in self.frames and st in self.pil:
                    self.frames[st] = [ImageTk.PhotoImage(f) for f in self.pil[st]]
            frames = self.frames.get(state) or self.frames.get("idle")
            if frames:
                self.tick += 1
                i = (
                    self.tick if state in self.ACTIVE else self.tick // 2
                )  # calm states turn slowly
                self.canvas.itemconfigure(self.img, image=frames[i % len(frames)])
        self.root.after(70, self._frame)

    def run(self):
        self.root.mainloop()


# -- tray app -----------------------------------------------------------------------------------


class JarvisApp:
    COLORS = {
        "idle": (255, 40, 30),
        "follow": (255, 90, 40),
        "hearing": (255, 70, 50),
        "thinking": (255, 150, 30),
        "speaking": (255, 30, 20),
        "paused": (110, 110, 110),
        "error": (180, 0, 200),
        "starting": (110, 110, 110),
    }
    TIPS = {
        "idle": 'Ultron: say "Ultron"',
        "follow": "Ultron: listening for your follow-up",
        "hearing": "Ultron: hearing you",
        "thinking": "Ultron: thinking",
        "speaking": "Ultron: speaking",
        "paused": "Ultron: microphone off",
        "error": "Ultron: microphone problem (see desktop.log)",
        "starting": "Ultron: starting up",
    }

    def __init__(self):
        self.s = load_settings()
        self.mouth = Mouth(self.s)
        self.brain = Brain(self.mouth)
        self.ears = Ears(self)
        self.hud_listening = False
        self.conversing = False
        self.state = ""
        self.icon = None
        self.done = False

    def _image(self, rgb):
        from PIL import Image, ImageDraw

        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((4, 4, 60, 60), outline=rgb + (255,), width=6)
        d.ellipse((22, 22, 42, 42), fill=rgb + (255,))
        return img

    def set_state(self, state: str) -> None:
        if state == self.state or self.icon is None:
            return
        self.state = state
        self.icon.icon = self._image(self.COLORS[state])
        self.icon.title = self.TIPS[state]

    def _events(self) -> None:
        """Speak reminders / morning brief and pause while the HUD listens."""
        while True:
            try:
                d = httpx.get(
                    f"{API}/v1/jarvis/events", params={"client": "desktop"}, timeout=5
                ).json()
                self.hud_listening = bool(d.get("hud_listening"))
                for ev in d.get("events", []):
                    if (
                        time.time() - ev.get("ts", 0) < 600
                    ):  # don't read out stale reminders
                        self.mouth.say(_persona(ev["text"]))
                        if self.icon is not None:
                            self.icon.notify(ev["text"][:250], "Ultron")
            except Exception:
                pass
            time.sleep(4)

    def _toggle(self, key: str):
        def fn(_icon, _item):
            self.s[key] = not self.s[key]
            save_settings(self.s)
            if key == "listening" and not self.s[key]:
                self.mouth.stop()

        return fn

    def _set_mic(self, name: str):
        def fn(_icon, _item):
            self.s["mic"] = name
            save_settings(self.s)
            self.ears.restart.set()

        return fn

    def menu(self):
        import pystray
        from pystray import MenuItem as Item

        mics = [
            Item(
                n,
                self._set_mic(n),
                checked=lambda _i, n=n: self.s["mic"] == n,
                radio=True,
            )
            for n in list_mics()
        ]
        return pystray.Menu(
            Item("Open Ultron", lambda *_: open_hud(), default=True),
            Item(
                "Floating widget (Ctrl+Alt+U)",
                lambda *_: self.toggle_widget(),
                checked=lambda _i: self.s.get("widget", True),
            ),
            Item(
                'Listening ("Ultron")',
                self._toggle("listening"),
                checked=lambda _i: self.s["listening"],
            ),
            Item(
                "Private voice (offline, robotic)",
                self._toggle("private_voice"),
                checked=lambda _i: self.s["private_voice"],
            ),
            Item("Microphone", pystray.Menu(*mics)),
            Item(
                "Start with Windows",
                lambda *_: set_autostart(not autostart_on()),
                checked=lambda _i: autostart_on(),
            ),
            pystray.Menu.SEPARATOR,
            Item("Quit Ultron", self.quit),
        )

    def toggle_widget(self) -> None:
        self.s["widget"] = not self.s.get("widget", True)
        save_settings(self.s)

    def _hotkey(self) -> None:
        """Ctrl+Alt+U shows/hides the floating orb from anywhere on the desktop."""
        import ctypes
        from ctypes import wintypes

        try:
            if not ctypes.windll.user32.RegisterHotKey(None, 1, 0x0003, 0x55):
                log.warning("Ctrl+Alt+U is already taken; overlay hotkey off")
                return
            log.info("Overlay hotkey: Ctrl+Alt+U")
            msg = wintypes.MSG()
            while ctypes.windll.user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == 0x0312:  # WM_HOTKEY
                    self.toggle_widget()
        except Exception:
            log.warning("Overlay hotkey could not start", exc_info=True)

    def quit(self, icon, _item) -> None:
        self.mouth.stop()
        stop_services()
        self.done = True
        icon.stop()

    def _boot(self) -> None:
        self.set_state("starting")
        Ears.fix_mic_level()
        ensure_services()
        threading.Thread(target=self._events, daemon=True, name="jarvis-events").start()
        threading.Thread(target=self._hotkey, daemon=True, name="jarvis-hotkey").start()
        threading.Thread(target=self.ears.run, daemon=True, name="jarvis-ears").start()
        self.mouth.say("Ultron online.")

    def run(self) -> None:
        import pystray

        self.icon = pystray.Icon(
            "ultron",
            self._image(self.COLORS["starting"]),
            "Ultron: starting up",
            self.menu(),
        )
        threading.Thread(target=self._boot, daemon=True, name="jarvis-boot").start()
        self.icon.run_detached()  # tray runs in the background; the widget needs the main thread
        Widget(self).run()


def main() -> None:
    HOME_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        filename=HOME_DIR / "desktop.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # no line per 4-second poll
    # One copy only (a second one would answer every question twice).
    ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\JarvisDesktop")
    if ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
        if "--open" in sys.argv:  # already running: the shortcut just opens the window
            open_hud()
            time.sleep(3)
        return
    try:  # draw the orb at real pixels (sharp) instead of letting Windows stretch it
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    load_env()
    if "--open" in sys.argv:
        open_hud()
    try:
        JarvisApp().run()
    except Exception:
        log.exception("Jarvis desktop crashed")
        raise


if __name__ == "__main__":
    if "--check" in sys.argv:  # quick self-check, no mic or tray
        assert (
            _WAKE_PREFIX.sub("", "Hey Ultron, what's the time?").strip()
            == "what's the time?"
        )
        assert (
            _WAKE_PREFIX.match(" He Ultron")
            and _WAKE_PREFIX.match("Altron.")
            and not _WAKE_PREFIX.match("Ultraviolet light")
        )
        assert _HALLUCINATION.match("Thank you.") and not _HALLUCINATION.match(
            "thank you for the help"
        )
        assert _STOP.match("stop") and not _STOP.match("stop the music")
        # The name as Whisper misspells it, with and without the leading "hey".
        assert _near_wake("Alton") and _near_wake("Ultro") and _near_wake("ultra")
        assert not _near_wake("ultraviolet") and not _near_wake("electron")
        assert _strip_wake("Ultron, open youtube") == "open youtube"
        assert _strip_wake("Alton open youtube and search for x") == "open youtube and search for x"
        assert _strip_wake("Hey Ultron") == ""
        print("mic:", pick_mic(""), list_mics())
        print("desktop checks ok")
    elif "--mic-test" in sys.argv:
        # Record from the real mic and show exactly what the ears would hear.
        import sounddevice as sd

        secs = 5.0
        for arg in sys.argv:
            if arg.startswith("--seconds="):
                secs = float(arg.split("=", 1)[1])
        wake, stt = Ears._models()
        print(f"Listening on {sd.query_devices(pick_mic(''))['name']} for {secs:.0f}s...")
        audio = sd.rec(int(SR * secs), samplerate=SR, channels=1, dtype="int16")
        sd.wait()
        audio = audio[:, 0].astype(np.float32) / 32768.0
        t0 = time.perf_counter()
        heard = Ears.wake_text(wake, audio)
        t_wake = time.perf_counter() - t0
        t0 = time.perf_counter()
        text = Ears._transcribe(stt, audio)
        t_stt = time.perf_counter() - t0
        print(f"wake  {t_wake:4.2f}s  {heard!r}")
        print(f"stt   {t_stt:4.2f}s  {text!r}")
        print(f"after stripping the name: {_strip_wake(text)!r}")
    else:
        main()
