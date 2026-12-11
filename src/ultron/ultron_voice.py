"""Ultron's voice: a deep Edge neural voice plus a metallic, layered effect.

Used by the desktop app, the HUD (/v1/jarvis/speak) and Telegram voice notes.
ponytail: plain numpy/scipy filters (comb + doubling + ring mod), no DSP library.
Tune with ULTRON_VOICE / ULTRON_PITCH / ULTRON_FX (0 = clean, 1 = default, 2 = heavy).
"""

from __future__ import annotations

import asyncio
import io
import os
import threading

import numpy as np

VOICE = os.environ.get("ULTRON_VOICE", "en-US-ChristopherNeural")
PITCH = os.environ.get("ULTRON_PITCH", "-12Hz")
RATE = os.environ.get("ULTRON_RATE", "-6%")

# Short stock lines ("It's 8:22 PM.", "Opened notepad.") repeat all day and every
# Edge call costs ~2.5 s, so keep the rendered audio. 32 clips ~ 6 MB.
_CACHE: dict[tuple[str, str | None], tuple[np.ndarray, int]] = {}
_CACHE_MAX = 32
_CACHE_LOCK = threading.Lock()


def fx(audio: np.ndarray, sr: int, amount: float | None = None) -> np.ndarray:
    """Metallic resonance + a second, slightly late voice + a faint digital buzz."""
    from scipy.signal import butter, lfilter

    k = float(os.environ.get("ULTRON_FX", "1")) if amount is None else amount
    x = audio.mean(axis=1) if audio.ndim > 1 else audio
    x = x.astype(np.float32)
    if k <= 0:
        return x
    d = int(sr * 0.0085)  # ~118 Hz comb = hollow metal-mask ring
    a = np.zeros(d + 1)
    a[0], a[d] = 1.0, -0.5
    comb = lfilter([1.0], a, x)
    late = np.concatenate([np.zeros(int(sr * 0.021), np.float32), x])[
        : len(x)
    ]  # layered "many voices"
    b, a2 = butter(2, 260 / (sr / 2))
    low = lfilter(b, a2, x)
    t = np.arange(len(x)) / sr
    ring = x * np.sin(2 * np.pi * 46 * t)
    y = x + k * (0.32 * comb + 0.28 * late + 0.55 * low + 0.12 * ring)
    peak = float(np.max(np.abs(y))) or 1.0
    return (y / peak * 0.9).astype(np.float32)


_PIPER_PATH = os.environ.get(
    "ULTRON_PIPER_MODEL",
    os.path.expanduser(r"~\.openjarvis\piper\en_GB-alan-medium.onnx"),
)
_PIPER = None
_PIPER_LOCK = threading.Lock()
# "piper" (local, ~0.5 s per sentence) unless the user picked a specific Edge voice.
_TTS = os.environ.get("ULTRON_TTS", "piper").strip().lower()


def _piper_voice():
    global _PIPER
    if _PIPER is None:
        try:
            from piper_tts import PiperVoice
        except Exception:  # older package name
            from piper import PiperVoice
        _PIPER = PiperVoice.load(_PIPER_PATH)
    return _PIPER


def _synth_piper(text: str) -> tuple[np.ndarray, int]:
    """Local neural voice: no network, ~0.5 s for a sentence (Edge TTS: ~2.6 s)."""
    try:
        from piper_tts import SynthesisConfig
    except Exception:
        from piper import SynthesisConfig

    cfg = SynthesisConfig(length_scale=1.03)
    with _PIPER_LOCK:
        chunks = list(_piper_voice().synthesize(text, cfg))
    if not chunks:
        raise RuntimeError("piper returned no audio")
    pcm = b"".join(c.audio_int16_bytes for c in chunks)
    sr = chunks[0].sample_rate
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    return fx(audio, sr), sr


def _synth_edge(text: str, voice: str | None) -> tuple[np.ndarray, int]:
    import edge_tts
    import soundfile as sf

    async def grab() -> bytes:
        buf = b""
        async for chunk in edge_tts.Communicate(
            text, voice or VOICE, rate=RATE, pitch=PITCH
        ).stream():
            if chunk["type"] == "audio":
                buf += chunk["data"]
        return buf

    data, sr = sf.read(io.BytesIO(asyncio.run(grab())), dtype="float32")
    return fx(data, sr), sr


def synth(text: str, voice: str | None = None) -> tuple[np.ndarray, int]:
    """Text -> (mono float32 audio with the Ultron effect, sample rate).

    Piper runs on this PC (free, offline, ~0.5 s); Edge TTS is the fallback and
    still used when a specific Edge voice was chosen.
    """
    key = (text, voice, _TTS)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        return hit

    out: tuple[np.ndarray, int] | None = None
    if _TTS != "edge" and not voice and os.path.exists(_PIPER_PATH):
        try:
            out = _synth_piper(text)
        except Exception:
            out = None
    if out is None:
        out = _synth_edge(text, voice)

    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = out
    return out


def warm() -> None:
    """Load the voice model and render the boot line once (cold start: ~2 s)."""
    try:
        synth("Ultron online, sir.")
    except Exception:
        pass


def wav_bytes(
    audio: np.ndarray, sr: int, fmt: str = "WAV", subtype: str | None = None
) -> bytes:
    import soundfile as sf

    out = io.BytesIO()
    sf.write(out, audio, sr, format=fmt, subtype=subtype)
    return out.getvalue()


if __name__ == "__main__":
    import sys

    sr = 24000
    tone = np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype(np.float32) * 0.5
    y = fx(tone, sr)
    assert (
        y.shape == tone.shape and np.max(np.abs(y)) <= 0.91 and not np.allclose(y, tone)
    )
    assert np.allclose(fx(tone, sr, 0), tone)
    print("ultron fx ok")
    if len(sys.argv) > 1:  # python -m ultron.ultron_voice out.wav "text"
        a, r = synth(
            sys.argv[2] if len(sys.argv) > 2 else "I am Ultron. How can I help, sir?"
        )
        open(sys.argv[1], "wb").write(wav_bytes(a, r))
        print("wrote", sys.argv[1])
