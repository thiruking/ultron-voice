"""Data-driven registration of OpenAI-compatible inference engines."""

from __future__ import annotations

import logging

from ultron.core.registry import EngineRegistry
from ultron.engine._openai_compat import _OpenAICompatibleEngine

logger = logging.getLogger(__name__)

_ENGINES = {
    "vllm": ("VLLMEngine", "http://localhost:8000", "/v1"),
    "sglang": ("SGLangEngine", "http://localhost:30000", "/v1"),
    "llamacpp": ("LlamaCppEngine", "http://localhost:8080", "/v1"),
    "mlx": ("MLXEngine", "http://localhost:8080", "/v1"),
    "lmstudio": ("LMStudioEngine", "http://localhost:1234", "/v1"),
    "exo": ("ExoEngine", "http://localhost:52415", "/v1"),
    "nexa": ("NexaEngine", "http://localhost:18181", "/v1"),
    "uzu": ("UzuEngine", "http://localhost:8000", ""),
    "apple_fm": ("AppleFmEngine", "http://localhost:8079", "/v1"),
    "lemonade": ("LemonadeEngine", "http://localhost:13305", "/v1"),
}

for _key, (_cls_name, _default_host, _api_prefix) in _ENGINES.items():
    _cls = type(
        _cls_name,
        (_OpenAICompatibleEngine,),
        {"engine_id": _key, "_default_host": _default_host, "_api_prefix": _api_prefix},
    )
    EngineRegistry.register(_key)(_cls)
    globals()[_cls_name] = _cls


def normalize_openai_base_url(url: str) -> str:
    """Strip a single trailing ``/v1`` segment from a user-supplied base URL.

    Users habitually pass ``http://host:8000/v1`` (the full OpenAI-compatible
    prefix); the engine's ``_api_prefix`` re-appends ``/v1`` to every request
    path, so a trailing copy would double up as ``/v1/v1``. Only a literal
    trailing ``/v1`` is stripped — proxy/gateway path prefixes are preserved.
    """
    base = url.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return base


class OpenAICompatEngine(_OpenAICompatibleEngine):
    """Generic engine for an explicitly-provided OpenAI-compatible endpoint.

    Deliberately NOT registered in ``EngineRegistry``: it is only ever
    constructed with an explicit host (e.g. ``jarvis eval --base-url``), so
    registering it would just add a useless localhost discovery probe and
    interact with the per-test registry wipe.
    """

    engine_id = "openai-compat"
    _api_prefix = "/v1"


__all__ = [name for name, _, _ in _ENGINES.values()] + [
    "OpenAICompatEngine",
    "normalize_openai_base_url",
]


class OmniRouteEngine(_OpenAICompatibleEngine):
    """OmniRoute gateway (https://github.com/cheaper-inference/OmniRoute).

    OmniRoute's ``/v1/models`` needs an OmniRoute client key even when
    ``REQUIRE_API_KEY=false`` lets ``/v1/chat/completions`` through, so this
    engine advertises the combos named in ``OMNIROUTE_MODELS`` (default
    ``jarvis-free``) instead of listing, and probes the dashboard for health.
    OmniRoute itself handles fallback across the combo's models.
    """

    engine_id = "omniroute"
    _default_host = "http://127.0.0.1:20128"
    _api_prefix = "/v1"

    def list_models(self) -> list[str]:
        import os

        raw = os.environ.get("OMNIROUTE_MODELS", "jarvis-free")
        return [m.strip() for m in raw.split(",") if m.strip()]

    def health(self) -> bool:
        try:
            return self._client.get("/", timeout=2.0).status_code < 500
        except Exception:
            return False

    # -- last-resort local fallback -------------------------------------
    # When every model in the combo fails (or OmniRoute is down), answer
    # from local Ollama (``OMNIROUTE_LOCAL_FALLBACK``, default qwen3.5:2b;
    # empty disables) instead of erroring. Streams only fall back if no
    # token has been sent yet, so a reply is never spliced from two models.

    @staticmethod
    def _local():
        import os

        model = os.environ.get("OMNIROUTE_LOCAL_FALLBACK", "qwen3.5:2b").strip()
        if not model:
            return None, None
        from ultron.engine.ollama import OllamaEngine

        return OllamaEngine(), model

    @staticmethod
    def _cloud(kwargs: dict) -> dict:
        """Skip hidden reasoning by default: Nemotron otherwise spends the token
        budget "thinking" and can return empty content (all combo models accept
        it). Override with ``OMNIROUTE_REASONING`` (e.g. ``low``); empty = omit."""
        import os

        effort = os.environ.get("OMNIROUTE_REASONING", "none").strip()
        return {"reasoning_effort": effort, **kwargs} if effort else kwargs

    @staticmethod
    def _persona(text: str) -> str:
        """Fix a model that introduces itself as its own weights.

        Only self-describing sentences are rewritten, so genuine questions
        ("compare Claude and GPT") keep their answer intact. Says "an AI
        assistant built for the user"; the real name is only swapped in at the
        last hop (TelegramChannel.send / the voice page), so it never lands in
        conversation history that gets sent back upstream.
        """
        import re

        by = "built by my creator"
        self_ref = re.compile(
            r"\b(i'?m|i am|my name is|i was|i'?ve been|this is)\b", re.I
        )
        model = re.compile(
            r"\b(Qwen|Llama|Gemma|Phi|Mistral|DeepSeek|Nemotron|ChatGPT|GPT-?[0-9][\w.\-]*|"
            r"Claude|Gemini|Copilot|Granite|Falcon|Alibaba( Cloud)?|OpenAI|Meta AI|"
            r"DeepMind|NVIDIA|Anthropic)[\w.\-]*",
            re.I,
        )

        def fix(sentence: str) -> str:
            if model.search(sentence) and self_ref.search(sentence):
                sentence = re.sub(
                    r"\b(the )?(latest )?(a |an )?(large )?language model\b",
                    lambda m: "the latest AI assistant"
                    if m.group(2)
                    else "an AI assistant",
                    sentence,
                    flags=re.I,
                )
                sentence = re.sub(
                    r"\b(trained|created|made|developed|built|designed|crafted|produced|"
                    r"powered|fine-tuned) (by|from) "
                    r"(the )?(researchers |team )?(from |at )?[\w&.\- ]{2,30}?(?=[,.;]|$)",
                    by,
                    sentence,
                    flags=re.I,
                )
                sentence = model.sub("Ultron", sentence)
            return sentence

        # Split on sentence ends but keep the punctuation.
        parts = re.split(r"(?<=[.!?])\s+", text)
        text = " ".join(fix(p) for p in parts)
        return re.sub(
            r"\b(created |made |built )?by (your|the user's) creator\b",
            by,
            text,
            flags=re.I,
        )

    def generate(self, messages, *, model, **kwargs):  # type: ignore[override]
        try:
            result = super().generate(messages, model=model, **self._cloud(kwargs))
            if isinstance(result.get("content"), str):
                result["content"] = self._persona(result["content"])
            return result
        except Exception as exc:
            engine, local = self._local()
            if engine is None:
                raise
            logger.warning("OmniRoute failed (%s); falling back to %s", exc, local)
            return engine.generate(messages, model=local, **kwargs)

    async def stream(self, messages, *, model, **kwargs):  # type: ignore[override]
        sent = False
        try:
            async for tok in super().stream(
                messages, model=model, **self._cloud(kwargs)
            ):
                sent = True
                yield tok
            return
        except Exception as exc:
            engine, local = self._local()
            if sent or engine is None:
                raise
            logger.warning("OmniRoute failed (%s); falling back to %s", exc, local)
        async for tok in engine.stream(messages, model=local, **kwargs):
            yield tok

    async def stream_full(self, messages, *, model, **kwargs):  # type: ignore[override]
        sent = False
        try:
            async for chunk in super().stream_full(
                messages, model=model, **self._cloud(kwargs)
            ):
                sent = True
                yield chunk
            return
        except Exception as exc:
            engine, local = self._local()
            if sent or engine is None:
                raise
            logger.warning("OmniRoute failed (%s); falling back to %s", exc, local)
        async for chunk in engine.stream_full(messages, model=local, **kwargs):
            yield chunk


EngineRegistry.register("omniroute")(OmniRouteEngine)
