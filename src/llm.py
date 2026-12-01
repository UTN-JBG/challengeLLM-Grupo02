"""
Cliente LLM desacoplado del agente (Fase 2 del plan de resolución).

Un único interfaz ``chat()`` con tres backends intercambiables por variable de
entorno, para poder iterar en la PC del equipo y ejecutar el runtime real en
Google Colab GPU T4 sin cambiar una línea del pipeline:

  LLM_PROVIDER=openai_compat  -> OpenAI-compatible vía httpx
                                 (Ollama local en Windows, APIs cloud, etc.)
  LLM_PROVIDER=llama_cpp      -> llama-cpp-python en proceso (runtime Colab,
                                 descarga el GGUF desde LOCAL_MODEL_PATH)
  LLM_PROVIDER=script          -> doble de prueba con respuestas prefijadas

Variables de entorno relevantes:
  LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL, LLM_API_KEY, LLM_TIMEOUT_S,
  LLM_MAX_TOKENS, LLAMA_N_CTX, LLAMA_N_GPU_LAYERS
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

# Carga .env del repo si existe (python-dotenv viene en requirements.txt).
# `override=False` (default): las variables ya presentes en el entorno ganan.
try:
    from dotenv import load_dotenv as _load_dotenv

    _load_dotenv()
except Exception:  # pragma: no cover - dotenv opcional
    pass

__all__ = [
    "LLMResponse",
    "LLMError",
    "BaseLLM",
    "OpenAICompatLLM",
    "LlamaCppLLM",
    "ScriptedLLM",
    "build_llm",
    "extract_json",
    "estimate_tokens",
]


class LLMError(RuntimeError):
    """Fallo irrecuperable en una llamada al LLM (timeout, HTTP 5xx, formato)."""


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    llm_calls: int = 1
    model: str = ""
    latency_s: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def estimate_tokens(text: str) -> int:
    """Estimación de respaldo (~4 caracteres por token).

    Sólo se usa cuando el backend no informa ``usage``; los backends principales
    (Ollama / llama-cpp-python) sí lo informan.
    """
    return max(1, int(len(text or "") / 4))


class BaseLLM:
    """Interfaz mínima común de todos los backends."""

    name: str = "base"

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 400,
        timeout: float | None = None,
    ) -> LLMResponse:  # pragma: no cover - interfaz
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Backend OpenAI-compatible (Ollama local / APIs cloud)
# --------------------------------------------------------------------------- #


class OpenAICompatLLM(BaseLLM):
    name = "openai_compat"

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 1,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or "not-needed"
        self.timeout = timeout
        self.max_retries = max(0, max_retries)

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 400,
        timeout: float | None = None,
    ) -> LLMResponse:
        import httpx

        url = f"{self.base_url}/chat/completions"
        call_timeout = float(timeout) if timeout else self.timeout
        payload = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error: Exception | None = None
        started = time.perf_counter()
        # Presupuesto total repartido entre intentos: el llamador (agente) acota
        # `timeout` al tiempo que le queda de caso, así que un reintento nunca lo
        # hace pasar del presupuesto.
        per_attempt = call_timeout / (self.max_retries + 1)
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=per_attempt) as client:
                    resp = client.post(url, json=payload, headers=headers)
                if resp.status_code >= 400:
                    raise LLMError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                data = resp.json()
                break
            except LLMError as exc:
                last_error = exc
            except Exception as exc:  # timeout / red
                last_error = exc
            if attempt < self.max_retries:
                time.sleep(0.5 * (attempt + 1))
        else:
            raise LLMError(f"falló la llamada a {url}: {last_error}")

        latency = time.perf_counter() - started
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"respuesta sin choices válido: {str(data)[:200]}") from exc

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or estimate_tokens(_join(messages)))
        completion_tokens = int(
            usage.get("completion_tokens") or estimate_tokens(text)
        )
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            llm_calls=1,
            model=str(data.get("model") or self.model),
            latency_s=latency,
            raw={"id": data.get("id")},
        )


def _join(messages: Sequence[dict[str, str]]) -> str:
    return " ".join(m.get("content", "") for m in messages)


# --------------------------------------------------------------------------- #
# Backend llama-cpp-python (runtime real en Google Colab GPU T4)
# --------------------------------------------------------------------------- #

_LLAMA_CACHE: dict[str, Any] = {}


class LlamaCppLLM(BaseLLM):
    name = "llama_cpp"

    def __init__(
        self,
        model_path: str | None = None,
        n_ctx: int = 16384,
        n_gpu_layers: int = -1,
        timeout: float = 180.0,
    ) -> None:
        if not model_path:
            raise LLMError(
                "LLM_PROVIDER=llama_cpp requiere LOCAL_MODEL_PATH con la ruta del GGUF "
                "(lo exporta la Celda 3 del notebook de Colab)."
            )
        self.model_path = model_path
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.timeout = timeout
        self._llama = None

    def _model(self) -> Any:
        if self._llama is None:
            key = f"{self.model_path}|{self.n_ctx}|{self.n_gpu_layers}"
            cached = _LLAMA_CACHE.get(key)
            if cached is None:
                try:
                    from llama_cpp import Llama
                except ImportError as exc:  # pragma: no cover - sólo en Colab
                    raise LLMError(
                        "llama-cpp-python no está instalado (Celda 2 del notebook de Colab)."
                    ) from exc
                cached = Llama(
                    model_path=self.model_path,
                    n_ctx=self.n_ctx,
                    n_gpu_layers=self.n_gpu_layers,
                    verbose=False,
                )
                _LLAMA_CACHE[key] = cached
            self._llama = cached
        return self._llama

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 400,
        timeout: float | None = None,
    ) -> LLMResponse:
        # llama.cpp corre en el mismo proceso: no existe timeout por llamada,
        # por eso el agente acota turnos y presupuesto de caso por fuera.
        llama = self._model()
        started = time.perf_counter()
        try:
            data = llama.create_chat_completion(
                messages=list(messages),
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:  # pragma: no cover - sólo en Colab
            raise LLMError(f"llama-cpp falló: {exc}") from exc
        latency = time.perf_counter() - started

        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("respuesta de llama-cpp sin choices válido") from exc

        usage = data.get("usage") or {}
        if usage.get("prompt_tokens") is not None:
            prompt_tokens = int(usage["prompt_tokens"])
            completion_tokens = int(usage.get("completion_tokens") or estimate_tokens(text))
        else:  # pragma: no cover - depende de la versión instalada
            try:
                prompt_bytes = _render_messages(messages).encode("utf-8")
                prompt_tokens = len(llama.tokenize(prompt_bytes, add_bos=True))
                completion_bytes = text.encode("utf-8")
                completion_tokens = len(llama.tokenize(completion_bytes, add_bos=False))
            except Exception:
                prompt_tokens = estimate_tokens(_render_messages(messages))
                completion_tokens = estimate_tokens(text)

        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            llm_calls=1,
            model=os.path.basename(self.model_path),
            latency_s=latency,
        )


def _render_messages(messages: Sequence[dict[str, str]]) -> str:
    return "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in messages)


# --------------------------------------------------------------------------- #
# Doble de prueba determinista (tests de contrato, sin inferencia)
# --------------------------------------------------------------------------- #


class ScriptedLLM(BaseLLM):
    """Devuelve respuestas prefijadas en orden; registra los prompts recibidos."""

    name = "script"

    def __init__(
        self,
        responses: Iterable[str] | None = None,
        prompt_tokens: int = 120,
        completion_tokens: int = 60,
    ) -> None:
        self._responses = list(responses or [])
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self.prompts: list[list[dict[str, str]]] = []
        # Respuesta por defecto: la primera, repetida cuando se agota la cola.
        self.default = self._responses[0] if self._responses else "{}"

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 400,
        timeout: float | None = None,
    ) -> LLMResponse:
        self.prompts.append([dict(m) for m in messages])
        text = self._responses.pop(0) if self._responses else self.default
        return LLMResponse(
            text=text,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            llm_calls=1,
            model="scripted",
            latency_s=0.0,
        )


# --------------------------------------------------------------------------- #
# Fábrica
# --------------------------------------------------------------------------- #


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value


def build_llm(provider: str | None = None) -> BaseLLM:
    """Construye el backend LLM a partir del entorno."""
    provider = (provider or _env("LLM_PROVIDER") or "auto").lower()
    model_path = _env("LOCAL_MODEL_PATH")
    model_name = _env("LLM_MODEL") or _env("LOCAL_MODEL_NAME")
    timeout = float(_env("LLM_TIMEOUT_S", "60") or 60)

    if provider == "auto":
        if model_path:
            provider = "llama_cpp"
        else:
            provider = "openai_compat"

    if provider == "llama_cpp":
        return LlamaCppLLM(
            model_path=model_path,
            n_ctx=int(_env("LLAMA_N_CTX", "16384") or 16384),
            n_gpu_layers=int(_env("LLAMA_N_GPU_LAYERS", "-1") or -1),
            timeout=timeout,
        )

    if provider == "openai_compat":
        base_url = (
            _env("LLM_BASE_URL")
            or _env("OLLAMA_BASE_URL")
            or _env("OPENAI_BASE_URL")
            or "http://127.0.0.1:11434/v1"
        )
        return OpenAICompatLLM(
            model=model_name or "qwen2.5:3b-instruct",
            base_url=base_url,
            api_key=_env("LLM_API_KEY") or _env("OPENAI_API_KEY"),
            timeout=timeout,
            max_retries=int(_env("LLM_MAX_RETRIES", "1") or 1),
        )

    if provider == "script":
        return ScriptedLLM()

    raise LLMError(f"LLM_PROVIDER desconocido: {provider!r}")


# --------------------------------------------------------------------------- #
# Utilidades de parsing de salida
# --------------------------------------------------------------------------- #

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def extract_json(text: str) -> dict[str, Any]:
    """Extrae el primer objeto JSON de una respuesta del modelo.

    Tolera rodeos en prosa y bloques de código ```json, que es el fallo más
    frecuente de los modelos chicos (3B/7B).
    """
    if not text:
        raise LLMError("respuesta vacía")
    candidate = text.strip()

    fence = _FENCE_RE.search(candidate)
    if fence:
        candidate = fence.group(1).strip()

    start = candidate.find("{")
    if start == -1:
        raise LLMError(f"sin objeto JSON en la respuesta: {text[:160]!r}")

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(candidate)):
        char = candidate[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                blob = candidate[start : index + 1]
                try:
                    parsed = json.loads(blob)
                except json.JSONDecodeError as exc:
                    raise LLMError(f"JSON inválido: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise LLMError("el JSON extraído no es un objeto")
                return parsed
    raise LLMError(f"JSON sin cerrar: {text[:160]!r}")
