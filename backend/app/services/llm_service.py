"""
The only module that talks to Ollama.

Ollama runs a local HTTP server (default http://localhost:11434). We use two of its endpoints:

* GET  /api/tags  lists the models you have pulled (used by the health check).
* POST /api/chat  sends a system + user message and returns the model's reply.

`generate_structured` is the heart of Phase 2: it asks Ollama for JSON that matches a Pydantic
model's JSON Schema, validates the reply with that same Pydantic model, and retries when the reply
is malformed. Callers get back a typed, validated Python object or a typed `LLMError`, never a
half-parsed string.
"""

import logging
import time
from dataclasses import asdict, dataclass
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.core.errors import AppError
from app.core.observability import record_llm_call

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


# --- Errors -----------------------------------------------------------------------------------
# LLMError is an AppError (app/core/errors.py): main.py turns it into {"error": {"code", "message"}}.


class LLMError(AppError):
    status_code = 502
    code = "llm_error"


class LLMUnavailableError(LLMError):
    status_code = 503  # Service Unavailable: the dependency is down, try again later
    code = "llm_unavailable"


class ModelNotFoundError(LLMError):
    status_code = 503
    code = "model_not_found"


class LLMTimeoutError(LLMError):
    status_code = 504  # Gateway Timeout: the upstream service didn't answer in time
    code = "llm_timeout"


class LLMResponseError(LLMError):
    status_code = 502  # Bad Gateway: the upstream service answered, but with something unusable
    code = "llm_bad_response"


# --- Prompt + generation parameters -----------------------------------------------------------


@dataclass(frozen=True)
class GenerationOptions:
    """
    Sampling parameters, passed to Ollama as `options`.

    temperature: randomness of token choice. Low (0.2) = focused and repeatable; high (0.9) =
                 varied and creative, with more risk of going off the rails.
    top_p:       nucleus sampling: only consider the smallest set of tokens whose probabilities
                 add up to top_p. Trims the long tail of unlikely tokens.
    """

    temperature: float = 0.5
    top_p: float = 0.9


@dataclass(frozen=True)
class Prompt:
    system: str  # who the model is and the rules it must follow (role + constraints)
    user: str  # this specific request, built from a template
    options: GenerationOptions = GenerationOptions()


# --- Client -----------------------------------------------------------------------------------


def _same_model(requested: str, installed: str) -> bool:
    """`llama3.1` and `llama3.1:latest` name the same model in Ollama."""

    def norm(name: str) -> str:
        return name if ":" in name else f"{name}:latest"

    return norm(requested) == norm(installed)


class OllamaClient:
    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        model: str,
        timeout_seconds: float,
        num_ctx: int = 4096,
        max_tokens: int = 2048,
        max_retries: int = 1,
        seed: int | None = None,
    ):
        # The AsyncClient is created once at startup and shared, so TCP connections are reused.
        self._http = http
        self.model = model
        # Connecting to localhost should be instant: if it isn't, Ollama is not running.
        self._timeout = httpx.Timeout(timeout_seconds, connect=5.0)
        self._num_ctx = num_ctx
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._seed = seed

    async def list_models(self) -> list[str]:
        try:
            response = await self._http.get("/api/tags", timeout=httpx.Timeout(5.0))
            response.raise_for_status()
            return [m["name"] for m in response.json().get("models", [])]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise LLMUnavailableError(self._unavailable_message()) from exc

    async def is_model_available(self) -> bool:
        return any(_same_model(self.model, name) for name in await self.list_models())

    async def generate_structured(self, prompt: Prompt, output_model: type[T]) -> T:
        """
        Ask the model for JSON matching `output_model`, validate it, and return the parsed object.

        Malformed or truncated replies are retried (sampling is random, so a second attempt
        usually succeeds). Connection problems, timeouts and a missing model are NOT retried:
        trying again immediately would just fail again, more slowly.
        """
        schema = output_model.model_json_schema()
        attempts = self._max_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                raw = await self._chat_json(prompt, schema)
                return output_model.model_validate_json(raw)
            except ValidationError as exc:
                logger.warning(
                    "Attempt %d/%d: model output failed validation: %s",
                    attempt, attempts, exc.errors(include_url=False, include_input=False)[:3],
                )
            except LLMResponseError as exc:
                logger.warning("Attempt %d/%d: %s", attempt, attempts, exc.message)
        raise LLMResponseError(
            "The model's answer was incomplete or in the wrong format. Please try again."
        )

    async def _chat_json(self, prompt: Prompt, schema: dict) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ],
            # Structured outputs: Ollama turns the JSON Schema into a grammar, so the model can only
            # emit tokens that keep the output valid against it.
            "format": schema,
            "stream": False,  # one complete JSON reply instead of a token stream
            "options": {
                **asdict(prompt.options),
                "num_ctx": self._num_ctx,
                "num_predict": self._max_tokens,
                **({"seed": self._seed} if self._seed is not None else {}),
            },
        }

        started = time.perf_counter()
        try:
            response = await self._http.post("/api/chat", json=payload, timeout=self._timeout)
        except httpx.ConnectTimeout as exc:
            raise LLMUnavailableError(self._unavailable_message()) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"The local model took longer than {self._timeout.read:.0f} seconds to answer. "
                "Try again, or use a smaller model."
            ) from exc
        except httpx.TransportError as exc:  # connection refused, reset, DNS, ...
            raise LLMUnavailableError(self._unavailable_message()) from exc

        if response.status_code == 404:
            raise ModelNotFoundError(
                f"The model '{self.model}' isn't installed in Ollama. "
                f"Run “ollama pull {self.model}” and try again."
            )
        if response.status_code >= 400:
            raise LLMResponseError(f"Ollama returned an error: {_ollama_error_text(response)}")

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMResponseError("Ollama's reply was not valid JSON.") from exc

        content = (data.get("message") or {}).get("content") if isinstance(data, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("The model returned an empty answer.")
        if data.get("done_reason") == "length":
            # Hit num_predict before finishing: the JSON is cut off mid-way.
            raise LLMResponseError("The model's answer was cut off before it finished.")

        _log_metrics(data, time.perf_counter() - started)
        return content

    def _unavailable_message(self) -> str:
        return (
            "Can't reach Ollama. Make sure it is running (“ollama serve”, or open the Ollama app) "
            "and try again."
        )


def _ollama_error_text(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error", response.text))
    except ValueError:
        return response.text or f"HTTP {response.status_code}"


def _log_metrics(data: dict, wall_seconds: float) -> None:
    """Ollama reports token counts and durations (in nanoseconds); useful for learning and tuning."""
    tokens = data.get("eval_count") or 0
    eval_ns = data.get("eval_duration") or 0
    rate = tokens / (eval_ns / 1e9) if eval_ns else 0.0
    logger.info(
        "LLM reply: %d prompt tokens, %d output tokens, %.1f tok/s, %.1fs total",
        data.get("prompt_eval_count") or 0, tokens, rate, wall_seconds,
    )
    # Stage 5: counted per request (observability.RequestStats), for the request event and traces.
    record_llm_call(str(data.get("model") or "-"), data.get("prompt_eval_count") or 0, tokens, wall_seconds * 1000)
