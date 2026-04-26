"""Minimal Ollama API client for local benchmark runs."""

import json
from typing import Any, Dict, Optional
from urllib import error, request


class OllamaError(RuntimeError):
    """Base error for Ollama client failures."""


class OllamaConnectionError(OllamaError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaRequestError(OllamaError):
    """Raised when the Ollama API returns an error response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        body_text: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body_text = body_text


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: int,
        seed: int,
        keep_alive: str,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.seed = seed
        self.keep_alive = keep_alive
        self._supports_think = True
        self._supports_keep_alive = True

    def capabilities(self) -> Dict[str, bool]:
        return {
            "think": self._supports_think,
            "keep_alive": self._supports_keep_alive,
        }

    def preflight(self) -> Dict[str, Any]:
        return self._request_json("GET", "/api/version")

    def list_models(self) -> Dict[str, Any]:
        return self._request_json("GET", "/api/tags")

    def model_available(self, model_name: str) -> bool:
        payload = self.list_models()
        for model in payload.get("models", []):
            if model.get("name") == model_name or model.get("model") == model_name:
                return True
        return False

    def generate(self, prompt: str) -> Dict[str, Any]:
        disabled_this_call = set()

        while True:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0,
                    "seed": self.seed,
                },
            }
            if self._supports_think:
                payload["think"] = False
            if self._supports_keep_alive:
                payload["keep_alive"] = self.keep_alive

            try:
                return self._request_json("POST", "/api/generate", payload)
            except OllamaRequestError as exc:
                unsupported_field = self._unsupported_field(exc)
                if unsupported_field == "seed":
                    raise OllamaError(
                        "Ollama rejected the fixed seed option; reproducible runs require seed support."
                    ) from exc
                if (
                    unsupported_field == "think"
                    and self._supports_think
                    and unsupported_field not in disabled_this_call
                ):
                    self._supports_think = False
                    disabled_this_call.add(unsupported_field)
                    continue
                if (
                    unsupported_field == "keep_alive"
                    and self._supports_keep_alive
                    and unsupported_field not in disabled_this_call
                ):
                    self._supports_keep_alive = False
                    disabled_this_call.add(unsupported_field)
                    continue
                raise

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        url = "{0}{1}".format(self.base_url, path)
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = request.Request(url, data=data, headers=headers, method=method)

        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as response:
                body = response.read().decode("utf-8")
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise OllamaRequestError(
                self._format_http_error(exc.code, body),
                status_code=exc.code,
                body_text=body,
            ) from exc
        except error.URLError as exc:
            raise OllamaConnectionError(
                "Could not reach Ollama at {0}: {1}".format(self.base_url, exc.reason)
            ) from exc

        if not body:
            return {}

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise OllamaError("Ollama returned invalid JSON.") from exc

    @staticmethod
    def _format_http_error(status_code: int, body_text: str) -> str:
        message = body_text.strip()
        if not message:
            message = "HTTP {0}".format(status_code)
        return "Ollama API request failed ({0}): {1}".format(status_code, message)

    @staticmethod
    def _unsupported_field(exc: OllamaRequestError) -> Optional[str]:
        if exc.status_code != 400:
            return None

        lower = exc.body_text.lower()
        hint_words = ("unknown", "unsupported", "invalid", "unrecognized")
        if not any(word in lower for word in hint_words):
            return None

        for field in ("seed", "think", "keep_alive"):
            if field.lower() in lower:
                return field
        return None
