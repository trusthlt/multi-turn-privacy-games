# Chat backend for any OpenAI-compatible endpoint (standard library only).
from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request

from privseq.llm.client import Message, SamplingParams

logger = logging.getLogger(__name__)


class OpenAICompatBackend:
    """Chat completions over HTTP.

    Args:
        model_name: model name at the endpoint (also used in the cache key).
        base_url: endpoint root, for example http://localhost:8000/v1.
        api_key_env: name of the environment variable that holds the key.
            None or empty: no Authorization header (local servers).
        timeout: seconds per request.
        max_retries: retries on connection errors, HTTP 429 and HTTP 5xx.
    """

    def __init__(self, model_name: str, base_url: str, api_key_env: str | None = None,
                 timeout: float = 60.0, max_retries: int = 3) -> None:
        if not base_url:
            raise ValueError("base_url is required for the OpenAI-compatible backend")
        self.model_name = model_name
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout = timeout
        self.max_retries = max_retries
        self._headers = {"Content-Type": "application/json"}
        if api_key_env:
            key = os.environ.get(api_key_env)
            if not key:
                raise ValueError(f"environment variable {api_key_env} is not set (it must hold the API key)")
            self._headers["Authorization"] = "Bearer " + key

    def _post(self, body: dict) -> dict:
        data = json.dumps(body).encode("utf-8")
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(self.url, data=data, headers=self._headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                retry = err.code == 429 or err.code >= 500
                detail = err.read().decode("utf-8", "replace")[:200]
                message = f"HTTP {err.code} from {self.url}: {detail}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
                retry = True
                message = f"cannot reach {self.url}: {getattr(err, 'reason', err)}"
            if not retry or attempt == self.max_retries:
                raise RuntimeError(message)
            logger.warning("%s (retry %d of %d)", message, attempt + 1, self.max_retries)
            time.sleep(2 ** attempt)
        raise RuntimeError(f"no reply from {self.url}")

    def generate(self, prompts: list[list[Message]], params: SamplingParams) -> list[str]:
        outputs = []
        for messages in prompts:
            body = {"model": self.model_name, "messages": messages, "temperature": params.temperature,
                    "top_p": params.top_p, "max_tokens": params.max_tokens}
            if params.seed is not None:
                body["seed"] = params.seed
            if params.stop:
                body["stop"] = list(params.stop)
            reply = self._post(body)
            try:
                outputs.append(reply["choices"][0]["message"]["content"] or "")
            except (KeyError, IndexError, TypeError):
                raise RuntimeError(f"unexpected reply from {self.url}: no choices[0].message.content") from None
        return outputs

    def close(self) -> None:
        pass
