from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass

import requests


@dataclass(frozen=True)
class Reply:
    content: str | None
    error: str | None = None
    raw_http: str | None = None
    finish_reason: str | None = None
    reasoning_content: str | None = None


class ModelClient:
    def __init__(self, base_url, model, timeout, api_key=None):
        base = base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        self.url = base + "/chat/completions"
        self.name = model
        self.timeout = timeout
        self.api_key = api_key
        self.session = requests.Session()
        self.session.trust_env = False
        if self.api_key:
            self.session.headers["Authorization"] = f"Bearer {self.api_key}"
        self._executor = None

    def close(self):
        self.session.close()
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def _post(self, body):
        response = self.session.post(self.url, json=body, timeout=(5, self.timeout))
        if not response.ok:
            return Reply(None, f"HTTP {response.status_code} from {self.url}", response.text)
        try:
            first = response.json()["choices"][0]
            message = first["message"]
            if not isinstance(message, dict):
                raise TypeError
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                raise TypeError
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            return Reply(None, raw_http=response.text)
        finish_reason = first.get("finish_reason")
        if not isinstance(finish_reason, str):
            finish_reason = None
        reasoning = message.get("reasoning_content")
        if not isinstance(reasoning, str) or not reasoning:
            reasoning = message.get("reasoning")
        if not isinstance(reasoning, str) or not reasoning:
            reasoning = None
        return Reply(
            content,
            raw_http=response.text,
            finish_reason=finish_reason,
            reasoning_content=reasoning,
        )

    def request(self, body, on_wait=None):
        if on_wait is None:
            return self._post(body)

        # The main thread owns the game window. The worker only makes the HTTP request.
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1)
        pending = self._executor.submit(self._post, body)
        while True:
            try:
                return pending.result(timeout=0.05)
            except TimeoutError:
                if pending.done():
                    return pending.result()
                on_wait()
