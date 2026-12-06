from concurrent.futures import Future, TimeoutError
from dataclasses import dataclass
from threading import Thread

import requests


@dataclass(frozen=True)
class Reply:
    content: str | None
    error: str | None = None
    raw_http: str | None = None


class ModelClient:
    def __init__(self, base_url, model, timeout, api_key=None):
        base = base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        self.url = base + "/chat/completions"
        self.name = model
        self.timeout = timeout
        self.api_key = api_key

    def _post(self, body):
        with requests.Session() as session:
            session.trust_env = False
            if self.api_key:
                session.headers["Authorization"] = f"Bearer {self.api_key}"
            response = session.post(self.url, json=body, timeout=(5, self.timeout))
        if not response.ok:
            return Reply(None, f"HTTP {response.status_code} from {self.url}", response.text)
        try:
            first = response.json()["choices"][0]
            content = first["message"]["content"]
            if not isinstance(content, str):
                raise TypeError
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            return Reply(None, raw_http=response.text)
        return Reply(content, raw_http=response.text)

    def request(self, body, on_wait=None):
        if on_wait is None:
            return self._post(body)

        # The main thread owns the game window. The worker only makes the HTTP request.
        pending = Future()

        def post():
            try:
                pending.set_result(self._post(body))
            except Exception as exc:
                pending.set_exception(exc)

        Thread(target=post, daemon=True).start()
        while True:
            try:
                return pending.result(timeout=0.05)
            except TimeoutError:
                if pending.done():
                    return pending.result()
                on_wait()
