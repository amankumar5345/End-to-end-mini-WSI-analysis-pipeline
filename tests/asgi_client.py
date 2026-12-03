"""Dependency-free synchronous ASGI test client (no httpx needed).

Drives the Starlette app directly, including its lifespan, from a background
event loop so tests can call it like ``client.get("/api/system")``.
"""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass
class Result:
    status: int
    headers: dict[str, str]
    content: bytes

    def json(self):
        return json.loads(self.content)

    @property
    def text(self) -> str:
        return self.content.decode()


class ASGIClient:
    def __init__(self, app):
        self.app = app
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self._lifespan_queue: asyncio.Queue | None = None
        self._run(self._startup())

    def _run(self, coro, timeout: float = 120):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    async def _startup(self):
        self._lifespan_queue = asyncio.Queue()
        self._lifespan_out: asyncio.Queue = asyncio.Queue()
        await self._lifespan_queue.put({"type": "lifespan.startup"})

        async def receive():
            return await self._lifespan_queue.get()

        async def send(msg):
            await self._lifespan_out.put(msg)

        self._lifespan_task = asyncio.ensure_future(
            self.app({"type": "lifespan", "asgi": {"version": "3.0"}, "state": {}}, receive, send)
        )
        msg = await self._lifespan_out.get()
        assert msg["type"] == "lifespan.startup.complete", msg

    async def _shutdown(self):
        await self._lifespan_queue.put({"type": "lifespan.shutdown"})
        await self._lifespan_out.get()

    def close(self):
        self._run(self._shutdown())
        self.loop.call_soon_threadsafe(self.loop.stop)

    async def _request(self, method: str, url: str, body: bytes, headers: dict[str, str]):
        parts = urlsplit(url)
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": parts.path,
            "raw_path": parts.path.encode(),
            "query_string": parts.query.encode(),
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()]
            + [(b"host", b"testserver"), (b"content-length", str(len(body)).encode())],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
            "state": {},
        }
        sent = False
        status = 0
        resp_headers: dict[str, str] = {}
        chunks: list[bytes] = []
        done = asyncio.Event()

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(msg):
            nonlocal status
            if msg["type"] == "http.response.start":
                status = msg["status"]
                resp_headers.update({k.decode(): v.decode() for k, v in msg.get("headers", [])})
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    done.set()

        await self.app(scope, receive, send)
        done.set()
        return Result(status, resp_headers, b"".join(chunks))

    def request(self, method, url, *, json_body=None, data: bytes = b"", headers=None):
        headers = dict(headers or {})
        if json_body is not None:
            data = json.dumps(json_body).encode()
            headers["content-type"] = "application/json"
        return self._run(self._request(method, url, data, headers))

    def get(self, url, **kw):
        return self.request("GET", url, **kw)

    def post(self, url, **kw):
        return self.request("POST", url, **kw)

    def delete(self, url, **kw):
        return self.request("DELETE", url, **kw)
