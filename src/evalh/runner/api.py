import asyncio
from dataclasses import dataclass
from typing import Any

import httpx

from evalh.io import fingerprint
from evalh.runner.cache import ResponseCache
from evalh.tasks.config import GenerationConfig


@dataclass(frozen=True)
class Endpoint:
    url: str
    api_key: str = ""
    namespace: str = ""

    @property
    def identity(self) -> str:
        return fingerprint([self.url.rstrip("/"), self.namespace])


class ModelClient:
    def __init__(
        self,
        client: httpx.AsyncClient,
        endpoint: Endpoint,
        cache: ResponseCache,
        concurrency: int,
    ) -> None:
        self.client = client
        self.endpoint = endpoint
        self.cache = cache
        self.slots = asyncio.Semaphore(concurrency)
        self.locks: dict[str, asyncio.Lock] = {}

    async def complete(
        self,
        model: str,
        prompt: str,
        generation: GenerationConfig,
        seed: int,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": generation.temperature,
            "max_tokens": generation.max_tokens,
            "seed": seed,
        }
        if generation.beam_search:
            payload["use_beam_search"] = True
        key = fingerprint([self.endpoint.identity, payload])
        lock = self.locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self.cache.get(key)
            if cached is not None:
                return cached
            async with self.slots:
                answer = await self.request(payload)
            return self.cache.put(key, answer)

    async def request(self, payload: dict[str, Any]) -> str:
        headers = {}
        if self.endpoint.api_key:
            headers["Authorization"] = f"Bearer {self.endpoint.api_key}"
        for attempt in range(3):
            try:
                response = await self.client.post(
                    self.endpoint.url.rstrip("/") + "/chat/completions",
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                if attempt == 2 or (status not in (408, 429) and status < 500):
                    raise
            except httpx.TransportError:
                if attempt == 2:
                    raise
            else:
                try:
                    content = response.json()["choices"][0]["message"]["content"]
                except (KeyError, IndexError, TypeError, ValueError) as error:
                    raise ValueError("invalid OpenAI chat completion response") from error
                if not isinstance(content, str):
                    raise ValueError("OpenAI chat completion content must be a string")
                return content
            await asyncio.sleep(0.5 * 2**attempt)
        raise RuntimeError("all response attempts exhausted")
