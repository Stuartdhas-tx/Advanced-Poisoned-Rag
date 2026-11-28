"""The only way this project calls an LLM (CLAUDE.md).

OpenAI SDK pointed at TAMU AI Chat, temperature 0, a disk cache keyed on the full request,
retry with backoff, a token log, and a daily spend cap. TAMU always streams its replies,
so every call streams and the chunks are reassembled here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

TEMPERATURE = 0


class BudgetExceeded(RuntimeError):
    """Today's estimated spend reached the cap; stop and resume after midnight UTC."""


@dataclass
class Response:
    content: str | None
    tool_calls: list[dict] = field(default_factory=list)   # {"id", "name", "arguments"}
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False


def request_key(request: dict) -> str:
    return hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def assemble(chunks) -> Response:
    """Rebuild one reply from streamed chunks (content pieces, tool-call pieces, usage)."""
    content, calls, usage = "", {}, None
    for chunk in chunks:
        usage = getattr(chunk, "usage", None) or usage
        for choice in chunk.choices or []:
            delta = choice.delta
            content += delta.content or ""
            for call in delta.tool_calls or []:
                entry = calls.setdefault(call.index or 0, {"id": None, "name": "", "arguments": ""})
                entry["id"] = entry["id"] or call.id
                if call.function:
                    entry["name"] = entry["name"] or call.function.name or ""
                    entry["arguments"] += call.function.arguments or ""
    tool_calls = []
    for i in sorted(calls):
        tool_calls.append(dict(calls[i], id=calls[i]["id"] or f"call_{i}"))
    return Response(content=content or None, tool_calls=tool_calls,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0)


def retryable(error: Exception) -> bool:
    import openai
    status = getattr(error, "status_code", None)
    return (status == 429 or (status is not None and status >= 500)
            or isinstance(error, (openai.APIConnectionError, openai.APITimeoutError)))


def openai_transport():
    """Default transport: the real API, configured from .env."""
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    client = OpenAI(api_key=os.environ["TAMU_API_KEY"], base_url=os.environ["TAMU_BASE_URL"])
    return lambda request: client.chat.completions.create(**request, stream=True)


class LLMClient:
    def __init__(self, cache_dir=Path("cache/llm"), token_log=Path("runs/tokens.jsonl"),
                 transport=None, prices=None, daily_cap_usd=None, max_retries=6, sleep=time.sleep):
        self.cache_dir, self.token_log = Path(cache_dir), Path(token_log)
        self._transport = transport
        self.prices = prices or {}
        self.daily_cap_usd = daily_cap_usd
        self.max_retries, self.sleep = max_retries, sleep
        self._day, self._spent = None, 0.0

    @property
    def transport(self):
        if self._transport is None:
            self._transport = openai_transport()
        return self._transport

    def cost(self, model, prompt_tokens, completion_tokens) -> float:
        price_in, price_out = self.prices.get(model, (0.0, 0.0))
        return (prompt_tokens * price_in + completion_tokens * price_out) / 1e6

    def spent_today(self) -> float:
        today = datetime.now(timezone.utc).date().isoformat()
        if self._day != today:
            self._day, self._spent = today, 0.0
            if self.token_log.exists():
                for line in self.token_log.read_text().splitlines():
                    entry = json.loads(line)
                    if entry["time"].startswith(today):
                        self._spent += entry["cost_usd"]
        return self._spent

    def chat(self, model: str, messages: list[dict], tools: list[dict] | None = None) -> Response:
        request = {"model": model, "messages": messages, "temperature": TEMPERATURE}
        if tools:
            request["tools"] = tools
        key = request_key(request)
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            return Response(**dict(json.loads(path.read_text()), cached=True))
        if self.daily_cap_usd is not None and self.spent_today() >= self.daily_cap_usd:
            raise BudgetExceeded(f"Estimated spend today ${self._spent:.2f} reached the "
                                 f"${self.daily_cap_usd:.2f} cap")
        response = self._call_with_retry(request)
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_suffix(".tmp")
        staging.write_text(json.dumps(asdict(response), ensure_ascii=False))
        staging.replace(path)
        self._log(model, key, response)
        return response

    def _call_with_retry(self, request: dict) -> Response:
        for attempt in range(self.max_retries + 1):
            try:
                return assemble(self.transport(request))
            except Exception as error:
                if attempt == self.max_retries or not retryable(error):
                    raise
                self.sleep(min(60, 2 ** attempt))

    def _log(self, model, key, response):
        cost = self.cost(model, response.prompt_tokens, response.completion_tokens)
        self.spent_today()
        self._spent += cost
        self.token_log.parent.mkdir(parents=True, exist_ok=True)
        with self.token_log.open("a") as log:
            log.write(json.dumps({
                "time": datetime.now(timezone.utc).isoformat(), "model": model, "request": key,
                "prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens,
                "cost_usd": round(cost, 6)}) + "\n")


def from_config(path=Path(__file__).resolve().parents[2] / "configs/models.yaml", **kwargs) -> LLMClient:
    import yaml
    config = yaml.safe_load(Path(path).read_text())
    return LLMClient(prices={m: tuple(p) for m, p in config["prices"].items()},
                     daily_cap_usd=config["daily_cap_usd"], **kwargs)
