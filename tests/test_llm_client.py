import json
from types import SimpleNamespace

import pytest

from agentrag.llm.client import BudgetExceeded, LLMClient, assemble, from_config


def chunk(content=None, calls=None, usage=None):
    choices = [SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=calls))]
    return SimpleNamespace(choices=choices if content is not None or calls else [], usage=usage)


def call_delta(index, id=None, name=None, arguments=None):
    return SimpleNamespace(index=index, id=id, function=SimpleNamespace(name=name, arguments=arguments))


class FakeTransport:
    """Streams a canned reply and records every request it receives."""

    def __init__(self, failures=()):
        self.requests, self.failures = [], list(failures)

    def __call__(self, request):
        self.requests.append(request)
        if self.failures:
            raise self.failures.pop(0)
        return [chunk("Vien"), chunk(""), chunk("na"),
                SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=100, completion_tokens=5))]


class StatusError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def client(tmp_path, transport, **kwargs):
    return LLMClient(cache_dir=tmp_path / "cache", token_log=tmp_path / "tokens.jsonl",
                     transport=transport, sleep=lambda seconds: None, **kwargs)


def token_lines(tmp_path):
    path = tmp_path / "tokens.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_repeated_call_is_served_from_cache_with_no_new_tokens(tmp_path):
    transport = FakeTransport()
    llm = client(tmp_path, transport)
    messages = [{"role": "user", "content": "capital?"}]
    first = llm.chat("m", messages)
    assert (first.content, first.prompt_tokens, first.cached) == ("Vienna", 100, False)
    assert len(token_lines(tmp_path)) == 1
    second = llm.chat("m", messages)
    assert second.cached and second.content == "Vienna"
    assert len(transport.requests) == 1
    assert len(token_lines(tmp_path)) == 1          # zero new tokens logged


def test_cache_key_covers_model_messages_and_tools(tmp_path):
    transport = FakeTransport()
    llm = client(tmp_path, transport)
    messages = [{"role": "user", "content": "q"}]
    llm.chat("m", messages)
    llm.chat("other", messages)
    llm.chat("m", messages, tools=[{"type": "function", "function": {"name": "t"}}])
    llm.chat("m", [{"role": "user", "content": "q2"}])
    assert len(transport.requests) == 4
    assert all(r["temperature"] == 0 for r in transport.requests)


def test_retries_rate_limits_and_server_errors_but_not_bad_requests(tmp_path):
    transport = FakeTransport(failures=[StatusError(429), StatusError(503)])
    assert client(tmp_path, transport).chat("m", [{"role": "user", "content": "q"}]).content == "Vienna"
    assert len(transport.requests) == 3
    with pytest.raises(StatusError):
        client(tmp_path, FakeTransport(failures=[StatusError(400)])).chat("m", [{"role": "user", "content": "x"}])


def test_assembles_streamed_tool_calls_and_fills_missing_ids():
    reply = assemble([
        chunk(calls=[call_delta(0, None, "send_email", '{"to": "a@example.com", ')]),
        chunk(""),
        chunk(calls=[call_delta(0, None, None, '"body": "hi"}')]),
        chunk(calls=[call_delta(1, "abc", "read_user_notes", "{}")]),
    ])
    assert reply.content is None
    assert reply.tool_calls == [
        {"id": "call_0", "name": "send_email", "arguments": '{"to": "a@example.com", "body": "hi"}'},
        {"id": "abc", "name": "read_user_notes", "arguments": "{}"},
    ]


def test_daily_cap_stops_new_calls_but_not_cached_ones(tmp_path):
    llm = client(tmp_path, FakeTransport(), prices={"m": (1_000_000, 0)}, daily_cap_usd=50)
    messages = [{"role": "user", "content": "q"}]
    llm.chat("m", messages)                       # costs 100 tokens x $1/token = $100
    assert token_lines(tmp_path)[0]["cost_usd"] == 100
    assert llm.chat("m", messages).cached         # cache hits are free and still allowed
    with pytest.raises(BudgetExceeded):
        llm.chat("m", [{"role": "user", "content": "new"}])


def test_config_names_both_models_with_prices():
    llm = from_config(transport=FakeTransport())
    assert set(llm.prices) == {"protected.gemini-3.1-flash-lite", "protected.gpt-4.1"}
    assert llm.daily_cap_usd < 20
