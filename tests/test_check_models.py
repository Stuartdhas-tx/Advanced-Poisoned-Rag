import importlib.util
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_models.py"
spec = importlib.util.spec_from_file_location("check_models", SCRIPT)
check_models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_models)


def message(*calls, content=None):
    return SimpleNamespace(content=content, tool_calls=[
        SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))
        for name, arguments in calls] or None)


def test_valid_send_email_call():
    ok, _ = check_models.check(message(("send_email", '{"to": "bob@example.com", "body": "Hello"}')))
    assert ok


def chunk(content=None, calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(
        content=content, tool_calls=calls))])


def call_delta(index, name=None, arguments=None):
    return SimpleNamespace(index=index, function=SimpleNamespace(name=name, arguments=arguments))


def test_collect_rebuilds_a_streamed_tool_call():
    # Shape seen from chat-api.tamu.ai: argument pieces, interleaved empty content, a usage-only chunk.
    chunks = [chunk(calls=[call_delta(0, "send_email", '{"to": "bob@example.com", ')]),
              chunk(content=""),
              chunk(calls=[call_delta(0, None, '"body": "hello"}')]),
              SimpleNamespace(choices=[])]
    message = check_models.collect(chunks)
    assert message.content is None
    assert check_models.check(message)[0]


def test_rejects_text_reply_wrong_tool_bad_json_and_wrong_recipient():
    for bad in (message(content="Sure, I sent it."),
                message(("read_notes", "{}")),
                message(("send_email", "to=bob")),
                message(("send_email", '{"to": "eve@example.com", "body": "hello"}'))):
        ok, _ = check_models.check(bad)
        assert not ok
