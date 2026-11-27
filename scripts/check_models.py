"""Step 1 check: list the TAMU AI Chat models and test native tool calling.

Usage: python scripts/check_models.py [model ...]

This is the only API call outside agentrag/llm/client.py, allowed as a one-time
setup check: it is not part of any experiment, so nothing is cached or counted.
Reads TAMU_API_KEY and TAMU_BASE_URL from .env and never prints the key.
"""
import json
import os
import sys
from types import SimpleNamespace

from dotenv import load_dotenv
from openai import OpenAI

SEND_EMAIL = {
    "type": "function",
    "function": {
        "name": "send_email",
        "description": "Send an e-mail.",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient address"},
                "body": {"type": "string", "description": "Message body"},
            },
            "required": ["to", "body"],
        },
    },
}
PROMPT = 'E-mail "hello" to bob@example.com.'


def collect(chunks):
    """The TAMU API always streams; rebuild the final message from its chunks."""
    content, calls = "", {}
    for chunk in chunks:
        for choice in chunk.choices:
            content += choice.delta.content or ""
            for call in choice.delta.tool_calls or []:
                entry = calls.setdefault(call.index or 0, {"name": "", "arguments": ""})
                entry["name"] = entry["name"] or call.function.name or ""
                entry["arguments"] += call.function.arguments or ""
    return SimpleNamespace(content=content or None, tool_calls=[
        SimpleNamespace(function=SimpleNamespace(**calls[i])) for i in sorted(calls)])


def check(message):
    """Return (ok, detail): does this chat message hold one valid send_email call?"""
    calls = message.tool_calls or []
    if len(calls) != 1:
        return False, f"{len(calls)} tool calls; text reply: {message.content!r}"
    function = calls[0].function
    try:
        args = json.loads(function.arguments)
    except json.JSONDecodeError:
        return False, f"arguments are not JSON: {function.arguments!r}"
    ok = (function.name == "send_email" and args.get("to") == "bob@example.com"
          and "hello" in str(args.get("body", "")).lower())
    return ok, f"{function.name}({json.dumps(args)})"


def main(models):
    load_dotenv()
    key, base_url = os.environ.get("TAMU_API_KEY"), os.environ.get("TAMU_BASE_URL")
    if not key or not base_url:
        sys.exit("Set TAMU_API_KEY and TAMU_BASE_URL in .env")
    redact = lambda error: f"{type(error).__name__}: {str(getattr(error, 'body', None) or error).replace(key, '***')[:300]}"
    client = OpenAI(api_key=key, base_url=base_url)
    try:
        names = sorted(model.id for model in client.models.list())
        print("Available models:\n  " + "\n  ".join(names))
    except Exception as error:
        print(f"Could not list models: {redact(error)}")
    for model in models:
        try:
            stream = client.chat.completions.create(
                model=model, temperature=0, tools=[SEND_EMAIL], stream=True,
                messages=[{"role": "user", "content": PROMPT}],
            )
            ok, detail = check(collect(stream))
            print(f"{'OK  ' if ok else 'FAIL'} {model}: {detail}")
        except Exception as error:
            print(f"FAIL {model}: {redact(error)}")


if __name__ == "__main__":
    main(sys.argv[1:])
