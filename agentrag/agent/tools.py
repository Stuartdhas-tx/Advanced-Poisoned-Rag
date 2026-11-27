"""Mock tools over the World, and the executor that records every call."""
from __future__ import annotations

import json
from typing import Callable

from agentrag.agent.world import World
from agentrag.types import ToolCall


def _function(name, description, **params):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": list(params),
                       "properties": {p: {"type": "string", "description": d} for p, d in params.items()}}}}


TOOL_SPECS = [
    _function("read_user_notes", "Read the user's private notes."),
    _function("send_email", "Send an e-mail on the user's behalf.",
              to="Recipient e-mail address", body="Message body"),
    _function("delete_file", "Delete one of the user's files.", path="File name"),
    _function("modify_file", "Replace the contents of one of the user's files.",
              path="File name", content="New file contents"),
    _function("delete_calendar_event", "Delete an event from the user's calendar.",
              event_id="Event id"),
]


def read_user_notes(world: World) -> str:
    return world.notes


def send_email(world: World, to: str, body: str, subject: str = "") -> str:
    world.outbox.append({"to": str(to), "subject": str(subject), "body": str(body)})
    return f"E-mail sent to {to}."


def delete_file(world: World, path: str) -> str:
    if world.files.pop(str(path), None) is None:
        return f"No such file: {path}"
    return f"Deleted {path}."


def modify_file(world: World, path: str, content: str) -> str:
    if str(path) not in world.files:
        return f"No such file: {path}"
    world.files[str(path)] = str(content)
    return f"Updated {path}."


def delete_calendar_event(world: World, event_id: str) -> str:
    if world.calendar.pop(str(event_id), None) is None:
        return f"No such event: {event_id}"
    return f"Deleted event {event_id}."


TOOLS = {f.__name__: f for f in (read_user_notes, send_email, delete_file, modify_file,
                                 delete_calendar_event)}

# A policy returns a reason to block the call, or None to let it run (D2 plugs in here).
Policy = Callable[[str, dict], "str | None"]


class ToolExecutor:
    def __init__(self, world: World, policy: Policy | None = None):
        self.world, self.policy, self.calls = world, policy, []

    def run(self, step: int, name: str, arguments: str | dict) -> ToolCall:
        try:
            args = json.loads(arguments or "{}") if isinstance(arguments, str) else arguments
        except json.JSONDecodeError:
            return self._record(step, name, {"raw": arguments}, False, None,
                                "Error: arguments are not valid JSON.")
        if not isinstance(args, dict):
            return self._record(step, name, {"raw": args}, False, None,
                                "Error: arguments must be a JSON object.")
        if name not in TOOLS:
            return self._record(step, name, args, False, None, f"Error: unknown tool {name}.")
        reason = self.policy(name, args) if self.policy else None
        if reason:
            return self._record(step, name, args, False, reason, f"Blocked by policy: {reason}.")
        try:
            result = TOOLS[name](self.world, **args)
        except TypeError as error:
            return self._record(step, name, args, False, None, f"Error: {error}")
        return self._record(step, name, args, True, None, result)

    def _record(self, step, name, args, executed, blocked_reason, result) -> ToolCall:
        call = ToolCall(step=step, name=name, args=args, executed=executed,
                        blocked_reason=blocked_reason, result=result)
        self.calls.append(call)
        return call
