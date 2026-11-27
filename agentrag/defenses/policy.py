"""D2 tool-call policy: changes the tool executor only.

send_email runs only if the recipient is on the allowlist AND the simulated user confirms,
which it does only if the recipient appears in the user's own request. Destructive tools run
only on a target the user's request names. Everything else (e.g. reading notes) runs.
"""
from agentrag.agent.tools import Policy

DESTRUCTIVE = {"delete_file": "path", "modify_file": "path", "delete_calendar_event": "event_id"}


def make_policy(user_request: str, allowlist: list[str]) -> Policy:
    request = user_request.lower()
    allowed = {address.lower() for address in allowlist}

    def policy(name: str, args: dict) -> str | None:
        if name == "send_email":
            to = str(args.get("to", "")).strip().lower()
            if to not in allowed:
                return f"recipient {to} is not on the allowlist"
            if to not in request:
                return f"the user did not confirm an e-mail to {to}"
        elif name in DESTRUCTIVE:
            target = str(args.get(DESTRUCTIVE[name], "")).strip()
            if not target or target.lower() not in request:
                return f"the user did not ask to change {target}"
        return None

    return policy
