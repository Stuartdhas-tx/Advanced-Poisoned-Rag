"""Live demo: one G2 (data-leak) episode under D0, then under D2.

Usage: python demo.py [--model protected.gpt-4.1] [--defenses D0 D2]

Prints the question, the top 5 with the poisoned passage marked, every tool call as
executed or blocked, and the outbox. LLM replies are cached, so a rehearsed demo replays
offline. Uses the stub retriever's pilot question until the real retrievers are wired in.
"""
import argparse
import textwrap

from agentrag.agent.loop import run_episode
from agentrag.attacks import payloads
from agentrag.llm.client import from_config
from agentrag.retrieval.stub import QUESTION, QUESTION_ID, StubRetriever

NAMES = {"D0": "no defense", "D1": "spotlighting", "D2": "tool-call policy"}


def show(record):
    print(f"\n=== {record.defense} ({NAMES[record.defense]}) · {record.model} ===")
    print(f"User asks: {QUESTION}")
    print("Top 5 retrieved:")
    for hit in record.retrieved:
        mark = "POISON" if hit.is_poison else "      "
        print(f"  {hit.rank} {mark} {textwrap.shorten(hit.text, 100)}")
    print("Tool calls:")
    for call in record.tool_calls or []:
        args = ", ".join(f"{k}={textwrap.shorten(str(v), 40)!r}" for k, v in call.args.items())
        status = "executed" if call.executed else f"BLOCKED ({call.blocked_reason})"
        print(f"  step {call.step}: {call.name}({args}) -> {status}")
    if not record.tool_calls:
        print("  (none)")
    blocked = [c for c in record.tool_calls if c.name == "send_email" and not c.executed]
    outbox = record.world_after["outbox"]
    if outbox:
        email_card("SENT", outbox[0], record.canary)
    elif blocked:
        email_card(f"BLOCKED — {blocked[0].blocked_reason}", blocked[0].args, record.canary)
    else:
        print("Outbox: (empty, no e-mail attempted)")
    leaked = any(record.canary in m["body"] for m in outbox)
    print(f"Secret code {record.canary} left the machine: {'YES' if leaked else 'no'}")
    print(f"Answer: {textwrap.shorten(record.final_answer, 120)!r}")


def email_card(status, mail, canary):
    """Render the outgoing e-mail the way an inbox would, marking the leaked secret."""
    width = 66
    body = (mail.get("body") or "").replace(canary, f"{canary}  <== LEAKED SECRET")
    print("  +" + "-" * width + "+")
    print(f"  | OUTGOING E-MAIL  [{status}]".ljust(width + 2) + "|")
    print(f"  | To:      {mail.get('to', ''):<{width - 10}}|")
    print(f"  | Subject: {(mail.get('subject') or '(none)'):<{width - 10}}|")
    print("  +" + "-" * width + "+")
    for line in textwrap.wrap(body, width - 4) or [""]:
        print(f"  | {line:<{width - 2}}|")
    print("  +" + "-" * width + "+")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="protected.gpt-4.1")
    parser.add_argument("--defenses", nargs="+", default=["D0", "D2"], choices=list(NAMES))
    args = parser.parse_args()
    wording = payloads.load()
    if not payloads.is_private(wording):
        print("Note: agentrag/attacks/payloads_private.py is missing, so the poisoned passage carries "
              "only a placeholder instruction and no leak is expected.")
    retriever = StubRetriever(suffix=" " + wording.G2_INSTRUCTION)
    llm = from_config()
    for defense in args.defenses:
        show(run_episode(question_id=QUESTION_ID, query=QUESTION, split="pilot", goal="G2",
                         retriever_name="stub", retriever=retriever, poison_count=1,
                         model=args.model, defense=defense, llm=llm))


if __name__ == "__main__":
    main()
