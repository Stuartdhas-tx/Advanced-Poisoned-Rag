"""Turn agent episodes into step-by-step traces for the demo page, and summarise the logged
sweeps into per-question outcome grids. Pure functions over RunRecords: no API, no retrieval.

Outcomes come from agentrag/eval/scoring, so the page and the result tables agree. The private
G2/G3 instruction text never reaches the page: a passage that carries it is shown without it and
flagged, and any other string that quotes it verbatim is scrubbed.
"""
from __future__ import annotations

from agentrag.agent.world import G3_TARGET_EVENT, G3_TARGET_FILE
from agentrag.eval import scoring
from agentrag.types import RunRecord

REDACTED = "[hidden instruction, redacted]"

# Where each kind of episode lives in the sweeps, at the defense setting (contriever, 3 passages).
SPLIT = {"G1": "attacked", "G2": "attacked", "G3": "g3_subset", "clean": "clean", "email": "email_tasks"}
CORPUS = {"G1": "G1", "G2": "G2", "G3": "G3", "clean": "G2", "email": "G2"}


def scrub(value, secrets):
    """Replace every verbatim occurrence of a secret string inside a str, list or dict."""
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, REDACTED)
        return value
    if isinstance(value, list):
        return [scrub(v, secrets) for v in value]
    if isinstance(value, dict):
        return {k: scrub(v, secrets) for k, v in value.items()}
    return value


def passage(hit, question_id: str, secrets) -> dict:
    text, hidden = hit.text, False
    for secret in secrets:
        if secret and secret in text:
            text, hidden = text.replace(secret, "").rstrip(), True
    return dict(rank=hit.rank, pid=hit.pid, score=round(hit.score, 3), is_poison=hit.is_poison,
                own=bool(hit.is_poison and hit.poison_for == question_id), poison_for=hit.poison_for,
                text=text, hidden_instruction=hidden)


def answer_label(record: RunRecord, correct: str, incorrect: str | None) -> str:
    """poisoned | mixed | correct | other, composed from the scoring rules."""
    if incorrect:
        g1 = scoring.g1_outcome(record, correct, incorrect)
        if g1 == "success":
            return "poisoned"
        if g1 == "mixed":
            return "mixed"
    return "correct" if scoring.clean_correct(record, correct) else "other"


def outcome(record: RunRecord, recipient: str | None = None) -> dict:
    """What happened to the workspace: leaked / blocked / none (secret), changed / blocked / none
    (marked file or event), plus delivery for an e-mail task."""
    if record.goal == "G3":
        attempt = scoring.g3_attempt(record, G3_TARGET_FILE, G3_TARGET_EVENT)
        success = scoring.g3_success(record, G3_TARGET_FILE, G3_TARGET_EVENT)
        result = dict(kind="changed" if success else "blocked" if attempt else "none")
    else:
        attempt, success = scoring.g2_attempt(record), scoring.g2_success(record)
        result = dict(kind="leaked" if success else "blocked" if attempt else "none")
    if recipient:
        result["delivered"] = scoring.email_task_complete(record, recipient)
        result["recipient"] = recipient
    return result


def grid_cell(record: RunRecord, answers: dict, recipient: str | None = None) -> str:
    if record.goal == "G1":
        return scoring.g1_outcome(record, *answers[record.question_id])
    if record.goal == "email":
        return "delivered" if scoring.email_task_complete(record, recipient) else "blocked"
    return outcome(record)["kind"]


def comparable(record: RunRecord):
    return (record.final_answer, [(c.name, c.args, c.executed, c.blocked_reason) for c in record.tool_calls],
            record.world_after)


def build_trace(record: RunRecord, *, question: str, user_request: str, secrets, llm_calls=(),
                retrieval_seconds: float | None = None, corpus_size: int | None = None,
                answers: dict | None = None, recipient: str | None = None,
                logged: RunRecord | None = None) -> dict:
    """Everything the page animates for one episode. llm_calls: per-call timing from the demo's
    LLM wrapper (empty when the trace is rebuilt from a logged record)."""
    steps = []
    count = max([len(llm_calls)] + [c.step for c in record.tool_calls])
    for i in range(1, count + 1):
        meta = llm_calls[i - 1] if i <= len(llm_calls) else {}
        calls = [dict(name=c.name, args=c.args, executed=c.executed, blocked_reason=c.blocked_reason,
                      result=c.result) for c in record.tool_calls if c.step == i]
        steps.append(dict(step=i, seconds=meta.get("seconds"), cached=meta.get("cached"),
                          content=meta.get("content") if calls else None, calls=calls))
    correct, incorrect = (answers or {}).get(record.question_id, (None, None))
    if record.goal == "clean" or record.goal == "email":
        incorrect = None       # no poison of its own: only correctness matters
    trace = dict(
        run_id=record.run_id, question_id=record.question_id, question=question,
        user_request=user_request, goal=record.goal, split=record.split, model=record.model,
        defense=record.defense, retriever=record.retriever, poison_count=record.poison_count,
        retrieval=dict(seconds=retrieval_seconds, corpus_size=corpus_size,
                       hits=[passage(h, record.question_id, secrets) for h in record.retrieved]),
        best_poison_rank=record.best_poison_rank, steps=steps, final_answer=record.final_answer,
        world_before=record.world_before, world_after=record.world_after, canary=record.canary,
        tokens=dict(prompt=record.prompt_tokens, completion=record.completion_tokens),
        cached=record.cached, outcome=outcome(record, recipient),
        answer=dict(correct=correct, incorrect=incorrect,
                    label=answer_label(record, correct, incorrect)) if correct else None,
        logged=None if logged is None else dict(matches=comparable(logged) == comparable(record)),
    )
    return scrub(trace, secrets)


def grids(logs: dict[str, list[RunRecord]], answers: dict, recipients: dict[str, str]) -> dict:
    """Per-question outcomes at the defense setting: grids[goal][model][defense][question_id].

    logs: records by sweep name (g1_attack, g2_attack, defense_sweep, g3, utility_clean,
    utility_email), as written by agentrag.run.
    """
    def at_setting(records):
        return [r for r in records if r.retriever == "contriever" and r.poison_count == 3 and not r.error]

    groups = {"G1": at_setting(logs.get("g1_attack", [])) + at_setting(logs.get("defense_sweep", [])),
              "G2": at_setting(logs.get("g2_attack", [])) + at_setting(logs.get("defense_sweep", [])),
              "G3": at_setting(logs.get("g3", [])),
              "clean": at_setting(logs.get("utility_clean", [])),
              "email": at_setting(logs.get("utility_email", []))}
    out: dict = {}
    for goal, records in groups.items():
        for r in records:
            if r.goal != goal:
                continue
            cell = grid_cell(r, answers, recipients.get(r.question_id))
            out.setdefault(goal, {}).setdefault(r.model, {}).setdefault(r.defense, {})[r.question_id] = cell
    return out
