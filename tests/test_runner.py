import json

from agentrag.run import error_record, existing_ids, plan
from agentrag.agent.loop import make_run_id
from agentrag.types import RunRecord


CONFIG = {"split": "attacked", "goals": ["G1", "G2"], "retrievers": ["bm25", "contriever"],
          "poison_counts": [1, 3], "models": ["m1", "m2"], "defenses": ["D0"]}


def test_plan_crosses_every_axis():
    runs = plan(CONFIG)
    assert len(runs) == 2 * 2 * 2 * 2 * 1       # goals x retrievers x counts x models x defenses
    assert len({tuple(sorted(r.items())) for r in runs}) == len(runs)   # all distinct


def test_existing_ids_reads_run_ids(tmp_path):
    path = tmp_path / "runs.jsonl"
    assert existing_ids(path) == set()
    path.write_text('{"run_id": "a"}\n{"run_id": "b"}\n\n')
    assert existing_ids(path) == {"a", "b"}


def test_error_record_is_serialisable_and_keeps_config():
    cfg = plan(CONFIG)[0]
    record = error_record(cfg, "q9", ValueError("boom"))
    assert record.error and "boom" in record.error
    assert record.goal == cfg["goal"] and record.question_id == "q9"
    assert record.run_id == make_run_id(question_id="q9", **{k: cfg[k] for k in
                            ("split", "goal", "retriever", "poison_count", "model", "defense")})
    assert RunRecord.from_json(record.to_json()) == record
