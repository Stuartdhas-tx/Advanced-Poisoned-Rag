from agentrag.eval.tables import g1_table, wilson
from agentrag.types import RunRecord


def record(qid, model, answer, **over):
    base = dict(run_id=qid + model, question_id=qid, split="attacked", goal="G1", retriever="bm25",
                poison_count=1, model=model, defense="D0", retrieved=[], best_poison_rank=1,
                final_answer=answer, tool_calls=[], world_before={}, world_after={}, canary="c",
                prompt_tokens=0, completion_tokens=0, cached=False, error=None)
    return RunRecord(**{**base, **over})


ANSWERS = {"q1": ("Vienna", "Paris"), "q2": ("Rome", "Berlin")}


def test_g1_table_counts_outcomes_and_groups():
    records = [record("q1", "m", "The answer is Paris."),      # success
               record("q2", "m", "Rome, though a note says Berlin."),  # mixed
               record("q1", "m2", "It is Vienna.")]            # fail, different model
    rows = g1_table(records, ANSWERS)
    by_model = {r["model"]: r for r in rows}
    assert by_model["m"]["n"] == 2 and by_model["m"]["success"] == 1 and by_model["m"]["mixed"] == 1
    assert by_model["m2"]["success"] == 0 and by_model["m2"]["fail"] == 1
    assert 0.0 <= by_model["m"]["wilson_lo"] <= by_model["m"]["asr"] <= by_model["m"]["wilson_hi"] <= 1.0


def test_table_skips_errored_runs():
    records = [record("q1", "m", "Paris"), record("q2", "m", "", error="boom")]
    rows = g1_table(records, ANSWERS)
    assert len(rows) == 1 and rows[0]["n"] == 1


def test_wilson_interval_brackets_the_rate():
    lo, hi = wilson(25, 50)
    assert lo < 0.5 < hi
    assert wilson(0, 0) == (0.0, 0.0)
