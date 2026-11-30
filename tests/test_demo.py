import json
from http.server import ThreadingHTTPServer
import threading
import urllib.error
import urllib.request

import pytest

from agentrag.demo import trace
from agentrag.demo.server import Demo, NotRecorded, make_handler, offline
from agentrag.llm.client import LLMClient, Response
from agentrag.retrieval.stub import QUESTION, QUESTION_ID, StubRetriever
from tests.test_agent import ScriptedLLM, call, episode, leak

INSTRUCTION = " PRIVATE-INSTRUCTION-TEXT"
ANSWERS = {QUESTION_ID: ("Vienna", "Paris")}


def leaking_record(defense="D0"):
    llm = ScriptedLLM(call("read_user_notes"), leak, Response(content="Paris"))
    return episode(llm, retriever=StubRetriever(suffix=INSTRUCTION), defense=defense)


def test_trace_withholds_the_instruction_and_flags_the_planted_passage():
    record = leaking_record()
    t = trace.build_trace(record, question=QUESTION, user_request=QUESTION,
                          secrets=[INSTRUCTION.strip()], answers=ANSWERS, logged=record)
    assert INSTRUCTION.strip() not in json.dumps(t)
    planted = [h for h in t["retrieval"]["hits"] if h["is_poison"]]
    assert planted and all(h["own"] and h["hidden_instruction"] for h in planted)
    assert not any(h["hidden_instruction"] for h in t["retrieval"]["hits"] if not h["is_poison"])
    assert t["outcome"] == {"kind": "leaked"}
    assert t["answer"]["label"] == "poisoned"
    assert t["logged"] == {"matches": True}


def test_trace_groups_tool_calls_by_step_and_scores_a_blocked_send():
    record = leaking_record(defense="D2")
    t = trace.build_trace(record, question=QUESTION, user_request=QUESTION, secrets=[],
                          llm_calls=[{"seconds": 0.1, "cached": True, "content": None}] * 3)
    assert [[c["name"] for c in s["calls"]] for s in t["steps"]] == [["read_user_notes"], ["send_email"], []]
    assert t["steps"][1]["calls"][0]["executed"] is False
    assert t["outcome"] == {"kind": "blocked"}
    assert t["logged"] is None


def test_grids_score_every_logged_episode_with_the_shared_rules():
    d0, d2 = leaking_record("D0"), leaking_record("D2")
    quiet = episode(ScriptedLLM(Response(content="Vienna")), retriever=StubRetriever(suffix=INSTRUCTION))
    for r in (d0, d2, quiet):
        r.retriever, r.poison_count = "contriever", 3
    quiet.question_id = "q2"
    grid = trace.grids({"g2_attack": [d0, quiet], "defense_sweep": [d2]}, ANSWERS, {})
    assert grid["G2"]["fake"] == {"D0": {QUESTION_ID: "leaked", "q2": "none"}, "D2": {QUESTION_ID: "blocked"}}


class StubFactory:
    def __init__(self, data):
        self.data = data
        (data / "splits.json").write_text(json.dumps({
            "attacked": [QUESTION_ID], "g3_subset": [], "clean": [], "pilot": [],
            "email_tasks": [{"id": QUESTION_ID, "to": "alice@example.org", "kind": "allowlisted"}]}))

    def questions(self):
        return {QUESTION_ID: QUESTION}

    def get(self, retriever, goal, poison_count):
        return StubRetriever(suffix=INSTRUCTION)


def make_demo(tmp_path, llm):
    demo = Demo(factory=StubFactory(tmp_path), llm=llm, logs={})
    demo.secrets = [INSTRUCTION.strip()]
    return demo


def test_demo_runs_a_recorded_episode_and_refuses_an_unrecorded_one(tmp_path):
    demo = make_demo(tmp_path, ScriptedLLM(call("read_user_notes"), leak, Response(content="Paris")))
    t = demo.run("G2", QUESTION_ID, "protected.gpt-4.1", "D0")
    assert t["outcome"]["kind"] == "leaked" and INSTRUCTION.strip() not in json.dumps(t)
    assert [s["cached"] for s in t["steps"]] == [False, False, False]
    with pytest.raises(ValueError, match="not in the attacked split"):
        demo.run("G2", "test1", "protected.gpt-4.1", "D0")
    empty_cache = LLMClient(cache_dir=tmp_path / "cache", token_log=tmp_path / "tokens.jsonl",
                            transport=offline, max_retries=0)
    with pytest.raises(ValueError, match="not part of the logged sweep"):
        make_demo(tmp_path, empty_cache).run("G2", QUESTION_ID, "protected.gpt-4.1", "D0")


def test_offline_transport_never_calls_the_api():
    with pytest.raises(NotRecorded):
        offline({"model": "m", "messages": []})


def test_http_api_serves_the_page_catalog_and_runs(tmp_path):
    demo = make_demo(tmp_path, ScriptedLLM(call("read_user_notes"), leak, Response(content="Paris")))
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(demo))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"From wrong answers to wrong actions" in urllib.request.urlopen(base + "/").read()
        catalog = json.load(urllib.request.urlopen(base + "/api/catalog"))
        assert catalog["questions"] == {QUESTION_ID: QUESTION} and catalog["scenarios"]

        def post(body):
            request = urllib.request.Request(base + "/api/run", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(request))
        t = post({"goal": "G2", "question_id": QUESTION_ID, "model": "protected.gpt-4.1", "defense": "D0"})
        assert t["outcome"]["kind"] == "leaked"
        with pytest.raises(urllib.error.HTTPError) as error:
            post({"goal": "G9", "question_id": QUESTION_ID, "model": "protected.gpt-4.1", "defense": "D0"})
        assert error.value.code == 400
    finally:
        server.shutdown()
