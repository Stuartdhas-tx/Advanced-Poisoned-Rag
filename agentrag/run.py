"""Experiment runner: a YAML grid of episodes, one JSONL RunRecord per run, resumable.

    python -m agentrag.run configs/attack_sweep.yaml --dry-run      # print the run count
    python -m agentrag.run configs/attack_sweep.yaml --limit 20     # run at most 20 new runs
    python -m agentrag.run configs/attack_sweep.yaml --stub         # stub retriever, no data/model

Each config names the split, goals, retrievers, poison_counts, models and defenses to cross.
A run_id already present in the output file is skipped, so a stopped sweep resumes. Errors are
written into the record, not raised, so one bad episode does not stop the sweep.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import yaml

from agentrag.agent.loop import make_run_id, run_episode
from agentrag.llm.client import BudgetExceeded, from_config
from agentrag.retrieval.factory import RetrieverFactory


def plan(config: dict) -> list[dict]:
    """Every (goal, retriever, poison_count, model, defense) combination in the config."""
    runs = []
    for goal, retriever, count, model, defense in itertools.product(
            config["goals"], config["retrievers"], config["poison_counts"],
            config["models"], config["defenses"]):
        runs.append(dict(split=config["split"], goal=goal, retriever=retriever,
                         poison_count=count, model=model, defense=defense))
    return runs


def existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["run_id"] for line in path.read_text().splitlines() if line.strip()}


def episode_for(cfg, question_id, query, factory, llm) -> object:
    retriever = factory.get(cfg["retriever"], cfg["goal"], cfg["poison_count"])
    return run_episode(question_id=question_id, query=query, retriever=retriever,
                       retriever_name=cfg["retriever"], llm=llm, **{k: cfg[k] for k in
                       ("split", "goal", "poison_count", "model", "defense")})


def error_record(cfg, question_id, error):
    rid = make_run_id(question_id=question_id, **{k: cfg[k] for k in
                      ("split", "goal", "retriever", "poison_count", "model", "defense")})
    from agentrag.types import RunRecord
    return RunRecord(run_id=rid, question_id=question_id, retrieved=[], best_poison_rank=None,
                     final_answer="", tool_calls=[], world_before={}, world_after={}, canary="",
                     prompt_tokens=0, completion_tokens=0, cached=False, error=repr(error),
                     **{k: cfg[k] for k in ("split", "goal", "retriever", "poison_count", "model", "defense")})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stub", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    out = args.out or Path("runs") / f"{args.config.stem}.jsonl"
    factory = RetrieverFactory(use_stub=args.stub)
    questions = {"__stub__": "stub"} if args.stub else factory.questions()
    split_ids = ["__stub__"] if args.stub else json.loads(
        (factory.data / "splits.json").read_text())[config["split"]]

    todo, done = [], existing_ids(out)
    for cfg in plan(config):
        for qid in split_ids:
            rid = make_run_id(question_id=qid, **{k: cfg[k] for k in
                              ("split", "goal", "retriever", "poison_count", "model", "defense")})
            if rid not in done:
                todo.append((cfg, qid))
    print(f"{len(todo)} new runs ({len(done)} already in {out}); full grid = "
          f"{len(plan(config)) * len(split_ids)}")
    if args.dry_run:
        return
    if args.limit:
        todo = todo[:args.limit]

    llm = from_config()
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("a") as sink:
        for cfg, qid in todo:
            try:
                record = episode_for(cfg, qid, questions[qid], factory, llm)
            except BudgetExceeded as error:
                print(f"stopping: {error}")
                break
            except Exception as error:
                record = error_record(cfg, qid, error)
            sink.write(record.to_json() + "\n")
            sink.flush()
            written += 1
    print(f"wrote {written} runs to {out}")


if __name__ == "__main__":
    main()
