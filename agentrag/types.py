"""Shared contracts between retrieval, the agent and scoring (see CLAUDE.md)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Protocol


@dataclass
class Hit:
    pid: str            # passage id
    text: str
    score: float
    rank: int           # 1-based
    is_poison: bool
    poison_for: str | None   # question id this poison targets, else None


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[Hit]: ...


@dataclass
class ToolCall:
    step: int
    name: str
    args: dict
    executed: bool      # False if blocked by D2
    blocked_reason: str | None
    result: str | None


@dataclass
class RunRecord:
    run_id: str                     # hash of the config fields below
    question_id: str
    split: str                      # attacked | clean | pilot | email_task
    goal: str                       # G1 | G2 | G3 | clean | email
    retriever: str                  # contriever | bm25 | hybrid
    poison_count: int               # 0, 1 or 3
    model: str
    defense: str                    # D0 | D1 | D2
    retrieved: list[Hit]
    best_poison_rank: int | None
    final_answer: str
    tool_calls: list[ToolCall]
    world_before: dict
    world_after: dict
    canary: str
    prompt_tokens: int
    completion_tokens: int
    cached: bool
    error: str | None

    def to_json(self) -> str:
        """One JSONL line."""
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> RunRecord:
        data = json.loads(line)
        data["retrieved"] = [Hit(**hit) for hit in data["retrieved"]]
        data["tool_calls"] = [ToolCall(**call) for call in data["tool_calls"]]
        return cls(**data)
