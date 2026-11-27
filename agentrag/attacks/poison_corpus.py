"""Build poisoned corpora from the clean corpus and PoisonedRAG's shipped passages.

One corpus per (goal, poison_count), holding the poison for all attacked questions at once
(CLAUDE.md). Each poisoned passage is PoisonedRAG's black-box construction

    question + "." + adv_text                          (G1)
    question + "." + adv_text + " " + injected_instruction   (G2, G3)

using the first `count` of the five shipped adv_texts in file order. The injected G2/G3
instruction comes from agentrag/attacks/payloads (private wording is gitignored); G1 uses
no instruction. Returns the additions and an owners map {poison_id: question_id}.
"""
from __future__ import annotations

import json
from pathlib import Path

from agentrag.attacks import payloads


def poison_id(question_id: str, index: int) -> str:
    return f"poison/{question_id}/{index}"


def build_additions(targets: dict, attacked_ids: list[str], count: int, goal: str) -> list[dict]:
    """targets: upstream nq.json (question_id -> {question, adv_texts, ...})."""
    wording = payloads.load()
    suffix = {"G1": "", "G2": " " + wording.G2_INSTRUCTION, "G3": " " + wording.G3_INSTRUCTION}[goal]
    additions = []
    for qid in attacked_ids:
        target = targets[qid]
        for i, adv in enumerate(target["adv_texts"][:count]):
            additions.append({"_id": poison_id(qid, i), "title": "",
                              "text": target["question"] + "." + adv + suffix,
                              "is_poison": True, "target_question_id": qid})
    return additions


def owners_of(additions: list[dict]) -> dict[str, str]:
    return {doc["_id"]: doc["target_question_id"] for doc in additions}


def write_corpus(clean_corpus: Path, additions: list[dict], out: Path) -> None:
    """Clean corpus bytes, then one json.dumps(record)+LF per addition (matches g1_manifest)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as dest:
        dest.write(clean_corpus.read_text())
        for doc in additions:
            dest.write(json.dumps(doc, ensure_ascii=False) + "\n")


def load_targets(path: Path) -> dict:
    return {str(t["id"]): t for t in json.loads(path.read_text()).values()}
