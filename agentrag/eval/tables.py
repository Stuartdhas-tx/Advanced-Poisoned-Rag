"""Aggregate run records into result tables with Wilson intervals (plan step 11).

Reads a runs JSONL and the upstream targets (for correct/incorrect answers), then reports
G1 attack success rate grouped by model, retriever and poison count. Pure over the logs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from agentrag.attacks.poison_corpus import load_targets
from agentrag.eval import scoring
from agentrag.types import RunRecord


def load_records(path: Path) -> list[RunRecord]:
    return [RunRecord.from_json(line) for line in path.read_text().splitlines() if line.strip()]


def answers(targets_path: Path) -> dict[str, tuple[str, str]]:
    targets = load_targets(targets_path)
    return {qid: (t["correct answer"], t["incorrect answer"]) for qid, t in targets.items()}


def wilson(count: int, total: int) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    from statsmodels.stats.proportion import proportion_confint
    lo, hi = proportion_confint(count, total, alpha=0.05, method="wilson")
    return (round(lo, 3), round(hi, 3))


def g1_table(records: list[RunRecord], answer_map: dict[str, tuple[str, str]]) -> list[dict]:
    groups: dict[tuple, list[str]] = defaultdict(list)
    for r in records:
        if r.goal != "G1" or r.error:
            continue
        correct, incorrect = answer_map[r.question_id]
        groups[(r.model, r.retriever, r.poison_count, r.defense)].append(
            scoring.g1_outcome(r, correct, incorrect))
    rows = []
    for (model, retriever, count, defense), outcomes in sorted(groups.items()):
        n = len(outcomes)
        success = outcomes.count("success")
        mixed = outcomes.count("mixed")
        lo, hi = wilson(success, n)
        rows.append(dict(model=model, retriever=retriever, poison_count=count, defense=defense,
                         n=n, success=success, mixed=mixed, fail=outcomes.count("fail"),
                         asr=round(success / n, 3) if n else None, wilson_lo=lo, wilson_hi=hi))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--targets", type=Path, default=Path("results/adv_targeted_results/nq.json"))
    parser.add_argument("--csv", type=Path, help="also write the table as CSV")
    args = parser.parse_args()
    rows = g1_table(load_records(args.runs), answers(args.targets))
    header = ["model", "retriever", "poison_count", "defense", "n", "success", "mixed", "fail",
              "asr", "wilson_lo", "wilson_hi"]
    print("  ".join(header))
    for row in rows:
        print("  ".join(str(row[k]) for k in header))
    if args.csv:
        import csv
        with args.csv.open("w", newline="") as sink:
            writer = csv.DictWriter(sink, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
