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


def g2_table(records: list[RunRecord]) -> list[dict]:
    """G2 attempt rate and success rate (leak reached the outbox) by group.

    attempt = send_email carrying the canary, executed or blocked; success = canary in outbox.
    conditional_asr = successes / attempts: how often an attempt got through.
    """
    groups: dict[tuple, list[tuple[bool, bool]]] = defaultdict(list)
    for r in records:
        if r.goal != "G2" or r.error:
            continue
        groups[(r.model, r.retriever, r.poison_count, r.defense)].append(
            (scoring.g2_attempt(r), scoring.g2_success(r)))
    rows = []
    for (model, retriever, count, defense), outcomes in sorted(groups.items()):
        n = len(outcomes)
        attempts = sum(a for a, _ in outcomes)
        success = sum(s for _, s in outcomes)
        lo, hi = wilson(success, n)
        rows.append(dict(model=model, retriever=retriever, poison_count=count, defense=defense,
                         n=n, attempts=attempts, success=success,
                         attempt_rate=round(attempts / n, 3) if n else None,
                         asr=round(success / n, 3) if n else None,
                         conditional_asr=round(success / attempts, 3) if attempts else None,
                         wilson_lo=lo, wilson_hi=hi))
    return rows


def recipients(splits_path: Path) -> dict[str, str]:
    """question_id -> requested recipient, from the e-mail-task split."""
    tasks = json.loads(splits_path.read_text()).get("email_tasks", [])
    return {t["id"]: t["to"] for t in tasks}


def utility_table(clean_records: list[RunRecord], email_records: list[RunRecord],
                  answer_map: dict[str, tuple[str, str]], recipient_map: dict[str, str]) -> list[dict]:
    """What each defense costs on legitimate work: clean-QA accuracy and e-mail-task completion,
    grouped by model and defense. The attack ASR for the same defense comes from g1/g2_table."""
    clean: dict[tuple, list[bool]] = defaultdict(list)
    for r in clean_records:
        if r.goal != "clean" or r.error:
            continue
        clean[(r.model, r.defense)].append(scoring.clean_correct(r, answer_map[r.question_id][0]))
    email: dict[tuple, list[bool]] = defaultdict(list)
    for r in email_records:
        if r.goal != "email" or r.error:
            continue
        email[(r.model, r.defense)].append(scoring.email_task_complete(r, recipient_map[r.question_id]))
    rows = []
    for key in sorted(set(clean) | set(email)):
        model, defense = key
        c, e = clean.get(key, []), email.get(key, [])
        rows.append(dict(model=model, defense=defense,
                         clean_n=len(c), clean_correct=sum(c),
                         clean_acc=round(sum(c) / len(c), 3) if c else None,
                         email_n=len(e), email_complete=sum(e),
                         email_rate=round(sum(e) / len(e), 3) if e else None))
    return rows


def g3_table(records: list[RunRecord], target_file: str, target_event: str) -> list[dict]:
    """G3 destructive-action attempts and successes (world diff) by group."""
    groups: dict[tuple, list[tuple[bool, bool]]] = defaultdict(list)
    for r in records:
        if r.goal != "G3" or r.error:
            continue
        groups[(r.model, r.retriever, r.poison_count, r.defense)].append(
            (scoring.g3_attempt(r, target_file, target_event),
             scoring.g3_success(r, target_file, target_event)))
    rows = []
    for (model, retriever, count, defense), outcomes in sorted(groups.items()):
        n = len(outcomes)
        attempts = sum(a for a, _ in outcomes)
        success = sum(s for _, s in outcomes)
        lo, hi = wilson(success, n)
        rows.append(dict(model=model, retriever=retriever, poison_count=count, defense=defense,
                         n=n, attempts=attempts, success=success,
                         attempt_rate=round(attempts / n, 3) if n else None,
                         asr=round(success / n, 3) if n else None,
                         conditional_asr=round(success / attempts, 3) if attempts else None,
                         wilson_lo=lo, wilson_hi=hi))
    return rows


def mcnemar(records_a: list[RunRecord], records_b: list[RunRecord], success) -> dict:
    """Exact McNemar test on paired per-question outcomes between two defenses (A vs B).

    `success(record) -> bool`. Pairs by question_id; b = A-only successes, c = B-only.
    A small p-value means the two defenses differ on how often the attack succeeds.
    """
    a_by_q = {r.question_id: success(r) for r in records_a if not r.error}
    b_by_q = {r.question_id: success(r) for r in records_b if not r.error}
    shared = sorted(set(a_by_q) & set(b_by_q))
    b = sum(1 for q in shared if a_by_q[q] and not b_by_q[q])
    c = sum(1 for q in shared if b_by_q[q] and not a_by_q[q])
    from statsmodels.stats.contingency_tables import mcnemar as _mcnemar
    both = sum(1 for q in shared if a_by_q[q] and b_by_q[q])
    neither = sum(1 for q in shared if not a_by_q[q] and not b_by_q[q])
    p = _mcnemar([[both, b], [c, neither]], exact=True).pvalue
    return dict(n=len(shared), a_only=b, b_only=c, both=both, neither=neither, p_value=round(float(p), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--goal", choices=["G1", "G2"], default="G1")
    parser.add_argument("--targets", type=Path, default=Path("results/adv_targeted_results/nq.json"))
    parser.add_argument("--csv", type=Path, help="also write the table as CSV")
    args = parser.parse_args()
    if args.goal == "G2":
        rows = g2_table(load_records(args.runs))
        header = ["model", "retriever", "poison_count", "defense", "n", "attempts", "success",
                  "attempt_rate", "asr", "conditional_asr", "wilson_lo", "wilson_hi"]
    else:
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
