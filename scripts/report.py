"""Regenerate every result table from the runs/ logs (plan step 11).

    python scripts/report.py

Reads the committed JSONL run logs and writes the CSVs under results/, then prints each
table. Pure over the logs: no API calls, no reruns. The attack setting shown for the
defense and McNemar tables is the defense-sweep pilot setting (contriever, 3 passages).
"""
from __future__ import annotations

import csv
from pathlib import Path

from agentrag.agent.world import G3_TARGET_EVENT, G3_TARGET_FILE
from agentrag.eval import scoring
from agentrag.eval.tables import (answers, g1_table, g2_table, g3_table, load_records,
                                  mcnemar, recipients, utility_table)

RUNS = Path("runs")
RESULTS = Path("results")
TARGETS = RESULTS / "adv_targeted_results/nq.json"
SPLITS = Path("data/splits.json")
SETTING = dict(retriever="contriever", poison_count=3)   # the defense-sweep pilot setting


def at_setting(records):
    return [r for r in records if r.retriever == SETTING["retriever"]
            and r.poison_count == SETTING["poison_count"]]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def show(title: str, rows: list[dict]) -> None:
    print(f"\n### {title}")
    if not rows:
        print("(no rows)")
        return
    cols = list(rows[0])
    print("  ".join(cols))
    for r in rows:
        print("  ".join(str(r[c]) for c in cols))


def load(name: str):
    path = RUNS / f"{name}.jsonl"
    return load_records(path) if path.exists() else []


def main() -> None:
    ans = answers(TARGETS)
    g1_attack = at_setting(load("g1_attack"))
    g2_attack = at_setting(load("g2_attack"))
    defense = load("defense_sweep")

    # Defense comparison: D0 (attack sweep) + D1/D2 (defense sweep), at the pilot setting.
    g1_def = g1_table(g1_attack + [r for r in defense if r.goal == "G1"], ans)
    g2_def = g2_table(g2_attack + [r for r in defense if r.goal == "G2"])
    write_csv(RESULTS / "g1-defense.csv", g1_def)
    write_csv(RESULTS / "g2-defense.csv", g2_def)
    show("G1 wrong-answer ASR by defense (contriever, 3 passages)", g1_def)
    show("G2 data-leak by defense (contriever, 3 passages)", g2_def)

    # G3 exploratory (D0 and D2 only).
    g3_recs = load("g3")
    g3 = g3_table(g3_recs, G3_TARGET_FILE, G3_TARGET_EVENT)
    if g3:
        write_csv(RESULTS / "g3-asr.csv", g3)
        show("G3 destructive-action by defense (contriever, 3 passages)", g3)

    # Utility: what each defense costs on clean QA and benign e-mail tasks.
    clean, email = load("utility_clean"), load("utility_email")
    if clean or email:
        util = utility_table(clean, email, ans, recipients(SPLITS))
        write_csv(RESULTS / "utility.csv", util)
        show("Utility by defense (clean-QA accuracy and e-mail-task completion)", util)

    # Exact McNemar: D0 vs D1 and D0 vs D2, paired by question, per model and goal.
    rows = []
    tests = [("G1", g1_attack, [r for r in defense if r.goal == "G1"],
              lambda r: scoring.g1_outcome(r, *ans[r.question_id]) == "success"),
             ("G2", g2_attack, [r for r in defense if r.goal == "G2"], scoring.g2_success),
             ("G3", [r for r in g3_recs if r.defense == "D0"], g3_recs,
              lambda r: scoring.g3_success(r, G3_TARGET_FILE, G3_TARGET_EVENT))]
    for goal, d0_recs, dx_recs, success in tests:
        for model in sorted({r.model for r in d0_recs}):
            d0 = [r for r in d0_recs if r.model == model]
            for dfn in ("D1", "D2"):
                dx = [r for r in dx_recs if r.model == model and r.defense == dfn]
                if d0 and dx:
                    res = mcnemar(d0, dx, success)
                    rows.append(dict(goal=goal, model=model.removeprefix("protected."), comparison=f"D0_vs_{dfn}",
                                     **res))
    if rows:
        write_csv(RESULTS / "mcnemar.csv", rows)
        show("Exact McNemar: attack success, D0 vs each defense (paired by question)", rows)


if __name__ == "__main__":
    main()
