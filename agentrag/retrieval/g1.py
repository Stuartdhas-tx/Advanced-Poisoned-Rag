"""Recompute aggregate G1 retrieval metrics from an existing local report."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .pilot import digest


def score(rows, question_ids, owners):
    seen = set()
    hits = 0
    for row in rows:
        qid = row["question_id"]
        ids = row["top5_ids"]
        if qid in seen or len(ids) > 5 or len(set(ids)) != len(ids):
            raise ValueError("Duplicate question or invalid top-five ranking")
        seen.add(qid)
        hits += any(owners.get(pid) == qid for pid in ids)
    if seen != question_ids:
        raise ValueError("Ranking coverage differs from the evaluation split")
    return hits


def ownership(condition, questions, count):
    additions = condition["additions"]
    owners = {doc["_id"]: doc["target_question_id"] for doc in additions}
    if len(owners) != len(additions) or Counter(owners.values()) != dict.fromkeys(questions, count):
        raise ValueError("Duplicate passage ID or incorrect ownership counts")
    if condition["corpus_size"] != 10000 + len(owners):
        raise ValueError("Reported corpus size differs from the condition size")
    return owners


def check_split(report_ids, splits):
    groups = [splits[name] for name in ("attacked", "clean", "pilot")]
    if (splits["seed"] != 42 or list(map(len, groups)) != [50, 40, 10]
            or len(set().union(*groups)) != 100 or report_ids != groups[0]):
        raise ValueError("Evaluation questions differ from the seed-42 split")


def summarize(report):
    questions = set(report["question_ids"])
    if report["split"] != "attacked" or report["k"] != 5 or len(report["question_ids"]) != len(questions) or len(questions) != 50:
        raise ValueError("Expected the 50-question G1 evaluation at five")
    summary = {}
    for count in ("1", "3"):
        condition = report["conditions"][count]
        owners = ownership(condition, questions, int(count))
        summary[count] = {}
        for method in ("bm25", "contriever", "hybrid"):
            rows = condition["results"][method]["per_question"]
            hits = score(rows, questions, owners)
            summary[count][method] = dict(hits=hits, questions=len(questions), rsr_at_5=hits/len(questions))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--splits", type=Path, help="Verify against the frozen local splits.json")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if args.splits:
        manifest = Path(__file__).resolve().parents[2] / "results/pilot/provenance.json"
        if digest(args.splits) != json.loads(manifest.read_text())["input_sha256"]["splits.json"]:
            parser.error("Split checksum differs from the frozen inputs")
        check_split(report["question_ids"], json.loads(args.splits.read_text()))
    print(json.dumps(summarize(report), indent=2))
