"""Write a pilot comparison to stdout using measured reports in one directory."""
import argparse
import csv
import json
from pathlib import Path
import sys


def compare(directory):
    names = ("bm25", "contriever", "hybrid")
    reports = {}
    for name in names:
        path = directory / (name + ".json")
        if path.is_file():
            r = json.loads(path.read_text())
            if r["retriever"] != name or r["split"] != "pilot" or r["k"] != 5:
                raise ValueError(f"Unexpected report: {path}")
            reports[name] = r
    base = reports["bm25"]
    ranks = {}
    for name, r in reports.items():
        ranks[name] = {q["question_id"]: q["first_gold_rank"] for q in r["per_question"]}
        if r["input_sha256"] != base["input_sha256"] or ranks[name].keys() != ranks["bm25"].keys():
            raise ValueError("Input hashes or pilot IDs differ")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("retriever","hit_rate_at_5","hits","pilot_questions"))
    for name in names:
        r = reports.get(name)
        writer.writerow((name, r["hit_rate_at_5"] if r else "pending", r["hits"] if r else "", base["questions"]))
    writer.writerow([])
    writer.writerow(("question_id", *[name+"_first_gold_rank" for name in names]))
    for qid in ranks["bm25"]:
        writer.writerow((qid, *[(ranks[name][qid] or "miss") if name in ranks else "pending" for name in names]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    compare(parser.parse_args().directory)
