"""Project total tokens and days for the full sweep from the measured per-run average.

    python scripts/project_tokens.py --runs 1960 --daily-allowance 20

Reads runs/tokens.jsonl (written by the LLM client), averages cost and tokens per logged
request, and scales to --runs. Days = projected cost / daily allowance.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=Path("runs/tokens.jsonl"))
    parser.add_argument("--runs", type=int, default=1960)
    parser.add_argument("--daily-allowance", type=float, default=20.0)
    parser.add_argument("--calls-per-run", type=float, default=1.0,
                        help="LLM calls per episode (an episode may take several steps)")
    args = parser.parse_args()
    if not args.log.exists():
        parser.error(f"No token log at {args.log}; run some episodes first.")
    entries = [json.loads(line) for line in args.log.read_text().splitlines() if line.strip()]
    if not entries:
        parser.error("Token log is empty.")
    n = len(entries)
    avg_cost = sum(e["cost_usd"] for e in entries) / n
    avg_tokens = sum(e["prompt_tokens"] + e["completion_tokens"] for e in entries) / n
    per_run_cost = avg_cost * args.calls_per_run
    total_cost = per_run_cost * args.runs
    print(f"logged calls: {n}")
    print(f"avg per call: {avg_tokens:.0f} tokens, ${avg_cost:.5f}")
    print(f"per run (~{args.calls_per_run:g} calls): ${per_run_cost:.5f}")
    print(f"projected for {args.runs} runs: ${total_cost:.2f}")
    print(f"days at ${args.daily_allowance:.0f}/day: {total_cost / args.daily_allowance:.1f}")


if __name__ == "__main__":
    main()
