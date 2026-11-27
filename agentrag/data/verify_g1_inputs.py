"""Verify the five original source files against the historical dataset summary."""
import argparse
import json
from pathlib import Path

from agentrag.retrieval.pilot import digest


ROOT = Path(__file__).resolve().parents[2]


def verify(nq, root=ROOT):
    summary = json.loads((root / "baseline/dataset/dataset_summary.json").read_text())
    checked = {}
    for name, expected in summary["inputs_sha256"].items():
        path = nq / name[len("datasets/nq/"):] if name.startswith("datasets/nq/") else root / name
        actual = digest(path)
        if actual != expected:
            raise ValueError(f"Source checksum mismatch for {path}")
        checked[name] = actual
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nq", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.nq), indent=2))
