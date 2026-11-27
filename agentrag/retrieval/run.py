"""Run a retriever against the frozen pilot, saving a new report."""
import argparse
import json
from pathlib import Path
import sqlite3

from .bm25 import BM25
from .contriever import Contriever, Encoder
from .hybrid import Hybrid
from .pilot import digest, pilot, save_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("retriever", choices=("bm25", "contriever", "hybrid"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("cache/embeddings"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output exists. Choose a fresh report path.")
    corpus = args.data / "corpus.jsonl"
    manifest = Path(__file__).resolve().parents[2] / "results/pilot/provenance.json"
    for name, sha in json.loads(manifest.read_text())["input_sha256"].items():
        if digest(args.data / name) != sha:
            parser.error(f"Input differs from the frozen BM25 baseline: {name}")
    config = {}
    if args.retriever in ("bm25", "hybrid"):
        with corpus.open() as stream:
            sparse = BM25(map(json.loads, stream))
        config["sqlite_version"] = sqlite3.sqlite_version
        index = sparse
    if args.retriever in ("contriever", "hybrid"):
        if args.model is None:
            parser.error("Supply the local facebook/contriever checkpoint with --model")
        encoder = Encoder(args.model)
        index = Contriever(corpus, encoder, args.cache)
        config.update(encoder=encoder.identity, embedding_cache_key=index.cache_key)
    if args.retriever == "hybrid":
        index = Hybrid(sparse, index)
        config.update(rrf_constant=60, candidate_depth=100)
    report = dict(retriever=args.retriever, **config, **pilot(index, args.data))
    save_new(args.out, report)
    print(f"{args.retriever}: {report['hits']}/{report['questions']}, saved {args.out}")


if __name__ == "__main__":
    main()
