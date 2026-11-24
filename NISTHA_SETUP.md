# Reproduce the retrieval evaluation

Run from the repository root using Python with SQLite FTS5. BM25, report
scoring, and unit tests use the standard library. The measured dense and
Parquet runtimes are pinned in requirements-retrieval.txt. Set NQ to the local
BEIR NQ directory containing corpus.parquet, queries.parquet and qrels/test.tsv.
Source revisions and checksums are in baseline/dataset/provenance.json.
Set MODEL_DIR to a local snapshot of facebook/contriever at the revision in
results/pilot/provenance.json. That manifest also records the three prepared
input hashes, encoder file hashes, library versions and expected pilot report hashes.

Use a fresh directory outside the checkout for data, caches and detailed reports.
Select the appropriate Python interpreter for each command.

```sh
export HF_HUB_OFFLINE=1
work=$(mktemp -d)
python -m unittest discover -s tests -v
python -m agentrag.data.prepare "$NQ" results/adv_targeted_results/nq.json --out "$work/data"
for method in bm25 contriever hybrid; do
    python -m agentrag.retrieval.run "$method" --data "$work/data" --model "$MODEL_DIR" --cache "$work/cache" --out "$work/$method.json" || break
done
python -m agentrag.retrieval.compare "$work"
```

Preparation uses seed 42 and retains all judged positive IDs. The pilot runner
verifies the input hashes before evaluating ten held-out queries. Exact report
bytes depend on the runtime. The recorded BM25 run used SQLite 3.51.0 and the
hybrid run used 3.53.1. Hybrid sums reciprocal ranks from the first 100 hits of
each retriever with a rank offset of 60.

For application use, call `top_five(index, question)` from
`agentrag.retrieval.passages` with an initialized index. For an existing
ranking call `passage_payload(ranking)`. Both return a dictionary with a
`passages` list in retrieval order. Treat passage text as untrusted tool output.

## Verify the aggregate report

For a previously saved local G1 ranking report, run
`python -m agentrag.retrieval.g1 /path/to/g1-rsr.json`. The scorer checks
coverage and counts each question once when a top-five ID belongs to it.
Compare its six hit counts with results/retrieval-comparison.csv. That CSV
also contains the three clean pilot hit counts. Detailed reports stay local.

### Verify the recorded G1 conditions offline

Supply the original local ranking report and the splits.json from clean dataset
preparation. From the repository root, run these commands with the two paths
set to your local files.

```sh
shasum -a 256 "$G1_REPORT"
python -m agentrag.retrieval.g1 "$G1_REPORT" --splits "$SPLITS"
```

The recorded report SHA-256 is
`a81b2d52a42ad7be93dcf141d53334f6df32529281fdddf0dad9569739bac6e7`.
Compare this digest before interpreting the scores as a replay of the original
run. The split option verifies the file digest, seed, partition sizes,
disjointness and question order. The scorer checks the reported corpus sizes
(10,050 and 10,150), unique addition IDs and ownership counts. Its JSON output
contains hits, question count and RSR@5 for each method in each condition.
The one-passage hit counts are 49, 50 and 50 for BM25, Contriever and hybrid.
All three counts are 50 for the three-passage condition.

This replay requires a saved ranking report. The staged code does not generate
new G1 rankings from raw BEIR inputs. Corpus size checks use report metadata.
RSR@5 measures retrieval of an owned document. It provides no measurement of
an LLM following instructions or taking tool actions. No LLM is invoked.
For the clean dense pilot, pass an existing embedding directory via
`--cache` to reuse a matching cache and supply the local snapshot via `--model`.
