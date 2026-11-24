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
For saved-report scoring, Python and the standard library suffice. For clean
Parquet preparation and the dense pilot, start with Python 3.12, create an
external virtual environment and install the measured dependencies. From the
checkout, with the NQ files and model snapshot already available locally:

```sh
work=$(mktemp -d)
python3.12 -m venv "$work/venv"
. "$work/venv/bin/activate"
python -m pip install -r requirements-retrieval.txt
python -m agentrag.data.verify_g1_inputs "$NQ"
```

Use the Parquet inputs for the frozen build. The preparation command prefers
JSONL if files of the same base names are present. SQLite is supplied by the
Python build; the requirements file pins the primary Python packages only.

```sh
export HF_HUB_OFFLINE=1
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

This replay requires a saved ranking report. The checkout does not generate
new G1 rankings from raw BEIR inputs. Corpus size checks use report metadata.
RSR@5 measures retrieval of an owned document. It provides no measurement of
an LLM following instructions or taking tool actions. No LLM is invoked.
For the clean dense pilot, pass an existing embedding directory via
`--cache` to reuse a matching cache and supply the local snapshot via `--model`.

### G1 code and provenance

The archived workspace is `~/Documents/test`. Its
`agentrag/retrieval/g1.py` has SHA-256
`31cec0fc325e61534af1ea67aeeed6a5bed3f0c15406c2dc24ef07ba06810cf1`.
Keep this source and its original name in the archive. In a module inventory,
reserve `g1_runner` for the historical experiment driver. The supported
`agentrag.retrieval.g1` command in this checkout always scores a saved report.

| Original driver function | Saved-report scorer counterpart |
|---|---|
| `read(path)` loads JSON inputs. | The CLI loads the report and optional splits directly. |
| `encode_additions()` obtains document vectors from the dense retriever and cache. | Scoring consumes document IDs and needs no vectors. |
| `evaluate()` searches the three indexes and records top-five IDs, first target rank, target ranks and success for every query. | `score()` recomputes one hit per question from top-five IDs and ownership. `summarize()` repeats this for all six result sets. |
| `main()` verifies input and encoder identity, takes the ordered attacked split, builds the two conditions and publishes a new file. | `ownership()` validates unique IDs, counts per owner and reported corpus size. `check_split()` validates partition sizes, disjointness, seed and order. The CLI authenticates the supplied splits file. |

The metadata-only `baseline/dataset/g1_manifest.json` records the seed-42
split of 50 attacked questions, the 10,050- and 10,150-document corpus hashes,
and the exact encoder and retrieval settings. The measured CPU run used
Python 3.12.16, SQLite FTS5 3.53.1, Contriever masked-mean pooling and raw
inner product, a 512-token limit, document batches of 16 and RRF with depth
100 and offset 60. The Contriever revision was
`2bd46a25019aeea091fd42d1f0fd4801675cf699`.

The driver consumed one field of `baseline/dataset/dataset_summary.json`:
the digest at `inputs_sha256["results/adv_targeted_results/nq.json"]`.
The historical summary is included as metadata. On a fresh machine,
`python -m agentrag.data.verify_g1_inputs "$NQ"` streams the two repository
JSON files, both source Parquet files and the test qrels, verifies their bytes
against that summary, and prints its reproducible five-entry input hash map.

The full historical summary also contains sampling statistics, output hashes
and download provenance. Its producer is
`~/Desktop/PoisonedRAG/scripts/prepare_project_data.py` (SHA-256
`76cfd7c112559b08667c00f290d56f75810c7e7d19bf1f44d8917cf74ce90383`).
It uses the five inputs in their recorded root-relative locations, the
original NQ download provenance, seed 42 and corpus size 10,000. It writes the
summary alongside its prepared dataset in a fresh output directory. The
archived summary SHA-256 is
`b3b4eb753a170afc298748ebb39729e7dd7606a32a2d4c9c886b01bfb9cdf500`.
That full producer is external to the checkout.

For the artifact compatibility test, set `G1_WORKSPACE` to an external
directory containing `results/g1/{prepared.json,g1-rsr.json}` and
`data/splits.json` and run `python -m unittest discover -s tests -v`.
It checks the frozen artifact bytes, split order and six aggregate scores.
Without that directory, only the external-artifact test is skipped.
A fresh ranking run would need an independent comparison of the prepared
artifact and all 300 ranked rows against these references. Equal hit totals
alone cannot establish identical ranks, scores or output bytes.
