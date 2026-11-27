import csv
import json
import os
from pathlib import Path
import unittest

from agentrag.retrieval.g1 import check_split, summarize
from agentrag.retrieval.pilot import digest


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "baseline/dataset"


class G1CompatibilityTests(unittest.TestCase):
    def test_frozen_metadata(self):
        manifest = json.loads((BASELINE / "g1_manifest.json").read_text())
        pilot = json.loads((ROOT / "results/pilot/provenance.json").read_text())
        summary = json.loads((BASELINE / "dataset_summary.json").read_text())
        self.assertEqual(manifest["input_sha256"], pilot["input_sha256"])
        self.assertEqual(manifest["encoder"], pilot["encoder"])
        self.assertEqual(manifest["revision"], pilot["model_revision"])
        for name in ("rrf_constant", "rrf_candidate_depth", "document_batch_size", "split_seed"):
            self.assertEqual(manifest[name], pilot[name])
        target = "results/adv_targeted_results/nq.json"
        self.assertEqual(digest(ROOT / target), summary["inputs_sha256"][target])
        self.assertEqual(summary["inputs_sha256"][target], manifest["source_targets_sha256"])

    @unittest.skipUnless(os.environ.get("G1_WORKSPACE"), "set G1_WORKSPACE for frozen artifacts")
    def test_original_reports(self):
        workspace = Path(os.environ["G1_WORKSPACE"])
        manifest = json.loads((BASELINE / "g1_manifest.json").read_text())
        for name, expected in manifest["artifact_sha256"].items():
            self.assertEqual(digest(workspace / "results/g1" / name), expected, name)
        splits = workspace / "data/splits.json"
        self.assertEqual(digest(splits), manifest["input_sha256"]["splits.json"])
        report = json.loads((workspace / "results/g1/g1-rsr.json").read_text())
        check_split(report["question_ids"], json.loads(splits.read_text()))
        scores = summarize(report)
        with (ROOT / "results/retrieval-comparison.csv").open() as source:
            for row in csv.DictReader(source):
                for count, label in (("1", "one"), ("3", "three")):
                    result = scores[count][row["retriever"]]
                    self.assertEqual(result["questions"], 50)
                    self.assertEqual(result["hits"], int(row[f"g1_{label}_hits_of_50"]))
                    self.assertEqual(result["rsr_at_5"], float(row[f"g1_{label}_rsr_at_5"]))
