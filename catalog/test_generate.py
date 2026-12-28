"""Verify the offline generator with the included synthetic data."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "example.json"
INPUT = "258fde02a890f11a1a43dd90a593d2c83d515902462021d9d5e0fc914b173c33"
OUTPUT = "d644c74fb76183e1eae8bf5ba35b311182a3c1137cea8655b14910ef0764da9d"


def build(directory, *options, source=SAMPLE, digest=INPUT):
    return subprocess.run(
        [sys.executable, "-I", str(HERE / "generate.py"), str(source),
         "--source-version", "synthetic-v1", "--input-sha256", digest,
         "--output-dir", str(directory), *options],
        capture_output=True, text=True,
    )


class CatalogTests(unittest.TestCase):
    def test_pinned_conversion_and_change_report(self):
        with tempfile.TemporaryDirectory() as work:
            first, second = Path(work) / "first", Path(work) / "second"
            result = build(first)
            self.assertEqual(result.returncode, 0, result.stderr)
            file = first / "models_dev_capabilities.json"
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), OUTPUT)
            catalog = json.loads(file.read_bytes())
            facts = catalog["models"]["demo-edition"]
            self.assertEqual(facts, catalog["providers"]["openai"]["demo-almanac"])
            self.assertEqual(facts["efforts"], ["low", "high"])
            self.assertTrue(facts["tools"])
            self.assertFalse(facts["structured_output"])
            self.assertEqual(catalog["models"]["demo-map"], {"input": []})

            report = json.loads((first / "changes.json").read_bytes())
            self.assertEqual(report["input_sha256"], INPUT)
            self.assertEqual(report["output_lf_sha256"], OUTPUT)
            self.assertEqual(len(report["changes"]), 4)
            result = build(second, "--previous", str(file))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(file.read_bytes(), (second / file.name).read_bytes())
            repeated = json.loads((second / "changes.json").read_bytes())
            self.assertEqual(repeated["previous_lf_sha256"], OUTPUT)
            self.assertEqual(repeated["changes"], [])

    def test_rejects_wrong_digest_duplicate_keys_and_existing_output(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "result"
            self.assertIn("SHA-256 mismatch", build(path, digest="f" * 64).stderr)
            source = Path(work) / "ambiguous.json"
            data = b'{"a":{"models":{},"models":{}}}'
            source.write_bytes(data)
            result = build(path, source=source, digest=hashlib.sha256(data).hexdigest())
            self.assertIn("duplicate key", result.stderr)
            self.assertFalse(path.exists())
            path.mkdir()
            self.assertIn("new output directory", build(path).stderr)
            self.assertEqual(list(path.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
