"""Verify the offline generator with invented data, and the committed catalog."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
CRATE = HERE.parent / "crates" / "koaiu-models"
CATALOG = "models_dev_capabilities.json"
SAMPLE = HERE / "example.json"
INPUT = "3ea850965effa8422bb55e039e899aa5a32e085ebd4d785d9686247b87b1dee1"
OUTPUT = "3fb4559aba90b47bc11f380e82462f900d037366e7c2c740a7983dd49eba0a6d"

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("generate", HERE / "generate.py")
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


def run(*arguments):
    return subprocess.run([sys.executable, "-I", str(HERE / "generate.py"), *map(str, arguments)],
                          capture_output=True, text=True)


def build(directory, *options, source=SAMPLE, digest=INPUT):
    return run(source, "--source-version", "synthetic-v3", "--input-sha256", digest,
               "--output-dir", directory, *options)


def make(providers):
    """The common entries, the differences of the providers and the notes for an input."""
    models = {provider: {"models": models} for provider, models in providers.items()}
    catalog, notes = generator.generate(json.dumps(models).encode())
    catalog = json.loads(catalog)
    return catalog["models"], catalog["providers"], notes


class CatalogTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)

    def test_the_pinned_sample(self):
        first, second = self.work / "first", self.work / "second"
        result = build(first)
        self.assertEqual(result.returncode, 0, result.stderr)
        file = first / CATALOG
        self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), OUTPUT)
        catalog = json.loads(file.read_bytes())
        common, own = catalog["models"], catalog["providers"]
        self.assertEqual(common["demo-almanac"], {
            "context": 8192, "input_limit": 6144, "output": 128, "input": ["image", "text"],
            "efforts": ["low", "high"], "reasoning": True, "structured_output": False, "tools": True})
        self.assertEqual(common["openai/demo-edition"], common["demo-almanac"])
        self.assertEqual(own["openai"]["demo-almanac"], {})
        # A reseller keeps its own statements, and what it does not state.
        self.assertEqual(own["example-a"]["demo-almanac"], {
            "context": 4096, "input_limit": None, "efforts": None, "structured_output": None,
            "tools": False})
        # Two resellers disagree about tools, so nothing is claimed in common.
        self.assertEqual(common["demo-map"], {"input": []})
        self.assertEqual(own["example-b"]["demo-map"], {"tools": False})
        # Its creator knows it best, and the other service keeps its own entry.
        self.assertEqual(common["glm-demo"], {"context": 200, "tools": True})

        report = json.loads((first / "changes.json").read_bytes())
        self.assertEqual(report["ignored"], {
            "effort turbo": 1, "limit.context out of range": 1, "modality pdf": 1,
            "model without facts": 1, "undecided tools": 1})
        self.assertIn("alibaba", report["missing_creators"])
        self.assertNotIn("openai", report["missing_creators"])
        self.assertEqual(report["changes"], [])
        self.assertEqual(report["new_providers"], ["example-a", "example-b", "openai", "zhipuai"])
        self.assertIn("not checked without --previous", result.stderr)
        self.assertEqual(report["coverage"]["openai"]["after"]["input_limit"], 1)

        result = build(second, "--previous", file)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(file.read_bytes(), (second / CATALOG).read_bytes())
        repeated = json.loads((second / "changes.json").read_bytes())
        self.assertEqual((repeated["previous_sha256"], repeated["changes"]), (OUTPUT, []))

    def test_a_recorded_run_can_be_repeated(self):
        self.assertEqual(build(self.work / "run").returncode, 0)
        record = self.work / "run" / "source.json"
        self.assertEqual(json.loads(record.read_bytes())["input_sha256"], INPUT)
        result = run(SAMPLE, "--reproduce", record)
        self.assertEqual((result.returncode, result.stdout.split()), (0, ["Reproduced", OUTPUT]))
        record.write_text(record.read_text().replace(OUTPUT, "0" * 64))
        self.assertIn("another catalog", run(SAMPLE, "--reproduce", record).stderr)
        record.write_text(record.read_text().replace(INPUT, "0" * 64))
        self.assertIn("SHA-256 mismatch", run(SAMPLE, "--reproduce", record).stderr)

    def test_rejects_wrong_digest_duplicate_keys_and_existing_output(self):
        path = self.work / "result"
        self.assertIn("SHA-256 mismatch", build(path, digest="f" * 64).stderr)
        self.assertIn("are required", run(SAMPLE, "--output-dir", path).stderr)
        source = self.work / "input.json"
        for data, message in [(b'{"a":{"models":{},"models":{}}}', "duplicate key"),
                              (b'{"a":{"models":{"m":{}}}}', "no usable"),
                              (b'{"a":{}}', "models object")]:
            source.write_bytes(data)
            result = build(path, source=source, digest=hashlib.sha256(data).hexdigest())
            self.assertIn(message, result.stderr)
        self.assertFalse(path.exists())
        path.mkdir()
        self.assertIn("new output directory", build(path).stderr)
        self.assertEqual(list(path.iterdir()), [])

    def test_lost_data_stops_the_run(self):
        models = {f"m-{n}": {"tool_call": True, "limit": {"context": 9}} for n in range(100)}
        full = {"shop": models, "tiny": {"t": {"tool_call": True}}}

        def attempt(name, providers, *options):
            data = json.dumps({key: {"models": value} for key, value in providers.items()}).encode()
            source = self.work / "input.json"
            source.write_bytes(data)
            result = build(self.work / name, *options, source=source,
                           digest=hashlib.sha256(data).hexdigest())
            return result, (self.work / name / CATALOG).exists()

        self.assertTrue(attempt("full", full)[1])
        previous = ("--previous", self.work / "full" / CATALOG)
        without = lambda count: {**full, "shop": dict(list(models.items())[count:])}
        self.assertTrue(attempt("few", without(5), *previous)[1])
        result, written = attempt("many", without(6), *previous)
        self.assertEqual((result.returncode, written), (1, False))
        self.assertIn("shop: models lost for 6 of 100", result.stderr)
        # The report is there to look at.
        report = json.loads((self.work / "many" / "changes.json").read_bytes())
        self.assertEqual(len(report["changes"]), 12)
        self.assertTrue(attempt("more", without(6), *previous, "--max-loss", 6)[1])

        # The models are still there, but nobody states their tools.
        silent = {**full, "shop": {key: {"limit": {"context": 9}} for key in models}}
        result, written = attempt("silent", silent, *previous, "--allow-loss", "shop")
        self.assertEqual((result.returncode, written), (1, False))
        self.assertIn("(common): tools lost for 100 of 101", result.stderr)
        self.assertNotIn("shop: tools", result.stderr)
        accepted = ("--allow-loss", "shop", "--allow-loss", "(common)")
        self.assertTrue(attempt("silenced", silent, *previous, *accepted)[1])
        gone = {"shop": models}
        self.assertIn("tiny: no longer in the input", attempt("gone", gone, *previous)[0].stderr)
        self.assertTrue(attempt("allowed", gone, *previous, "--allow-loss", "tiny")[1])

    def test_statements_keep_their_meaning(self):
        effort = lambda *values: {"reasoning_options": [{"type": "effort", "values": list(values)}]}
        common, _, _ = make({"a": {
            "empty": effort(), "unknown": {**effort("turbo", None), "tool_call": False},
            "mixed": effort("max", "turbo"), "denied": {**effort("low"), "reasoning": False},
            "limits": {"limit": {"context": True, "input": 0, "output": 5}},
        }})
        self.assertEqual(common, {
            "empty": {"efforts": []}, "unknown": {"tools": False}, "mixed": {"efforts": ["max"]},
            "denied": {"reasoning": False}, "limits": {"output": 5}})

        yes, no = {"tool_call": True}, {"tool_call": False}
        common, own, _ = make({"a": {"m": yes}, "b": {"m": yes}, "c": {"m": no}, "d": {"m": yes, "n": no}})
        self.assertEqual(common["m"], {"tools": True})
        self.assertEqual((own["b"]["m"], own["c"]["m"]), ({}, {"tools": False}))
        common, own, notes = make({"a": {"m": {**yes, "reasoning": True}}, "b": {"m": {**no, "reasoning": True}}})
        self.assertEqual(common["m"], {"reasoning": True})
        self.assertEqual(own["a"]["m"], {"tools": True})
        self.assertEqual(notes["ignored"], {"undecided tools": 1})

    def test_only_the_creator_of_a_model_outweighs_others(self):
        size = lambda tokens, claim=None: {"limit": {"context": tokens}, "canonical_model_id": claim}
        kimi = "moonshotai/kimi-9"
        # Alibaba is the first name, a creator of other models and offers its own version.
        common, own, _ = make({
            "alibaba": {"kimi-9": size(1, kimi)}, "moonshotai": {"kimi-9": size(2, kimi)},
            "shop-a": {"kimi-9": size(1, kimi)}, "shop-b": {"kimi-9": size(1, kimi)}})
        self.assertEqual((common["kimi-9"], common[kimi]), ({"context": 2}, {"context": 2}))
        self.assertEqual((own["alibaba"]["kimi-9"], own["moonshotai"]["kimi-9"]), ({"context": 1}, {}))
        # Without the creator it counts like every other service.
        common, _, _ = make({"alibaba": {"kimi-9": size(1, kimi), "kimi-8": size(1)},
                             "shop-a": {"kimi-9": size(3, kimi), "kimi-8": size(3)},
                             "shop-b": {"kimi-9": size(3, kimi), "kimi-8": size(3)}})
        self.assertEqual((common["kimi-9"], common["kimi-8"]), ({"context": 3}, {"context": 3}))
        # Two services of one creator stay apart. The preferred one describes the model.
        common, own, _ = make({"alibaba-cn": {"qwen-9": size(1), "qwen-8": size(1)}, "alibaba": {"qwen-9": size(2)},
                               "shop-a": {"qwen-8": size(3)}, "shop-b": {"qwen-8": size(3)}})
        self.assertEqual((common["qwen-9"], common["qwen-8"]), ({"context": 2}, {"context": 1}))
        self.assertEqual(own["alibaba-cn"]["qwen-9"], {"context": 1})
        # A plan of the creator has limits of its own.
        common, _, _ = make({"kimi-code-plan-global": {"kimi-9": size(1)}, "shop-a": {"kimi-9": size(3)}})
        self.assertNotIn("kimi-9", common)
        # The claim tells the creator, even if the name does not.
        common, _, _ = make({"google": {"lyria-9": size(1, "google/lyria-9")}, "shop-a": {"lyria-9": size(3)}})
        self.assertEqual(common["lyria-9"], {"context": 1})

    def test_a_claimed_name_describes_the_same_model(self):
        size = lambda tokens, claim: {"limit": {"context": tokens}, "canonical_model_id": claim}
        common, _, _ = make({"a-shop": {"kimi-9-fast": size(1, "moonshotai/kimi-9")},
                             "b-shop": {"x/Kimi-9": size(2, "moonshotai/kimi-9")}})
        self.assertEqual(common["moonshotai/kimi-9"], {"context": 2})
        common, _, _ = make({"a-shop": {"kimi-9-fast": size(1, "moonshotai/kimi-9")}})
        self.assertNotIn("moonshotai/kimi-9", common)
        # The first of two shops does not win.
        common, _, _ = make({"a-shop": {"x/kimi-9": size(1, "moonshotai/kimi-9")},
                             "b-shop": {"y/kimi-9": size(2, "moonshotai/kimi-9")}})
        self.assertEqual(common.get("moonshotai/kimi-9"), None)
        # The creator can use another name for its own model.
        common, _, _ = make({"a-shop": {"seed-9": size(1, "bytedance-seed/seed-9")},
                             "volcengine": {"doubao-seed-9-261001": size(2, "bytedance-seed/seed-9")}})
        self.assertEqual(common["bytedance-seed/seed-9"], {"context": 2})

    def test_the_committed_catalog_is_the_documented_one(self):
        catalog = (CRATE / "data" / CATALOG).read_bytes()
        provenance = (CRATE / "PROVENANCE.md").read_text(encoding="utf-8")
        self.assertIn(generator.digest(catalog), provenance)
        scopes = generator.scopes(catalog)
        count = sum(len(entries) for provider, entries in scopes.items() if provider)
        self.assertIn(f"{len(scopes['']):,} common entries", provenance)
        self.assertIn(f"{count} entries of {len(scopes) - 1} providers", provenance)


if __name__ == "__main__":
    unittest.main()
