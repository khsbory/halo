"""Offline acceptance tests for the fixture CLI and its generated files."""

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
CLI = ROOT / "generate_fixtures.py"


class FixtureTests(unittest.TestCase):
    def setUp(self):
        # Keep test-created files within this component, with automatic cleanup.
        scratch = tempfile.TemporaryDirectory(prefix=".fixture-test-", dir=ROOT)
        self.addCleanup(scratch.cleanup)
        self.out = Path(scratch.name)

    def cli(self, *args, success=True):
        run = subprocess.run(
            [sys.executable, str(CLI), *args], capture_output=True, text=True, encoding="utf-8"
        )
        if success:
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        else:
            self.assertNotEqual(run.returncode, 0, run.stdout + run.stderr)
        return run.stdout + run.stderr

    def test_generated_counts_and_checked_in_artifacts(self):
        self.assertIn("340", self.cli("--check"))
        files = sorted((ROOT / "manifests").glob("*.json"))
        self.assertEqual(len(files), 30)
        pages, rows, hard = Counter(), Counter(), Counter()
        for file in files:
            data = json.loads(file.read_text(encoding="utf-8"))
            split = data["split"]
            pages[split] += 1
            rows[split] += len(data["items"])
            self.assertEqual(data["provenance"], "synthetic_design_review_only")
            for row in data["items"]:
                self.assertNotIn("utterance", row)
                self.assertNotIn("gold_label", row)
                if row["hard_subtype"]:
                    hard[split, row["design_intent"]] += 1
        self.assertEqual(pages, {"train": 17, "val": 4, "test": 9})
        self.assertEqual(rows, {"train": 200, "val": 40, "test": 100})
        for split in pages:
            self.assertEqual(hard[split, "clear"], hard[split, "unclear"])
            self.assertGreaterEqual(4 * hard[split, "clear"], rows[split])

    def test_repeat_generation_is_byte_identical(self):
        self.cli("--output", str(self.out))
        snapshot = {p.relative_to(self.out): p.read_bytes() for p in self.out.glob("*/*")}
        self.assertEqual(len(snapshot), 60)
        self.cli("--output", str(self.out))
        self.assertEqual(snapshot, {p.relative_to(self.out): p.read_bytes() for p in self.out.glob("*/*")})

    def test_check_rejects_non_native_button_without_rewriting(self):
        self.cli("--output", str(self.out))
        page = sorted((self.out / "pages").glob("*.html"))[0]
        changed = page.read_bytes().replace(b"<button", b"<span", 1)
        page.write_bytes(changed)
        self.assertIn("button", self.cli("--check", "--output", str(self.out), success=False))
        self.assertEqual(page.read_bytes(), changed)

    def test_check_rejects_unexpected_page(self):
        self.cli("--output", str(self.out))
        (self.out / "pages" / "unexpected.html").write_text("unexpected", encoding="utf-8")
        self.assertIn("unexpected.html", self.cli("--check", "--output", str(self.out), success=False))

    def test_check_rejects_cross_split_pair(self):
        self.cli("--output", str(self.out))
        files = sorted((self.out / "manifests").glob("*.json"))
        data = [json.loads(p.read_text(encoding="utf-8")) for p in files]
        train = next(page for page in data if page["split"] == "train")
        index = next(i for i, page in enumerate(data) if page["split"] == "test")
        pair_id = next(row["pair_id"] for row in train["items"] if row["pair_id"])
        row = next(row for row in data[index]["items"] if row["pair_id"])
        old = row["pair_id"]
        for row in data[index]["items"]:
            if row["pair_id"] == old:
                row["pair_id"] = pair_id
        files[index].write_text(json.dumps(data[index], ensure_ascii=False), encoding="utf-8")
        self.assertIn("pair", self.cli("--check", "--output", str(self.out), success=False))


if __name__ == "__main__":
    unittest.main()
