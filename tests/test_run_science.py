"""Fresh-checkout orchestration boundaries; no model fitting or raw records."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_science as runner


class ReproductionRunnerTests(unittest.TestCase):
    def test_relative_paths_resolve_from_checkout_not_cwd(self):
        root = Path(tempfile.gettempdir()) / "science-checkout"
        self.assertEqual(runner.resolve_path(Path("data"), root), (root / "data").resolve())

    def test_work_tree_cannot_overlap_raw_or_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "repo"
            raw = root / "data"
            for work in (root, root.parent, raw, raw / "work"):
                with self.assertRaises(ValueError):
                    runner.validate_work_dir(work, raw, root)
            runner.validate_work_dir(root / "derived/reproduction", raw, root)

    def test_unowned_nonempty_work_tree_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            work = root / "work"
            work.mkdir()
            (work / "report.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "no reproduction manifest"):
                runner.validate_work_dir(work, root / "data", root / "repo")

    def test_provenance_changes_do_not_reuse_caches(self):
        saved = {"package_sha256": {"script": "abc"}, "dependencies": {"numpy": "2.2.6"}}
        runner.check_provenance(saved, dict(saved))
        with self.assertRaisesRegex(ValueError, "package_sha256"):
            runner.check_provenance(saved, {**saved, "package_sha256": {"script": "def"}})

    def test_aggregate_reports_alone_are_not_prerequisites(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for relative in runner.PREREQUISITES["extensions"]:
                if relative.startswith("reports/"):
                    path = work / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "derived/primary_features.npz"):
                runner.check_prerequisites("extensions", work)

    def test_secondary_snapshot_detects_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = root / "derived/primary_features.npz"
            primary.parent.mkdir()
            primary.write_bytes(b"original")
            runner.protect_primary(root)
            runner.protect_primary(root)
            primary.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Protected primary artifacts changed"):
                runner.protect_primary(root)

    def test_stage_commands_have_scientific_sources(self):
        root = Path(__file__).resolve().parents[1]
        for commands in runner.STAGES.values():
            for command in commands:
                self.assertTrue((root / "scripts" / command[0]).is_file(), command)
        names = [c[0] for commands in runner.STAGES.values() for c in commands]
        self.assertNotIn("build_presentation.py", names)
        self.assertNotIn("run_pipeline.py", names)
        for name in ("classification_models.py", "extension_temporal.py", "extension_clock.py"):
            command = next(c for commands in runner.STAGES.values() for c in commands if c[0] == name)
            self.assertIn("--rerun", command)

    def test_staging_copies_only_package_and_preserves_raw_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            raw, work = base / "raw", base / "work"
            raw.mkdir()
            record = raw / "synthetic.psv"
            record.write_bytes(b"synthetic fixture\n")
            root = Path(__file__).resolve().parents[1]
            runner.stage_package(work, raw, {}, {"A": [record]}, root)
            staged = work / "data/training_setA/synthetic.psv"
            self.assertEqual(staged.read_bytes(), record.read_bytes())
            self.assertFalse((work / "reports").exists())
            self.assertFalse((work / "index.html").exists())
            runner.stage_package(work, raw, {}, {"A": [record]}, root)
            (work / "scripts/numerics.py").write_text("modified source")
            with self.assertRaisesRegex(ValueError, "Staged source changed"):
                runner.stage_package(work, raw, {}, {"A": [record]}, root)


if __name__ == "__main__":
    unittest.main()
