"""Notebook format and run-provenance regression tests."""
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nbformat

from rfid_transition.notebook_run import NotebookRun, STAGES


class NotebookTests(unittest.TestCase):
    def test_public_notebooks_validate_and_are_executable(self):
        for stage in STAGES:
            with self.subTest(stage=stage):
                path = Path("notebooks") / f"{stage}.ipynb"
                book = nbformat.read(path, as_version=4)
                nbformat.validate(book)
                self.assertTrue(any(cell.cell_type == "markdown" for cell in book.cells))
                code = [cell.source for cell in book.cells if cell.cell_type == "code"]
                self.assertGreaterEqual(len(code), 3)
                for source in code:
                    compile(source, str(path), "exec")

    def test_run_rejects_modified_results_and_stale_dependencies(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            copytree("notebooks", root / "notebooks")
            copytree("configs", root / "configs")
            with patch.dict(os.environ, {"FYP_DATA_ROOT": str(root), "FYP_MODE": "quick",
                                         "FYP_RUN_ID": "test-run", "FYP_JOBS": "1"}):
                run = NotebookRun(root, start=True)
                artifact = run.out / "audit/example.json"
                artifact.write_text("{}")
                run.finish(0, ["audit/example.json"])
                run.finish(1, depends=(0,))
                NotebookRun(root).require(1)
                artifact.write_text('{"modified":true}')
                with self.assertRaisesRegex(ValueError, "Artifact changed"):
                    NotebookRun(root).require(1)
                NotebookRun(root).finish(0, ["audit/example.json"])
                with self.assertRaisesRegex(ValueError, "Upstream results changed"):
                    NotebookRun(root).require(1)
