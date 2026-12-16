import unittest, tempfile
from pathlib import Path
from archive_report import render
from gym_adapter import save


class ReportTest(unittest.TestCase):
    def test_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "cells/hover/status.json", dict(label="<tag>"))
            self.assertIn("&lt;tag&gt;", render(root))
            self.assertEqual(render(root).count("<section>"), 3)
