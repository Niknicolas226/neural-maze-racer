"""Smoke tests for CML Studio GUI module and packaged executable."""

from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent


class TestGUISmoke(unittest.TestCase):
    def test_app_check_flag(self):
        res = subprocess.run(
            [sys.executable, str(ROOT / "cml_app.py"), "--check"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("CML Studio OK", res.stdout)

    def test_dist_executable_check(self):
        exe = ROOT / "dist" / "cml-studio"
        if not exe.exists():
            self.skipTest("dist/cml-studio not built yet")
        res = subprocess.run(
            [str(exe), "--check"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("CML Studio OK", res.stdout)


if __name__ == "__main__":
    unittest.main()

