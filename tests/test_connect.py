"""Verify handoff without reading a real clipboard or contacting Google."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import shutil

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("zsh"), "macOS shell")
class SignInTest(unittest.TestCase):
    def run_helper(self, success):
        auth_link = "https://accounts.google.com/o/oauth2/auth?redirect_uri=https%3A%2F%2Fexample.org&scope=x+y&state=a%2Fb"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = (ROOT/"Connect Colab.command").read_text()
            self.assertNotIn("/usr/bin/open", source)
            script = root/"connect test.command"
            script.write_text(source.replace("/usr/bin/pbcopy", "cat > copied").replace("stty ", "true "))
            binary = root/".venv/bin/colab"
            binary.parent.mkdir(parents=True)
            binary.write_text("#!/bin/sh\nprintf '  %s\\n' \"$TEST_URL\" >&2\nread -r code\n"
                              "test \"$code\" = fixture && exit \"$TEST_EXIT\"\nexit 3\n")
            binary.chmod(0o700)
            result = subprocess.run(["zsh", str(script)], input="fixture\n", text=True, capture_output=True,
                                    env=dict(os.environ, TEST_URL=auth_link, TEST_EXIT="0" if success else "1"),
                                    timeout=5)
            self.assertEqual((root/"copied").read_text(),auth_link)
            self.assertNotIn("fixture",result.stdout+result.stderr)
            self.assertNotIn(auth_link,result.stdout+result.stderr)
            self.assertEqual(result.returncode == 0,success)
            self.assertEqual((root/".aether/connected").is_file(),success)

    def test_signed_in(self):
        self.run_helper(True)

    def test_no_marker_after_rejected_login(self):
        self.run_helper(False)
