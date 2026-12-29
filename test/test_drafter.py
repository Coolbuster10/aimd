"""The drafter command with a small made-up file and a stand-in converter. Nothing is downloaded."""
import contextlib
import hashlib
import io
import os
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from launcher import drafter


def text(value):
    return struct.pack("<Q", len(value)) + value.encode()


class Drafter(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        for name in ("web", "llama"):
            os.makedirs(f"{self.folder}/{name}")
        good = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + text("dflash.target_feature") + struct.pack("<I", 8) + text("hc_mixed")
        for name, content in (("LICENSE", b"Apache"), ("NOTICE", b"by"), (drafter.SOURCE, b"source"), ("good", good)):
            with open(f"{self.folder}/web/{name}", "wb") as file:
                file.write(content)
        self.converter(f'cp "{self.folder}/web/good" "$6"')
        self.settings = {}
        for name, value in (("ADDRESS", f"file://{self.folder}/web/"), ("FOLDER", f"{self.folder}/kept"), ("SIZE", 6), ("KEPT", 1),
                            ("DIGEST", hashlib.sha256(b"source").hexdigest())):
            self.enter(mock.patch.object(drafter, name, value))
        self.enter(mock.patch.object(drafter.core, "folder", lambda: f"{self.folder}/llama"))
        self.enter(mock.patch.object(drafter.config, "path", self.settings.get))
        self.enter(mock.patch.object(drafter.config, "write", self.settings.update))

    def enter(self, patch):
        patch.start()
        self.addCleanup(patch.stop)

    def converter(self, line):
        with open(f"{self.folder}/llama/llama-quantize", "w") as file:
            file.write(f"#!/bin/sh\n{line}\n")
        os.chmod(file.name, 0o755)

    def run_it(self, answer="yes"):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            drafter.get(lambda: answer)
        return said.getvalue()

    def test_size_and_license_come_first_and_no_means_no(self):
        for answer in ("", "no"):
            said = self.run_it(answer)
            self.assertIn("Apache 2.0", said)
            self.assertIn("MB from https://huggingface.co/", said)
        self.assertEqual((self.settings, os.path.exists(drafter.FOLDER)), ({}, False))

    def test_it_converts_sets_it_and_keeps_the_license(self):
        self.run_it()
        self.assertEqual(self.settings, {"drafter": f"{drafter.FOLDER}/{drafter.RESULT}"})
        self.assertEqual(sorted(os.listdir(drafter.FOLDER)), sorted([drafter.RESULT, "LICENSE", "NOTICE"]))
        self.assertIn("already set", self.run_it())

    def test_a_failure_changes_nothing(self):
        for line, digest in (("exit 1", drafter.DIGEST), (f'cp "{self.folder}/web/NOTICE" "$6"', drafter.DIGEST), ("true", "0" * 64)):
            self.converter(line)
            with mock.patch.object(drafter, "DIGEST", digest), self.assertRaises(drafter.Failed):
                self.run_it()
            self.assertEqual((self.settings, sorted(os.listdir(drafter.FOLDER))), ({}, ["LICENSE", "NOTICE"]))


if __name__ == "__main__":
    unittest.main()
