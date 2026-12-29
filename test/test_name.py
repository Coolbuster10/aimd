"""The project's name is written in lib/launcher/name.py only, and the documents for users follow it."""
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lib"))
from launcher.name import COMMAND, NAME

# The name at the time of writing. If you changed the name, replace the old one in the documents below, then here.
WRITTEN = "AIMD"
DOCUMENTS = ("README.md", "CREDITS.md", "docs/ARCHITECTURE.md")


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as file:
        return file.read()


class Name(unittest.TestCase):
    def test_the_program_takes_it_from_one_place(self):
        files = ["install", "build-llama", "bin/cli", "bin/llama-server"]
        files += [f"lib/launcher/{name}" for name in os.listdir(os.path.join(ROOT, "lib/launcher")) if name.endswith(".py") and name != "name.py"]
        for path in files:
            self.assertIsNone(re.search(rf"\b({WRITTEN}|{NAME})\b", read(path), re.IGNORECASE), path)

    def test_the_documents_use_the_current_name(self):
        self.assertTrue(read("README.md").startswith(f"# {NAME}\n"))
        self.assertIn(f"/bin/{COMMAND} doctor", read("README.md"))
        if NAME != WRITTEN:
            for path in DOCUMENTS:
                self.assertIsNone(re.search(rf"\b{WRITTEN}\b", read(path), re.IGNORECASE), path)


if __name__ == "__main__":
    unittest.main()
