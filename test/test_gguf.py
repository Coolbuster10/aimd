import os
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lib"))
from launcher.name import COMMAND, NAME

from launcher import gguf


def text(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def key(name, kind, raw):
    return text(name) + struct.pack("<I", kind) + raw


KEYS = [
    key("general.architecture", 8, text("tiny")),
    key("tiny.block_count", 4, struct.pack("<I", 3)),
    key("tokenizer.tokens", 9, struct.pack("<IQ", 8, 2) + text("a") + text("bc")),
    key("tokenizer.scores", 9, struct.pack("<IQ", 6, 2) + bytes(8)),
]
TENSOR = text("w") + struct.pack("<IQQIQ", 2, 4, 4, 18, 0)


def model(keys=KEYS, tensors=(TENSOR,), version=3, tensor_count=None, key_count=None):
    count = len(tensors) if tensor_count is None else tensor_count
    head = b"GGUF" + struct.pack("<IQQ", version, count, len(keys) if key_count is None else key_count)
    return head + b"".join(keys) + b"".join(tensors)


class Reader(unittest.TestCase):
    def write(self, data, name="m.gguf"):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = os.path.join(folder.name, name)
        with open(path, "wb") as file:
            file.write(data)
        return path

    def test_reads_values_and_tensor_types(self):
        header = gguf.Header(self.write(model()))
        self.assertEqual(header.metadata, {"general.architecture": "tiny", "tiny.block_count": 3})
        self.assertEqual(header.types, {"IQ3_XXS": 1})

    def test_measures_a_tensor_up_to_the_next_one_or_the_end(self):
        tensors = [text(n) + struct.pack("<IQIQ", 1, 4, 0, at) for n, at in (("b", 96), ("a", 0))]
        header = gguf.Header(self.write(model(tensors=tensors) + bytes(100)))
        self.assertEqual([header.tensor_size(n) for n in "abc"], [96, 4, 0])

    def test_every_truncation_is_refused(self):
        data = model()
        for length in range(len(data)):
            with self.assertRaises(gguf.BadModel, msg=length):
                gguf.Header(self.write(data[:length]))

    def test_hostile_sizes_are_refused(self):
        big = 2**64 - 1
        for data in (
            model(version=99),
            model(tensor_count=big),
            model(key_count=big),
            model([struct.pack("<Q", big)]),
            model([key("a", 8, struct.pack("<Q", big))]),
            model([key("a", 9, struct.pack("<IQ", 8, big))]),
            model([key("a", 9, struct.pack("<IQ", 10, big))]),
            model([key("a", 9, struct.pack("<IQ", 9, 1))]),
            model([key("a", 77, b"")]),
            model([key("a", 8, struct.pack("<Q", 1) + b"\xff")]),
            model(tensors=[text("w") + struct.pack("<I", 2**32 - 1)]),
        ):
            with self.assertRaises(gguf.BadModel):
                gguf.Header(self.write(data))

    def test_explain(self):
        path = self.write(model(), "x-00001-of-00002.gguf")
        run = subprocess.run([os.path.join(ROOT, "bin/cli"), "explain", path], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0)
        self.assertIn(f"{NAME} Core", run.stdout)
        self.assertIn("1 file(s) missing", run.stdout)
        self.assertIn("Drafter:       none, unless one is chosen", run.stdout)
        with open(os.path.join(os.path.dirname(path), "dflash-x.gguf"), "w"):
            run = subprocess.run([os.path.join(ROOT, "bin/cli"), "explain", path], capture_output=True, text=True)
        self.assertIn("Drafter:       dflash-x.gguf, if Unsloth passes it on", run.stdout)
        run = subprocess.run([os.path.join(ROOT, "bin/cli"), "explain", __file__], capture_output=True, text=True)
        self.assertEqual((run.returncode, run.stderr), (1, f"{COMMAND}: not a GGUF file\n"))


if __name__ == "__main__":
    unittest.main()
