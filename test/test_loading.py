"""When a model is loaded without mmap, and that Qwen4's lookup table is never loaded into memory. Large files here are sparse.

The last test starts the real llama.cpp builds. It only runs with QWEN4_MODEL=/path/to/the/first/file/of/Qwen4.gguf.
"""
import json
import os
import re
import struct
import subprocess
import sys
import unittest

import test_router
from test_router import ROOT

sys.path.insert(0, os.path.join(ROOT, "lib"))
from launcher.name import COMMAND, NAME

SETTINGS = f".config/{COMMAND}/config.json"
from launcher import core, loading, router

GIB = 1 << 30
SHAPE = {"block_count": 10, "attention.head_count": 4, "attention.head_count_kv": 2, "attention.key_length": 64,
         "attention.value_length": 64, "embedding_length": 256, "context_length": 4096}
MODES = ("auto", "mmap", "none", "mlock", "mmap+mlock", "dio")


def text(value):
    return struct.pack("<Q", len(value)) + value.encode()


class Loading(unittest.TestCase):
    setUp, install, start = test_router.Router.setUp, test_router.Router.install, test_router.Router.start

    def model(self, name="m.gguf", size=GIB, tensor="w", **shape):
        path = os.path.join(self.home, name)
        values = {k: v for k, v in {**SHAPE, **shape}.items() if v is not None}
        with open(path, "wb") as file:
            file.write(b"GGUF" + struct.pack("<IQQ", 3, 1, len(values) + 1) + text("general.architecture") + struct.pack("<I", 8) + text("x"))
            for key, value in values.items():
                file.write(text(f"x.{key}") + struct.pack("<II", 4, value))
            file.write(text(tensor) + struct.pack("<IQIQ", 1, 4, 0, 0))
        os.truncate(path, size)
        return path

    def settings(self, **values):
        os.makedirs(os.path.join(self.home, os.path.dirname(SETTINGS)), exist_ok=True)
        with open(os.path.join(self.home, SETTINGS), "w") as file:
            json.dump(values, file)

    def added(self, *args):
        """(the options the router added, its log line)"""
        _, out, err = self.start(args)
        got = json.loads(out)["args"]
        self.assertEqual(got[:len(args)], list(args))
        return got[len(args):], err

    def test_a_model_that_fits_is_loaded_without_mmap(self):
        for asked in ("--load-mode", "-lm"):
            added, err = self.added("-m", self.model(), asked, "mmap", "-c", "4096")
            self.assertEqual(added, ["--load-mode", "none"])
            self.assertIn("loaded without mmap: needs up to 3.0 of", err)

    def test_anything_else_that_was_asked_for_stays(self):
        model = self.model()
        self.assertEqual(self.added("-m", model)[0], [])
        for mode in MODES:
            if mode != "mmap":
                self.assertEqual(self.added("-m", model, "--load-mode", "mmap", "--load-mode", mode)[0], [])

    def test_whatever_would_not_fit_keeps_mmap(self):
        small, large = self.model(), self.model("large.gguf", 900 * GIB)
        for args in (["-m", large], ["-m", small, "-md", large], ["-m", small, "--mmproj", large], ["-m", small, "-c", str(1 << 30)],
                     ["-m", self.model("long.gguf", context_length=1 << 30)]):
            added, err = self.added(*args, "--load-mode", "mmap")
            self.assertEqual(added, [], args)
            self.assertIn("and 3 must stay free", err)

    def test_whatever_cannot_be_measured_keeps_mmap(self):
        model = self.model()
        for args in (["-m", "/not/there.gguf"], ["-m", model, "--mmproj", "/not/there"], ["-m", model, "-c", "many"],
                     ["-m", self.model("odd.gguf", block_count=None)], ["-m", self.model("zero.gguf", full_attention_interval=0)]):
            self.assertEqual(self.added(*args, "--load-mode", "mmap")[0], [], args)

    def test_the_switch(self):
        args = ["-m", self.model(), "--load-mode", "mmap"]
        self.settings(load_without_mmap=False)
        self.assertEqual(self.added(*args)[0], [])
        self.settings(load_without_mmap=True)
        self.assertEqual(self.added(*args)[0], ["--load-mode", "none"])
        self.settings(load_without_mmap="yes")
        added, err = self.added(*args)
        self.assertEqual(added, [])
        self.assertIn("must be true or false", err)

    def test_the_spare_memory(self):
        model, free = self.model(), loading.citron.available
        self.addCleanup(setattr, loading.citron, "available", free)
        need = loading.needed([model], [], [], 4096, 2)
        loading.citron.available = lambda: need + 3 * GIB
        self.assertIn("without mmap", loading.check([model], [], [], 4096, 2))
        loading.citron.available = lambda: need + 3 * GIB - 1
        with self.assertRaises(loading.No):
            loading.check([model], [], [], 4096, 2)

    def test_a_huge_lookup_table_is_never_loaded_or_counted(self):
        first = self.model("q-00001-of-00002.gguf")
        self.model("q-00002-of-00002.gguf", 900 * GIB, "per_layer_token_embd.weight")
        for mode in MODES:
            for lazy in ([], ["--lazy-mode", "auto"], ["--lazy-mode", "off"]):
                added, err = self.added("-m", first, "--load-mode", mode, *lazy)
                self.assertEqual(added, ["--lazy-mode", "on"] + (["--load-mode", "none"] if mode == "mmap" else []))
                self.assertIn("lookup table stays on disk", err)

    @unittest.skipUnless(os.environ.get("QWEN4_MODEL"), "needs QWEN4_MODEL, the real model")
    def test_the_real_builds_leave_the_table_on_disk(self):
        """Each server is stopped when it names its buffers, before it reads any weights."""
        builds = {core.folder(), core.patched()[0] or core.folder()}
        for build in sorted(builds):
            for mode in MODES:
                args = ["-m", os.environ["QWEN4_MODEL"], "-c", "4096", "--port", "8097", "--verbosity", "4", "-fit", "off",
                        "--load-mode", mode, "--lazy-mode", "off", *self.added("-m", os.environ["QWEN4_MODEL"], "--load-mode", mode, "--lazy-mode", "off")[0]]
                with subprocess.Popen([core.server(build), *args], env=core.environment(os.environ, build), stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, errors="replace") as process:
                    left_on_disk, buffers = False, []
                    for line in process.stdout:
                        left_on_disk |= "per_layer_token_embd.weight" in line and "lazy read enabled" in line
                        buffers += re.findall(r"(\S+) model buffer size = +(\d+)", line)
                        if len(buffers) == 3 or any(int(size) > 19000 for _, size in buffers):
                            break
                    process.kill()
                self.assertTrue(left_on_disk, (build, mode))
                self.assertEqual([kind for kind, size in buffers if int(size) > 19000 and kind != "CPU_Mapped"], [], (build, mode))


if __name__ == "__main__":
    unittest.main()
