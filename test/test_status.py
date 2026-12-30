"""What `status` says about the memory. The numbers are made up."""
import contextlib
import io
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from launcher import status

GIB, MIB = 1 << 30, 1 << 20
FIT = {"kind": "nemochonk", "gpu": 25354 * MIB, "besides": 300 * MIB, "per_token": 5280, "most": 131072}


class Status(unittest.TestCase):
    def shown(self, available, used, limit, settings, loaded, context=65536, fit=FIT):
        now = {"model": "Nemo", "engine": "its engine", "context": context, "reason": "-", "pid": 1, "started": 5, "port": None, "fit": fit}
        with (mock.patch.object(status.notify, "remembered", lambda _: now), mock.patch.object(status, "started", lambda _: 5 if loaded else None),
              mock.patch.object(status.citron, "available", lambda: available * MIB), mock.patch.object(status.gpu, "used", lambda: used * MIB),
              mock.patch.object(status.gpu, "limit", lambda: limit * MIB), mock.patch.object(status.memory.config, "read", lambda: settings),
              contextlib.redirect_stdout(io.StringIO()) as out):
            status.main()
        return dict((line.split(":", 1)[0], line.split(":", 1)[1].strip()) for line in out.getvalue().splitlines())

    def test_a_loaded_model(self):
        full = self.shown(712, 26184, 27136, {"memory": "full"}, True)  # 200 MiB of memory left for more context, 696 on the chip
        self.assertEqual((full["Memory mode"], full["Context"], full["Fits now"]), ("full", "65,536 tokens", "a context of up to 104,448 tokens"))
        self.assertNotIn("Limit", full)
        tight = self.shown(2000, 26680, 27136, {"memory": "full"}, True)  # 200 MiB left on the chip
        self.assertEqual(tight["Fits now"], "a context of up to 104,448 tokens")
        self.assertIn("allows only 104448 tokens, and the free memory 131072. That needs a limit of 26.7 GiB", tight["Limit"])
        self.assertEqual(self.shown(1300, 26184, 27136, {}, True)["Memory mode"], "safe")

    def test_none_is_loaded(self):
        free = self.shown(27000, 600, 27136, {"memory": "full"}, False)
        self.assertEqual((free["Model"], free["Fits now"]), ("none is loaded", "a context of up to 131,072 tokens, for Nemo"))
        self.assertEqual(self.shown(20000, 600, 27136, {"memory": "full"}, False)["Fits now"], "no context, for Nemo")
        self.assertIn("not known", self.shown(20000, 600, 27136, {}, False, fit=None)["Fits now"])


if __name__ == "__main__":
    unittest.main()
