"""The commands doctor, update and rollback in a made-up home, with stand-in servers."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lib"))
from launcher.name import COMMAND, NAME

SETTINGS = f".config/{COMMAND}/config.json"
SERVER = """#!/bin/sh
[ "$1" = --version ] && echo "version: {name}" >&2
[ "$1" = --list-devices ] && echo "{devices}"
exit {status}
"""


class Commands(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home)
        self.build(".unsloth/llama.cpp/build/bin", "own")
        self.build("one", "one")
        self.build("two", "two")
        self.path = os.path.join(self.home, SETTINGS)
        os.makedirs(os.path.dirname(self.path))
        self.settings(model_folders=[])

    def build(self, folder, name, devices="  Vulkan0: a card", status=0):
        path = os.path.join(self.home, folder, "llama-server")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as file:
            file.write(SERVER.format(name=name, devices=devices, status=status))
        os.chmod(path, 0o755)

    def settings(self, **values):
        with open(self.path, "w") as file:
            json.dump(values, file)

    def core(self):
        with open(self.path) as file:
            return json.load(file).get("core")

    def unsloth_uses(self, folder):
        path = os.path.join(self.home, ".unsloth/studio/studio.db")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with sqlite3.connect(path) as database:
            database.execute("CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value_json TEXT)")
            database.execute("REPLACE INTO app_settings VALUES ('custom_llama_cpp_path', ?)", (json.dumps(folder),))
        database.close()

    def run_command(self, *args):
        done = subprocess.run([os.path.join(ROOT, "bin/cli"), *args], env={**os.environ, "HOME": self.home},
                              capture_output=True, text=True, timeout=20)
        return done.returncode, done.stdout + done.stderr

    def test_update_then_rollback(self):
        one, two = (os.path.realpath(os.path.join(self.home, name)) for name in ("one", "two"))
        self.assertIn("version: one", self.run_command("update", one)[1])
        self.run_command("update", two)
        self.run_command("update", two)  # twice must not lose the one before
        self.assertEqual(self.core(), two)
        self.assertEqual(self.run_command("rollback")[0], 0)
        self.assertEqual(self.core(), one)
        with open(self.path) as file:
            self.assertEqual(json.load(file)["model_folders"], [])  # the other settings stay

    def test_the_first_build_rolls_back_to_unsloths_own(self):
        self.assertIn("already in use", self.run_command("rollback")[1])
        self.run_command("update", os.path.join(self.home, "one"))
        self.assertIn("Unsloth's own llama.cpp", self.run_command("rollback")[1])
        self.assertEqual(self.core(), "unsloth")

    def test_a_build_that_does_not_work_is_refused(self):
        self.build("dead", "dead", status=1)
        self.build("blind", "blind", devices="none")
        for name in ("dead", "blind", "nowhere"):
            status, said = self.run_command("update", os.path.join(self.home, name))
            self.assertEqual((status, self.core()), (1, None), said)

    def test_doctor_names_each_problem_and_its_fix(self):
        self.unsloth_uses("/elsewhere")
        self.settings(core="~/nowhere", citron="~/nowhere", model_folders=["/not/there"])
        status, said = self.run_command("doctor")
        self.assertEqual(status, 1)
        for text in ("the model folder /not/there is missing", f"{COMMAND} rollback", f"{COMMAND} build qwen4", f"{NAME} is off", "What really runs your models, once", "SLOWER"):
            self.assertIn(text, said)

    def test_doctor_on_a_working_setup(self):
        self.unsloth_uses(os.path.join(ROOT, "bin"))
        self.settings(core="~/one")
        said = self.run_command("doctor")[1]
        for text in ("version: own", "version: one", f"{NAME} is on", "not set, so Qwen4 runs on llama.cpp"):
            self.assertIn(text, said)
        self.assertFalse([n for n in os.listdir(os.path.join(self.home, ".unsloth/studio")) if n != "studio.db"])

    def test_doctor_survives_broken_settings(self):
        with open(self.path, "w") as file:
            file.write("{")
        status, said = self.run_command("doctor")
        self.assertEqual((status, "Traceback" in said), (1, False))


if __name__ == "__main__":
    unittest.main()
