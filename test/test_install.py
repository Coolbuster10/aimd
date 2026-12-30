"""The installer in a made-up home: install, use, update and uninstall. Nothing outside that folder is touched."""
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
from launcher import needs
from launcher.name import COMMAND, NAME

SETTINGS = f".config/{COMMAND}/config.json"
SERVER = """#!/bin/sh
[ "$1" = --version ] && echo "version: own" >&2
[ "$1" = --list-devices ] && echo "  Vulkan0: a card"
echo "$@"
"""


class Install(unittest.TestCase):
    def setUp(self):
        self.home = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.home)
        self.runtime = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.runtime)
        server = os.path.join(self.home, ".unsloth/llama.cpp/build/bin/llama-server")
        for folder in (os.path.dirname(server), f"{self.home}/.unsloth/studio", f"{self.home}/my models", f"{self.home}/.config"):
            os.makedirs(folder)
        with open(server, "w") as file:
            file.write(SERVER)
        os.chmod(server, 0o755)
        with open(f"{self.home}/my models/m.gguf", "w") as file:
            file.write("a model")
        os.makedirs(f"{self.home}/tools")  # no real notifications
        shutil.copy(server, f"{self.home}/tools/notify-send")
        with open(f"{self.home}/tools/systemctl", "w") as file:  # and no real timers
            file.write(f"#!/bin/sh\necho \"$@\" >> '{self.runtime}/systemctl'\n[ \"$2\" = is-active ] && echo active\nexit 0\n")
        os.chmod(file.name, 0o755)
        self.unsloth(None)
        self.folder = f"{self.home}/some where/é"
        self.before = self.tree()

    def unsloth(self, folder):
        with sqlite3.connect(f"{self.home}/.unsloth/studio/studio.db") as database:
            database.executescript("""CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value_json TEXT);
                CREATE TABLE IF NOT EXISTS scan_folders (id INTEGER PRIMARY KEY, path TEXT UNIQUE);""")
            database.execute("REPLACE INTO app_settings VALUES ('custom_llama_cpp_path', ?)", (json.dumps(folder),))
            database.execute("INSERT OR IGNORE INTO scan_folders (path) VALUES (?)", (f"{self.home}/my models",))
        database.close()

    def tree(self):
        return {os.path.join(root, name) for root, folders, names in os.walk(self.home) for name in folders + names}

    def run_it(self, *command, answers=None):
        done = subprocess.run(command, env={"HOME": self.home, "XDG_RUNTIME_DIR": self.runtime, "PATH": f"{self.home}/tools:{os.environ['PATH']}"}, input=answers, capture_output=True, text=True, timeout=20)
        return done.returncode, done.stdout + done.stderr

    def install(self, *args, answers=""):
        if args and not {"--engines", "--uninstall"} & set(args):
            args = (*args, "--engines", "none")  # the suggestion depends on the computer
        return self.run_it(f"{ROOT}/install", *args, answers=answers)

    def settings(self):
        with open(os.path.join(self.home, SETTINGS)) as file:
            return json.load(file)

    def test_install_use_and_uninstall_leaves_nothing_behind(self):
        status, said = self.install(answers=f"{self.folder}\n\nnone\n\n")
        self.assertEqual(status, 0, said)
        self.assertIn(f"Unsloth also uses:\n  {self.home}/my models", said)
        self.assertIn(f"{self.folder}/bin", said)
        self.assertEqual(self.settings(), {"model_folders": [f"{self.home}/my models"]})
        self.unsloth(f"{self.folder}/bin")
        self.assertIn(f"{NAME} is on", self.run_it(f"{self.folder}/bin/{COMMAND}", "doctor")[1])
        self.assertIn("m.gguf", self.run_it(f"{self.folder}/bin/{COMMAND}", "models")[1])
        with open(f"{self.folder}/lib/launcher/turn.py", "a") as file:
            file.write(f"\nPROC = {self.runtime!r}\n")  # what else runs on this laptop does not matter here
        self.assertIn("-m /x/y.gguf", self.run_it(f"{self.folder}/bin/llama-server", "-m", "/x/y.gguf")[1])

        status, said = self.run_it(f"{self.folder}/install", "--uninstall", "--yes")
        self.assertEqual(status, 1)
        self.assertIn("Unsloth still uses this folder", said)
        self.assertTrue(os.path.exists(f"{self.folder}/bin/llama-server"))
        self.unsloth(None)
        self.assertIn("nothing was removed", self.run_it(f"{self.folder}/install", "--uninstall", answers="\n")[1])
        status, said = self.run_it(f"{self.folder}/install", "--uninstall", answers="yes\n")
        self.assertEqual(status, 0, said)
        os.rmdir(os.path.dirname(self.folder))  # an outer folder that did not exist
        self.assertEqual(self.tree(), self.before)

    def test_engines_are_built_on_request_and_removed_with_the_rest(self):
        for tool in ("git", "gem", "ruby", "make", "cmake", "cc", "c++", "glslc", "ninja"):  # stand-ins: nothing is downloaded
            with open(f"{self.home}/tools/{tool}", "w") as file:
                file.write("""#!/bin/sh
here=$(dirname "$0")
case "$*" in *RUBY_VERSION*) printf '%s\\n' "$here/ruby" 3.4.9 3.4.0 "$here";; *rake*) mkdir -p bin; echo made > bin/citron;; esac
case "$*" in *"$FAIL"*) [ -z "$FAIL" ] || exit 1;; esac
""")
            os.chmod(f"{self.home}/tools/{tool}", 0o755)
        open(f"{self.home}/tools/ruby.h", "w").close()
        if needs.missing_tools(["muse"]) or not needs.gpu.amd():
            self.skipTest("no Vulkan headers or no AMD graphics chip here")
        self.assertIn("there is no engine qwen5", self.install("--folder", self.folder, "--yes", "--engines", "qwen5")[1])
        self.assertFalse(os.path.exists(self.folder))
        status, said = self.install("--folder", self.folder, "--yes", "--engines", "qwen4,nemochonk")
        self.assertEqual(status, 0, said)
        settings = self.settings()
        self.assertTrue(os.path.isfile(settings["citron"] + "/bin/citron"))
        self.assertTrue(settings["nemochonk_engine"].endswith("/engine"))
        self.assertEqual(os.readlink(settings["citron"] + "/ruby"), f"{self.home}/tools")
        self.assertIn("already built", self.run_it(f"{self.folder}/bin/{COMMAND}", "build", "qwen4")[1])
        with open(os.path.join(self.home, SETTINGS), "w") as file:
            json.dump({**settings, "notify": "off"}, file)
        with open(f"{self.folder}/installed.json") as file:
            record = json.load(file)
        with open(f"{self.folder}/installed.json", "w") as file:
            json.dump({**record, "made_settings": False}, file)
        self.assertEqual(self.run_it(f"{self.folder}/install", "--uninstall", "--yes")[0], 0)
        self.assertFalse(os.path.exists(self.folder))
        self.assertEqual(self.settings(), {"model_folders": [f"{self.home}/my models"], "notify": "off"})

    def test_the_weekly_look_for_new_models_is_off_unless_chosen(self):
        units = f"{self.home}/.config/systemd/user"
        self.assertIn("once a week is off", self.install("--folder", self.folder, "--yes")[1])
        self.assertFalse(os.path.exists(units))
        self.assertIn("Model updates:       ok       off", self.run_it(f"{self.folder}/bin/{COMMAND}", "doctor")[1])
        self.assertIn("once a week is on", self.install("--folder", self.folder, "--yes", "--updates")[1])
        self.assertEqual(sorted(os.listdir(units)), [f"{COMMAND}-updates.service", f"{COMMAND}-updates.timer"])
        self.assertIn("Model updates:       ok       on, not looked yet", self.run_it(f"{self.folder}/bin/{COMMAND}", "doctor")[1])
        self.assertIn("once a week is on", self.install("--folder", self.folder, "--yes")[1])  # it stays on
        self.assertEqual(self.run_it(f"{self.folder}/install", "--uninstall", "--yes")[0], 0)
        self.assertEqual(os.listdir(units), [])
        self.assertFalse(os.path.exists(f"{self.home}/.local/state/{COMMAND}"))
        with open(f"{self.runtime}/systemctl") as file:
            self.assertIn(f"disable --now {COMMAND}-updates.timer", file.read())

    def test_nothing_is_installed_while_a_tool_is_missing(self):
        with open(f"{self.home}/tools/python3", "w") as file:  # the only programs there: no compiler, no Ruby
            file.write("")
        done = subprocess.run([sys.executable, "-I", f"{ROOT}/install", "--folder", self.folder, "--yes", "--engines", "qwen4"], capture_output=True, text=True,
                              env={"HOME": self.home, "PATH": f"{self.home}/tools"}, timeout=20)
        self.assertEqual(done.returncode, 1)
        for text in ("!!  CANNOT BUILD: qwen4", "Missing: git, cmake", "Ruby 3.4", "--engines none", "SLOWER"):
            self.assertIn(text, done.stdout)
        self.assertFalse(os.path.exists(self.folder))

    def test_an_engine_that_cannot_be_built_changes_no_setting(self):
        for tool in ("git", "gem"):
            with open(f"{self.home}/tools/{tool}", "w") as file:
                file.write("#!/bin/sh\necho no network >&2; exit 1\n")
            os.chmod(f"{self.home}/tools/{tool}", 0o755)
        status, said = self.install("--folder", self.folder, "--yes", "--engines", "qwen4")
        self.assertEqual(status, 1, said)
        self.assertIn("is installed, but not every engine: qwen4", said)
        self.assertIn("!!  NOT BUILT: qwen4", said)
        self.assertIn("SLOWER", said)
        self.assertNotIn("citron", self.settings())

    def test_the_options_ask_nothing(self):
        os.makedirs(f"{self.home}/more")
        self.assertEqual(self.install("--folder", self.folder, "--models", f"{self.home}/more")[0], 0)
        self.assertEqual(self.settings(), {"model_folders": [f"{self.home}/more"]})
        self.assertEqual(self.install("--yes")[0], 0)
        self.assertTrue(os.path.exists(f"{self.home}/.local/share/{COMMAND}/bin/llama-server"))

    def test_settings_and_files_that_were_there_stay(self):
        os.makedirs(os.path.dirname(os.path.join(self.home, SETTINGS)))
        with open(os.path.join(self.home, SETTINGS), "w") as file:
            json.dump({"core": "unsloth", "model_folders": ["~/my models"]}, file)
        self.assertEqual(self.install("--folder", self.folder, "--yes")[0], 0)
        self.assertEqual(self.settings(), {"core": "unsloth", "model_folders": ["~/my models"]})
        open(f"{self.folder}/lib/mine", "w").close()
        self.assertIn("so it stays", self.install("--uninstall", "--folder", self.folder, "--yes")[1])
        self.assertEqual(self.settings()["core"], "unsloth")
        self.assertEqual([f for f in self.tree() if f.startswith(self.folder)] and sorted(os.listdir(self.folder)), ["lib"])

    def test_an_update_replaces_the_program_only(self):
        self.install("--folder", self.folder, "--yes")
        with open(f"{self.folder}/installed.json") as file:
            record = json.load(file)
        record["files"].append("lib/launcher/old.py")
        with open(f"{self.folder}/installed.json", "w") as file:
            json.dump(record, file)
        for name in ("old.py", "router.py"):
            with open(f"{self.folder}/lib/launcher/{name}", "w") as file:
                file.write("old")
        status, said = self.install("--folder", self.folder, "--yes")
        self.assertEqual(status, 0, said)
        self.assertIn("is updated in", said)
        self.assertFalse(os.path.exists(f"{self.folder}/lib/launcher/old.py"))
        self.assertGreater(os.path.getsize(f"{self.folder}/lib/launcher/router.py"), 1000)
        self.install("--uninstall", "--folder", self.folder, "--yes")
        self.assertFalse(os.path.exists(os.path.join(self.home, SETTINGS)))  # the first installation made it

    def test_what_is_refused_changes_nothing(self):
        for args, reason in ((("--folder", f"{self.home}/my models"), "is not empty"), (("--folder", ROOT), "already in this folder"),
                             (("--folder", self.folder, "--models", "/not/there"), "there is no folder"),
                             (("--uninstall", "--folder", f"{self.home}/my models"), "is not installed in"), (("--uninstall",), "say which one")):
            status, said = self.install(*args, "--yes")
            self.assertEqual(status, 1, said)
            self.assertIn(reason, said)
            self.assertEqual(self.tree(), self.before)

    def test_a_damaged_record_removes_nothing(self):
        self.install("--folder", self.folder, "--yes")
        with open(f"{self.folder}/installed.json", "w") as file:
            json.dump({"project": COMMAND, "made_settings": True, "files": ["../../my models/m.gguf"]}, file)
        self.assertIn("Nothing was changed", self.install("--uninstall", "--folder", self.folder, "--yes")[1])
        self.assertTrue(os.path.exists(f"{self.home}/my models/m.gguf"))


if __name__ == "__main__":
    unittest.main()
