"""Runs the real router against a stand-in llama-server. The launch commands are Unsloth's own, from its logs."""
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lib"))
from launcher import router
from launcher.name import COMMAND, NAME

SETTINGS = f".config/{COMMAND}/config.json"
with open(os.path.join(ROOT, "test", "launches.json"), encoding="utf-8") as file:
    LAUNCHES = json.load(file)

STAND_IN = """#!/usr/bin/python3 -I
import json, os, sys
print(json.dumps({"args": sys.argv[1:], "pid": os.getpid(), "library_path": os.environ["LD_LIBRARY_PATH"]}))
"""


class Router(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home)
        self.core = os.path.join(self.home, ".unsloth/llama.cpp/build/bin")
        self.install(["libggml-vulkan.so"])
        self.shown = os.path.join(self.home, "shown")  # what a stand-in for notify-send was asked to show
        os.makedirs(os.path.join(self.home, "tools"))
        with open(os.path.join(self.home, "tools/notify-send"), "w") as file:
            file.write(f"#!/bin/sh\necho \"$@\" >> '{self.shown}'\n")
        os.chmod(file.name, 0o755)
        self.folder = os.path.join(self.home, "program/bin")
        os.makedirs(self.folder)
        shutil.copy(os.path.join(ROOT, "bin/llama-server"), self.folder)
        shutil.copytree(os.path.join(ROOT, "lib"), os.path.join(self.home, "program/lib"))
        with open(os.path.join(self.home, "program/lib/launcher/turn.py"), "a") as file:
            file.write(f"\nPROC = {self.folder!r}\n")  # what else runs on this laptop does not matter here

    def install(self, libraries):
        """What an Unsloth update does: a whole new tree at the same path."""
        shutil.rmtree(os.path.join(self.home, ".unsloth"), ignore_errors=True)
        os.makedirs(self.core)
        for name in libraries:
            open(os.path.join(self.core, name), "w").close()
        server = os.path.join(self.core, "llama-server")
        with open(server, "w") as file:
            file.write(STAND_IN)
        os.chmod(server, 0o755)

    def start(self, args, **env):
        process = subprocess.Popen(
            [os.path.join(self.folder, "llama-server"), *args],
            env={**os.environ, "HOME": self.home, "XDG_RUNTIME_DIR": self.home, "PATH": os.path.join(self.home, "tools"), **env},
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        out, err = process.communicate(timeout=20)
        return process, out, err

    def test_real_launches_arrive_unchanged_in_the_same_process(self):
        self.assertTrue(LAUNCHES)
        for args in LAUNCHES:
            process, out, err = self.start(args)
            got = json.loads(out)
            self.assertEqual(got["args"], args)
            self.assertEqual(got["pid"], process.pid)
            self.assertEqual(len(err.splitlines()), 1)
            self.assertIn(os.path.basename(args[args.index("-m") + 1]), err)
            self.assertIn(f"pid {process.pid},", err)

    def notifications(self):
        if not os.path.exists(self.shown):
            return ""
        with open(self.shown) as file:
            return file.read()

    def test_a_model_on_its_right_engine_is_only_shown_to_who_wants_everything(self):
        args = ["-m", "/x/y.gguf", "--alias", "My model"]
        self.start(args)
        self.assertEqual(self.notifications(), "")
        os.makedirs(os.path.join(self.home, os.path.dirname(SETTINGS)), exist_ok=True)
        with open(os.path.join(self.home, SETTINGS), "w") as file:
            json.dump({"notify": "all"}, file)
        self.start(args)
        self.assertTrue(self.notifications().endswith("-- My model runs on llama.cpp\n"))

    def test_the_drafter_is_named(self):
        for args, drafter in ((["-md", "/x/small.gguf", "--spec-type", "draft-dflash"], "drafter small.gguf"),
                              (["-md", "/x/small.gguf", "--spec-type", "none"], "no drafter"),
                              (["--spec-type", "draft-mtp"], "drafter inside the model"),
                              (["--spec-type", "ngram-mod"], "no drafter, only repeated text is drafted")):
            self.assertEqual(router.drafting(args), drafter)

    def test_helpers_and_probes_show_nothing(self):
        self.start(["-m", "/x/y.gguf", "--embedding"])
        self.start(["-m", "/x/y.gguf", "--version"])
        self.assertEqual(self.notifications(), "")

    def test_a_model_loads_without_a_way_to_notify(self):
        os.unlink(os.path.join(self.home, "tools/notify-send"))
        self.assertEqual(self.start(["-m", "/x/y.gguf"])[0].returncode, 0)

    def split_model(self, table_bytes):
        """Two files, the second holding only a lookup table. It is sparse, so it takes no space."""
        paths = [os.path.join(self.home, f"m-0000{n}-of-00002.gguf") for n in (1, 2)]
        for path, name in zip(paths, ("w", "per_layer_token_embd.weight")):
            tensor = struct.pack("<Q", len(name)) + name.encode() + struct.pack("<IQIQ", 1, 4, 0, 0)
            with open(path, "wb") as file:
                file.write(b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + tensor)
        os.truncate(paths[1], table_bytes)
        return paths

    def test_a_huge_lookup_table_stays_on_disk_whatever_loading_is_asked_for(self):
        first, second = self.split_model(5 << 30)
        for asked in ([], ["--load-mode", "none"], ["-lm", "mlock"], ["--lazy-mode", "off"]):
            args = ["-m", first, *asked, "--port", "1"]
            _, out, err = self.start(args)
            self.assertEqual(json.loads(out)["args"], [*args, "--lazy-mode", "on"])
            self.assertIn("5.0 GiB lookup table", err)
        elsewhere = os.path.join(self.home, "table.gguf")
        os.rename(second, elsewhere)
        _, out, _ = self.start(["-m", first, "--ple", elsewhere])
        self.assertEqual(json.loads(out)["args"][-2:], ["--lazy-mode", "on"])

    def test_a_small_lookup_table_changes_nothing(self):
        args = ["-m", self.split_model(1 << 30)[0], "--load-mode", "none"]
        self.assertEqual(json.loads(self.start(args)[1])["args"], args)

    def test_probes_are_silent(self):
        for args in (["--version"], ["--help"], ["--list-devices"], ["--reasoning-budget", "0", "--help"]):
            _, out, err = self.start(args)
            self.assertEqual(json.loads(out)["args"], args)
            self.assertEqual(err, "")

    def test_odd_arguments_are_not_interpreted(self):
        args = ["-m", "/x/a b;$(touch pwned)'\".gguf", "--alias", "", "--model=/y/ü.gguf"]
        _, out, err = self.start(args)
        self.assertEqual(json.loads(out)["args"], args)
        self.assertIn("ü.gguf", err)

    def test_leaked_variables_do_not_reach_core(self):
        _, out, _ = self.start([], LD_LIBRARY_PATH="/leaked", PYTHONHOME="/leaked", PYTHONPATH="/leaked")
        self.assertEqual(json.loads(out)["library_path"], self.core)

    def test_the_link_survives_an_unsloth_update(self):
        self.start(["--version"])
        link = os.path.join(self.folder, "core")
        self.assertEqual(os.readlink(link), self.core)
        self.install(["libggml-new.so"])
        self.assertTrue(os.path.isfile(os.path.join(link, "libggml-new.so")))

    def test_unsloth_can_follow_the_router_to_core(self):
        # Unsloth reads this line from the first 256 bytes to find the server behind a wrapper script.
        with open(os.path.join(self.folder, "llama-server"), "rb") as file:
            self.assertIn(b'exec "$(dirname "$0")/core/llama-server"', file.read(256))

    def test_a_folder_that_cannot_be_written_still_starts(self):
        os.chmod(self.folder, 0o555)
        self.addCleanup(os.chmod, self.folder, 0o755)
        process, _, _ = self.start(["--version"])
        self.assertEqual(process.returncode, 0)

    def test_missing_or_unrunnable_core_is_explained(self):
        server = os.path.join(self.core, "llama-server")
        os.chmod(server, 0o644)
        for word in ("cannot be run", "is missing"):
            process, out, err = self.start(LAUNCHES[0])
            self.assertEqual((process.returncode, out), (1, ""))
            self.assertIn(word, err)
            self.assertIn("clear the custom llama.cpp folder", err)
            if os.path.exists(server):
                os.unlink(server)


PATCHED = """#!/usr/bin/python3 -I
import http.server, json, os, sys
args = sys.argv[1:]
print(json.dumps({"patched": args, "library_path": os.environ["LD_LIBRARY_PATH"]}), flush=True)
if "--version" in args:
    sys.exit(0)
if "--new-option" in args:
    sys.exit(1)
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "0"); self.end_headers()
    def log_message(self, *_): pass
http.server.HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Handler).serve_forever()
"""


class Patched(Router):
    """Every test above must also hold when the setting is there but switched off."""
    def setUp(self):
        super().setUp()
        self.patched = os.path.join(self.home, "patched")
        os.makedirs(self.patched)
        self.write_patched(PATCHED)
        self.settings("unsloth")

    def write_patched(self, text):
        path = os.path.join(self.patched, "llama-server")
        with open(path, "w") as file:
            file.write(text)
        os.chmod(path, 0o755)

    def settings(self, core):
        os.makedirs(os.path.join(self.home, os.path.dirname(SETTINGS)), exist_ok=True)
        with open(os.path.join(self.home, SETTINGS), "w") as file:
            json.dump({"core": core}, file)

    def test_it_runs_the_model_and_stops_when_told(self):
        self.settings("~/patched")
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = str(free.getsockname()[1])
        args = ["-m", "/x/y.gguf", "--port", port, "--alias", "My model"]
        process = subprocess.Popen(
            [os.path.join(self.folder, "llama-server"), *args],
            env={**os.environ, "HOME": self.home, "XDG_RUNTIME_DIR": self.home, "PATH": os.path.join(self.home, "tools"), "LD_LIBRARY_PATH": "/leaked"},
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        first = json.loads(process.stdout.readline())
        time.sleep(0.5)
        process.terminate()
        rest, err = process.communicate(timeout=20)
        self.assertEqual((first, rest), ({"patched": args, "library_path": self.patched}, ""))
        self.assertIn(f"{NAME} Core (patched llama.cpp)", err)
        self.assertEqual(process.returncode, 0)

    def test_unsloths_own_server_takes_over_with_the_same_arguments(self):
        self.settings("~/patched")
        args = ["-m", "/x/y.gguf", "--port", "1", "--new-option"]
        process, out, err = self.start(args)
        first, second = map(json.loads, out.splitlines())
        self.assertEqual((first["patched"], second["args"], second["pid"]), (args, args, process.pid))
        self.assertEqual(second["library_path"], self.core)
        self.assertIn("the patched build failed before it was ready (exit code 1)", err)
        self.assertIn("-- y.gguf runs on Unsloth's llama.cpp: the patched build failed", self.notifications())

    def test_mixture_of_experts_models_stay_on_unsloths_build(self):
        self.settings("~/patched")
        model = os.path.join(self.home, "m.gguf")
        for key, engine in (("x.expert_count", "args"), ("x.block_count", "patched")):
            with open(model, "wb") as file:
                file.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 2))
                file.write(struct.pack("<Q", 20) + b"general.architecture" + struct.pack("<IQ", 8, 1) + b"x")
                file.write(struct.pack("<Q", len(key)) + key.encode() + struct.pack("<II", 4, 8))
            _, out, _ = self.start(["-m", model, "--port", "1", "--new-option"])
            self.assertIn(engine, json.loads(out.splitlines()[0]))

    def test_a_missing_or_broken_build_is_never_in_the_way(self):
        self.settings("~/nowhere")
        _, out, err = self.start(["-m", "/x/y.gguf"])
        self.assertEqual(json.loads(out)["args"], ["-m", "/x/y.gguf"])
        self.assertIn("is missing or cannot be run", err)
        self.assertEqual(os.readlink(os.path.join(self.folder, "core")), self.core)
        self.settings("~/patched")
        self.write_patched("not a program")
        self.assertEqual(json.loads(self.start(["--version"])[1])["args"], ["--version"])

    def test_the_build_that_runs_models_answers_the_probes(self):
        self.settings("~/patched")
        _, out, err = self.start(["--version"])
        self.assertEqual((json.loads(out)["patched"], err), (["--version"], ""))
        self.assertEqual(os.readlink(os.path.join(self.folder, "core")), self.patched)

    def test_the_setting_switches_back(self):
        for core, folder in (("~/patched", self.patched), ("unsloth", self.core)):
            self.settings(core)
            self.start(["--version"])
            self.assertEqual(os.readlink(os.path.join(self.folder, "core")), folder)

    def test_helpers_stay_on_unsloths_build(self):
        self.settings("~/patched")
        self.assertIn("args", json.loads(self.start(["-m", "/x/y.gguf", "--embedding"])[1]))


if __name__ == "__main__":
    unittest.main()
