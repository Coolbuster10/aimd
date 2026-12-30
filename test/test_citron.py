"""Which launches go to Citron, and what happens when it fails. The engines are stand-ins; the launches are Unsloth's."""
import contextlib
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lib"))
from launcher.name import COMMAND, NAME

SETTINGS = f".config/{COMMAND}/config.json"

import stand_in
from launcher import citron, cli, config, memory, table

with open(os.path.join(ROOT, "test", "launches-qwen4.json"), encoding="utf-8") as file:
    LAUNCHES = json.load(file)

# Runs the router with a made-up graphics card and amount of free memory.
DRIVER = """import os, sys
sys.path.insert(0, sys.argv[1])
from launcher import child, citron, gpu, router, turn
turn.PROC = sys.argv[2]  # what else runs on this laptop does not matter here
gpu.DRM = sys.argv[2]
citron.available = lambda: int(os.environ["FREE"])
child.FREE_WITHIN = float(os.environ.get("FREE_WITHIN", "0.5"))
router.main(sys.argv[4:], sys.argv[3])
"""
CORE = """#!/usr/bin/python3 -I
import json, os, sys
print(json.dumps({"core": sys.argv[1:], "pid": os.getpid()}))
"""
ENGINE = """#!/usr/bin/python3 -I
import http.server, json, os, sys, threading, time
args = sys.argv[1:]
if "--check" not in args:
    print(json.dumps({"citron": args, "pid": os.getpid(), "libraries": os.environ.get("LD_LIBRARY_PATH")}), flush=True)
card = os.environ["CARD"]
if "--check" in args:
    sys.exit("its chat format is another one. Details" if "unfit" in os.environ["DO"] or "drafter" in os.environ["DO"] and "--draft" in args else 0)
if "leak" in os.environ["DO"]:
    open(card, "w").write(str(9 << 30))
if "fail" in os.environ["DO"]:
    sys.exit(3)
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "0"); self.end_headers()
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        text = json.dumps({"choices": [{"message": {"content": "" if "mute" in os.environ["DO"] else "Hello"}}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(text))); self.end_headers(); self.wfile.write(text)
    def log_message(self, *_): pass
server = http.server.HTTPServer(("127.0.0.1", int(args[args.index("--listen") + 1].rpartition(":")[2])), Handler)
if "crash" in os.environ["DO"]:
    threading.Timer(1, lambda: os.kill(os.getpid(), 11)).start()
server.serve_forever()
"""


class Options(unittest.TestCase):
    def test_unsloths_launches(self):
        refused = {}
        for args in LAUNCHES:
            try:
                citron.options(args)
            except citron.No as no:
                refused[str(no)] = args
        self.assertEqual(sorted(refused), ["it does not know the option --chat-template-file",
                                           "it does not know the option --reasoning-budget"])

    def test_the_owners_launches_with_auto_context(self):
        """23 December: both came from Unsloth's Auto. Citron can honour every option, only the memory estimate said no."""
        swift, gsq = (citron.options(args) for args in LAUNCHES[-2:])
        self.assertEqual((swift["--ctx-size"], gsq["--ctx-size"]), ("139264", "142336"))
        self.assertNotIn("--fit-ctx", {**swift, **gsq})
        self.assertNotIn("--mmproj", swift)  # Swift's folder had no image file
        self.assertIn("--mmproj", gsq)

    def test_every_ignored_option_says_why(self):
        for option, (_, reason) in citron.SAFE_TO_IGNORE.items():
            self.assertTrue(option.startswith("--") and len(reason) > 5, option)

    def test_anything_unknown_or_impossible_is_refused(self):
        for extra in (["--lora", "x"], ["--embedding"], ["--device", "none"], ["-ngl", "0"], ["--reasoning", "off"], ["--grammar", "x"],
                      ["--chat-template-kwargs", '{"preserve_thinking": false}'], ["--chat-template-kwargs", "{"], ["--parallel"],
                      ["--jinja=1"], ["stray"], ["--port"]):
            with self.assertRaises(citron.No, msg=extra):
                citron.options(["-m", "x.gguf", *extra])

    def test_the_last_value_wins(self):
        self.assertEqual(citron.options(["-c", "1", "--ctx-size=2", "-c", "3"])["--ctx-size"], "3")


class Model(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "m.gguf")
        self.addCleanup(shutil.rmtree, os.path.dirname(self.path))

    def why(self, given=None, **changes):
        stand_in.model(self.path, **changes)
        try:
            citron.check_model(self.path, given)
        except citron.No as no:
            return str(no)
        return None

    def test_every_version_of_the_model_is_taken(self):
        """Nothing depends on the name, the size or the type of one file."""
        mtp = {"blk.40.attn_q.weight": [2048, 8192], "blk.40.nextn.eh_proj.weight": [4096, 2048]}
        lists = {"attention__compress_ratios": [0, 0, 0, 4] * 10 + [4], "attention__recurrent_layers": [True, True, True, False] * 10 + [False]}
        for change in ({}, {"name": "Another-Finetune"}, {"size": 60 << 30}, {"kind": "Q4_K"}, {"kind": "IQ1_M"}, {"kinds": {table.NAME: "BF16"}},
                       {"shapes": mtp, "block_count": 41, "nextn_predict_layers": 1, **lists},
                       {"shapes": mtp, "block_count": 41, "nextn_predict_layers": 1, **lists, "kinds": dict.fromkeys(mtp, "Q4_0")},
                       {"shapes": {"output_hc_norm.weight": [8192, 1, 1, 1]}}):
            self.assertIsNone(self.why(**change), change)

    def test_another_size_or_layout_is_not(self):
        for change, why in (({"block_count": 48}, "block_count is 48, not 40"), ({"new_part": 1}, "new_part is 1"), ({"embedding_length": None}, "is None"),
                            ({"rope__dimension_sections": [8, 12, 12, 0]}, "dimension_sections"), ({"without": ["blk.7.ffn_norm.weight", "blk.7.attn_q.weight"]}, "lacks blk.7.attn_q.weight"),
                            ({"shapes": {"blk.3.new.weight": [4]}}, "does not know the tensor blk.3.new.weight"),
                            ({"shapes": {"output.weight": [2048, 250000]}}, "output.weight has the shape [2048, 250000]"),
                            ({"kind": "Q4_0"}, "tensors of type Q4_0"), ({"without": [table.NAME]}, "lookup table is missing")):
            self.assertIn(why, self.why(**change))
        stand_in.write(self.path, {"general.architecture": "qwen35"}, {"w": ([4], "F32", 32)})
        self.assertIn("not qwen35", citron.other_model(self.path))

    def test_types_that_matter_only_where_the_engine_reads_them(self):
        for tensor, kind, taken in (("blk.39.attn_q.weight", "Q4_0", False), (table.NAME, "Q4_0", True), (table.NAME, "F16", False),
                                    ("blk.1.ple_conv1d.weight", "F16", True), ("blk.1.ple_key.weight", "F16", False)):
            self.assertEqual(self.why(kinds={tensor: kind}) is None, taken, (tensor, kind))

    def test_the_three_places_of_the_table(self):
        self.assertIsNone(self.why())  # inside the only file
        apart = stand_in.lookup_table(os.path.join(os.path.dirname(self.path), "table.gguf"))
        self.assertIsNone(self.why(without=[table.NAME], given=apart))
        self.assertIn("two lookup tables", self.why(given=apart))
        self.path = os.path.join(os.path.dirname(self.path), "m-00001-of-00002.gguf")
        stand_in.lookup_table(self.path.replace("00001-", "00002-"))
        self.assertIsNone(self.why(without=[table.NAME], split=(0, 2)))
        small = stand_in.lookup_table(apart, shape=[128, 1000])
        self.assertIn("has the shape [128, 1000]", self.why(without=[table.NAME], given=small))


class Memory(unittest.TestCase):
    """Real file sizes and the most memory Citron took, in MiB (23 and 24 December, Radeon 880M)."""
    FILES = [14818, 525, 861]
    MEASURED = {32000: 16818, 65536: 16413, 131072: 18024, 142336: 19218}

    def setUp(self):
        patch = mock.patch.object(config, "read", lambda: {})  # not the owner's own settings
        patch.start()
        self.addCleanup(patch.stop)
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        self.files = [os.path.join(folder, str(size)) for size in self.FILES]
        for path, size in zip(self.files, self.FILES):
            stand_in.write(path, {}, {"w": ([4], "F32", 32)}, size << 20)
        self.addCleanup(setattr, citron, "available", citron.available)

    def fits(self, free, context):
        citron.available = lambda: free << 20
        try:
            citron.check_memory(self.files, context, "")
        except citron.No:
            return False
        return True

    def test_four_gib_stay_free_at_every_measured_size(self):
        for context, most in self.MEASURED.items():
            self.assertFalse(self.fits(most + 4095, context), context)
            self.assertTrue(self.fits(most + 4096 + 2048, context), context)

    def test_full_memory_leaves_one_and_a_half(self):
        with mock.patch.object(config, "read", lambda: {"memory": "full"}), mock.patch.object(citron.gpu, "limit", lambda: 27 << 30), mock.patch.object(citron.gpu, "used", lambda: 0):
            for context, most in self.MEASURED.items():
                self.assertFalse(self.fits(most + 1535, context), context)
                self.assertTrue(self.fits(most + 1536 + 2048, context), context)
            with mock.patch.object(citron.gpu, "limit", lambda: 17 << 30):
                self.assertFalse(self.fits(30000, 262144))

    def test_the_table_inside_a_single_file_stays_on_disk(self):
        with_table = self.files[0] + "-table"
        stand_in.lookup_table(with_table)
        for free, context in ((24560, 142336), (17000, 32000)):
            citron.available = lambda: free << 20
            before = self.fits(free, context)
            self.files.append(with_table)
            self.assertEqual(self.fits(free, context), before)
            self.files.pop()

    def test_the_owners_auto_size_fits(self):
        self.assertTrue(self.fits(24560, 142336))  # what was free when it went to llama.cpp


class Launch(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home)
        for name, text in ((".unsloth/llama.cpp/build/bin/llama-server", CORE), ("citron/bin/citron", ENGINE)):
            path = os.path.join(self.home, name)
            os.makedirs(os.path.dirname(path))
            with open(path, "w") as file:
                file.write(text)
            os.chmod(path, 0o755)
        self.shown = os.path.join(self.home, "shown")  # what a stand-in for notify-send was asked to show
        os.makedirs(os.path.join(self.home, "tools"))
        with open(os.path.join(self.home, "tools/notify-send"), "w") as file:
            file.write(f"#!/bin/sh\necho \"$@\" >> '{self.shown}'\n")
        os.chmod(file.name, 0o755)
        self.card = os.path.join(self.home, "drm/card1/device")
        os.makedirs(self.card)
        for name, text in (("vendor", "0x1002"), ("device", "0x150e"), ("mem_info_vram_used", "0"), ("mem_info_gtt_used", "1000")):
            with open(os.path.join(self.card, name), "w") as file:
                file.write(text)
        self.model = os.path.join(self.home, "q-00001-of-00002.gguf")
        stand_in.model(self.model, without=[table.NAME], split=(0, 2))
        stand_in.lookup_table(self.model.replace("00001-", "00002-"))
        self.drafter = os.path.join(self.home, "drafter.gguf")
        stand_in.write(self.drafter, {"general.architecture": "dflash"}, {"w": ([4], "Q8_0", 32)})
        self.settings(citron="~/citron", drafter="~/drafter.gguf")
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            self.port = free.getsockname()[1]
        self.args = ["-m", self.model, "--port", str(self.port), "-c", "32000", "--parallel", "4", "--spec-type", "none",
                     "--alias", "my model"]

    def settings(self, **values):
        os.makedirs(os.path.join(self.home, os.path.dirname(SETTINGS)), exist_ok=True)
        with open(os.path.join(self.home, SETTINGS), "w") as file:
            json.dump(values, file)

    def start(self, args=None, do="", free=24 << 30, **env):
        process = subprocess.Popen(
            [sys.executable, "-c", DRIVER, os.path.join(ROOT, "lib"), os.path.join(self.home, "drm"), self.home, *(args or self.args)],
            env={**os.environ, "HOME": self.home, "XDG_RUNTIME_DIR": self.home, "PATH": os.path.join(self.home, "tools"), "FREE": str(free), "DO": do, "CARD": os.path.join(self.card, "mem_info_gtt_used"), **env},
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        return process

    def finish(self, process):
        out, err = process.communicate(timeout=20)
        return [json.loads(line) for line in out.splitlines()], err, process.returncode

    def wait_until_ready(self):
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.port), 1).close()
                time.sleep(0.3)  # the router asks every tenth of a second
                return
            except OSError:
                time.sleep(0.05)
        self.fail("not ready")

    def gone(self, pid):
        for _ in range(100):
            try:
                with open(f"/proc/{pid}/stat") as file:
                    if file.read().rpartition(")")[2].split()[0] == "Z":
                        return True
            except (FileNotFoundError, ProcessLookupError):  # gone before or while reading
                return True
            time.sleep(0.05)
        return False

    def test_citron_gets_what_it_needs_and_stops_when_told(self):
        process = self.start(LD_LIBRARY_PATH="/leaked")
        self.wait_until_ready()
        process.terminate()
        (engine,), err, status = self.finish(process)
        self.assertEqual(engine["citron"], ["--listen", f"127.0.0.1:{self.port}", "--model", self.model, "--context-size", "32000",
                                            "--cache-ram", "1024", "--model-id", "my model", "--draft", self.drafter])
        self.assertIsNone(engine["libraries"])
        self.assertIn(f"Citron, drafter drafter.gguf from the {NAME} settings, context 32000 (Unsloth's Auto), no pictures: no image file", err)
        self.assertEqual(self.notifications(), "")
        self.assertEqual(status, 0)
        self.assertTrue(self.gone(engine["pid"]))

    def notifications(self):
        if not os.path.exists(self.shown):
            return ""
        with open(self.shown) as file:
            return file.read()

    def test_what_a_model_can_do_without_never_stops_it(self):
        """The runtime folder with lock and status, notifications, and what the updater remembers: missing, broken or read-only."""
        runtime, state = os.path.join(self.home, "run", COMMAND), os.path.join(self.home, ".local/state", COMMAND)
        for folder in (runtime, state):
            os.makedirs(folder)

        def write(path, text):
            with open(path, "w") as file:
                file.write(text)

        def damaged():
            for name, text in (("shown", '{"problems": 5, "id": "x"}'), ("running", "[1")):
                write(os.path.join(runtime, f"{name}.json"), text)

        def no_folder():
            shutil.rmtree(runtime)
            write(runtime, "")  # a file is in its place

        breaks = (
            (damaged, ""),
            (lambda: write(os.path.join(self.home, "tools/notify-send"), "#!/bin/sh\nexit 1\n"), "notify.show failed"),
            (lambda: os.remove(os.path.join(self.home, "tools/notify-send")), "notify.show failed"),
            (no_folder, "no lock file"),
            (lambda: write(os.path.join(state, "updates.json"), '[1, 2]'), "the update of this model does not go on"),
            (lambda: write(os.path.join(state, "updates.json"), '{"updates": {"/x": 1}}'), "the update of this model does not go on"),
            (lambda: os.chmod(state, 0o500), "the update of this model does not go on"),
            (lambda: self.settings(citron="~/citron", notify="all", of_a_later_version=1), "ignored"),
        )
        self.addCleanup(os.chmod, state, 0o700)
        self.settings(citron="~/citron", notify="all")
        for number, (break_it, logged) in enumerate(breaks):
            break_it()
            process = self.start(XDG_RUNTIME_DIR=os.path.dirname(runtime))
            self.wait_until_ready()
            process.terminate()
            started, err, status = self.finish(process)
            self.assertEqual((["citron" in engine for engine in started], status), ([True], 0), (number, err))
            self.assertIn(logged, err, number)
            self.assertNotIn("Traceback", err, number)

    def test_all_memory_that_can_be_had_is_counted(self):
        path = os.path.join(self.home, "meminfo")
        for text, expected in (("MemFree: 1 kB\nMemAvailable: 100 kB\nGPUActive: 7 kB\nGPUReclaim: 20 kB\n", 120), ("MemAvailable: 100 kB\n", 100)):
            with open(path, "w") as file:
                file.write(text)
            with mock.patch.object(citron, "MEMORY", path):
                self.assertEqual(citron.available(), expected << 10)

    def test_too_little_memory_is_never_silent(self):
        """The owner's case: Unsloth's Auto asked for 142336 tokens and nothing on the screen said llama.cpp had taken over."""
        (core,), err, _ = self.finish(self.start([*self.args, "-c", "142336"], free=6 << 30))
        self.assertIn("core", core)
        self.assertIn("a context of 142336 tokens (Unsloth's Auto) would leave", err)
        self.assertIn("The largest context that fits now is", err)
        self.assertIn("-- my model runs on slower llama.cpp: a context of 142336 tokens", self.notifications())

    def test_the_largest_context_named_really_fits(self):
        free = 6 << 30
        for asked in ("142336", "1048576"):
            _, err, _ = self.finish(self.start([*self.args, "-c", asked], free=free))
            largest = int(err.split("fits now is ")[1].split(".")[0].split(";")[0])
            citron.available, real = (lambda: free), citron.available
            self.addCleanup(setattr, citron, "available", real)
            files = [self.model, self.drafter]
            with mock.patch.object(config, "read", lambda: {}):
                citron.check_memory(files, largest, "")
                with self.assertRaises(citron.No):
                    citron.check_memory(files, largest + 1024, "")

    def test_a_size_set_in_unsloth_is_told_from_auto(self):
        _, err, _ = self.finish(self.start([*self.args, "-c", "142336", "--fit-ctx", "142336"], free=6 << 30))
        self.assertIn("(set in Unsloth)", err)

    def running(self):
        with open(os.path.join(self.home, COMMAND, "running.json")) as file:
            return json.load(file)

    def test_full_memory_chooses_the_largest_context_for_auto(self):
        self.settings(citron="~/citron", drafter="~/drafter.gguf", memory="full")
        for file, size in (("mem_info_vram_total", 0), ("mem_info_gtt_total", 27 << 30)):
            with open(os.path.join(self.card, file), "w") as total:
                total.write(str(size))
        def started(args, free):
            process = self.start(args, free=free)
            self.wait_until_ready()
            running = self.running()
            process.terminate()
            (engine,), err, _ = self.finish(process)
            return int(engine["citron"][engine["citron"].index("--context-size") + 1]), err, running["fit"]
        self.assertEqual(started(self.args, 24 << 30)[0], 262144)
        small, err, fit = started(self.args, int(3.6 * 2**30))
        self.assertTrue(60000 < small < 70000 and small % 1024 == 0, small)  # 1.5 GiB stay free, 1 is for kept chats, 1.1 is left
        self.assertIn(f"context {small} (the largest that fits)", err)
        self.assertEqual((fit["kind"], fit["per_token"]), ("qwen4", citron.PER_TOKEN))
        self.assertEqual(started([*self.args, "--fit-ctx", "32000"], 24 << 30)[0], 32000)  # chosen by the owner
        with open(os.path.join(self.card, "mem_info_gtt_total"), "w") as total:
            total.write(str(2 << 30))
        small, err, _ = started(self.args, 24 << 30)
        self.assertLess(small, 110000)
        self.assertIn(f"the graphics memory limit of 2.0 GiB allows only {small} tokens, and the free memory 262144", err)

    def test_pictures_need_the_image_file(self):
        image = os.path.join(self.home, "mmproj.gguf")
        stand_in.write(image, {"general.architecture": "clip"}, {"w": ([4], "F32", 32)})
        process = self.start([*self.args, "--mmproj", image])
        self.wait_until_ready()
        process.terminate()
        (engine,), err, _ = self.finish(process)
        self.assertEqual(engine["citron"][engine["citron"].index("--mmproj") + 1], image)
        self.assertIn("pictures work", err)

    def test_drafting_off_stays_off(self):
        process = self.start([a for a in self.args if a not in ("--spec-type", "none")])
        self.wait_until_ready()
        process.terminate()
        (engine,), err, _ = self.finish(process)
        self.assertNotIn("--draft", engine["citron"])
        self.assertIn("drafting is off in Unsloth", err)

    def test_unsloths_drafter_is_used_when_the_owner_named_none(self):
        self.settings(citron="~/citron")
        process = self.start([*self.args, "--model-draft", self.drafter])
        self.wait_until_ready()
        process.terminate()
        (engine,), err, _ = self.finish(process)
        self.assertEqual(engine["citron"][-2:], ["--draft", self.drafter])
        self.assertIn("from Unsloth", err)

    def test_a_failure_before_ready_starts_core_with_the_original_arguments(self):
        process = self.start(do="fail")
        (engine, core), err, status = self.finish(process)
        self.assertEqual(core["core"], [*self.args, "--lazy-mode", "on"])
        self.assertEqual((core["pid"], status), (process.pid, 0))
        self.assertTrue(self.gone(engine["pid"]))
        self.assertIn("Citron failed before it was ready (exit code 3) and its memory is free again", err)
        self.assertIn("20.3 GiB lookup table stays on disk", err)
        shown = self.notifications()
        self.assertIn("-- my model runs on slower llama.cpp: Citron failed before it was ready", shown)
        self.assertNotIn("runs on Citron", shown)

    def updated(self, phase="trial"):
        """The model was updated: the file with the usual name is the new one, or will be. Returns how to see which version a file is."""
        old, new = self.model + f".{COMMAND}-old", self.model + f".{COMMAND}-new"
        shutil.copy(self.model, old if phase == "trial" else new)
        for path, time_ns in ((self.model, 2 if phase == "trial" else 1), (old, 1), (new, 2)):
            if os.path.exists(path):
                os.utime(path, ns=(time_ns, time_ns))
        folder = os.path.join(self.home, ".local/state", COMMAND)
        os.makedirs(folder)
        with open(os.path.join(folder, "updates.json"), "w") as file:
            json.dump({"updates": {self.model: {"phase": phase, "tries": 0, "files": [[self.model, "-", 1, "0" * 64]]}}}, file)

        def now():
            with open(os.path.join(folder, "updates.json")) as file:
                return os.stat(self.model).st_mtime_ns, [os.path.exists(path) for path in (old, new)], [entry["phase"] for entry in json.load(file)["updates"].values()]
        return now

    def served(self, do=""):
        process = self.start(do=do)
        self.wait_until_ready()
        time.sleep(0.5)
        process.terminate()
        return self.finish(process)

    def test_an_updated_model_that_answers_replaces_the_old_version(self):
        now = self.updated()
        self.served()
        self.assertEqual(now(), (2, [False, False], []))

    def test_a_finished_download_is_put_in_place_before_loading(self):
        now = self.updated("ready")
        self.served()
        self.assertEqual(now(), (2, [False, False], []))

    def test_an_updated_model_that_cannot_be_loaded_gives_way_to_the_old_version(self):
        now = self.updated()
        engines, err, status = self.finish(self.start(do="fail"))
        self.assertEqual([next(iter(engine)) for engine in engines], ["citron", "citron", "core"])  # the new version, then the old one
        self.assertEqual((now(), status), ((1, [False, False], []), 0))
        self.assertIn("the new version did not work, the old one is back", self.notifications())

    def test_an_updated_model_that_says_nothing_gives_way_at_the_next_start(self):
        now = self.updated()
        self.served("mute")
        self.assertEqual(now(), (2, [True, False], ["bad"]))
        self.served()
        self.assertEqual(now(), (1, [False, False], []))

    def test_an_updated_model_on_llama_cpp(self):
        now = self.updated()
        self.settings()
        self.finish(self.start())  # this stand-in ends at once, before it is ready
        self.assertEqual(now(), (1, [False, False], []))

    def test_no_second_model_on_top_of_memory_that_is_still_in_use(self):
        (engine,), err, status = self.finish(self.start(do="fail leak"))
        self.assertIn("citron", engine)
        self.assertIn("9.0 GiB of GPU memory is still in use", err)
        self.assertEqual(status, 1)

    def test_told_to_stop_while_waiting_for_the_memory(self):
        process = self.start(do="fail leak", FREE_WITHIN="5")
        engine = json.loads(process.stdout.readline())
        self.assertTrue(self.gone(engine["pid"]))
        time.sleep(0.3)
        process.terminate()
        time.sleep(0.2)
        with open(os.path.join(self.card, "mem_info_gtt_used"), "w") as file:
            file.write("1000")
        rest, _, status = self.finish(process)
        self.assertEqual((rest, status), ([], 0))

    def test_a_crash_while_serving_ends_the_router_and_starts_nothing(self):
        (engine,), err, status = self.finish(self.start(do="crash"))
        self.assertIn("ended while it was serving, stopped by SIGSEGV", err)
        self.assertNotEqual(status, 0)

    def test_the_engine_does_not_outlive_a_killed_router(self):
        process = self.start()
        engine = json.loads(process.stdout.readline())
        self.wait_until_ready()
        process.send_signal(signal.SIGKILL)
        self.finish(process)
        self.assertTrue(self.gone(engine["pid"]))

    def test_a_dense_qwen4_never_reaches_citron(self):
        """Qwen4 27B is not out yet, so its header is a guess: another name, or the 35B's name without experts."""
        dense = {k: v for k, v in citron.DIMENSIONS.items() if not k.startswith("expert")}
        shapes = {
            "its own name": ("qwen4", {**dense, "block_count": 64, "embedding_length": 5120}),
            "the shared name": (citron.ARCHITECTURE, {**dense, "block_count": 64, "embedding_length": 5120}),
            "the shared name, like the 35B in all but the experts": (citron.ARCHITECTURE, dense),
            "the shared name, zero experts": (citron.ARCHITECTURE, {**citron.DIMENSIONS, "expert_count": 0, "expert_used_count": 0}),
        }
        model = os.path.join(self.home, "Qwen4-27B.gguf")
        for name, (architecture, dimensions) in shapes.items():
            stand_in.write(model, {"general.architecture": architecture, **{f"{architecture}.{k}": v for k, v in dimensions.items()}}, {"w": ([4], "Q8_0", 32)})
            for extra in ([], ["--model-draft", self.drafter, "--spec-type", "draft-dflash"]):
                with self.subTest(name, drafter=bool(extra)):
                    args = [model if a == self.model else a for a in self.args] + extra
                    started, err, _ = self.finish(self.start(args))
                    self.assertEqual([list(line)[0] for line in started], ["core"])  # Citron was not even tried
                    self.assertEqual(started[0]["core"], args)
                    self.assertIn(f"{NAME} Core (llama.cpp), {'drafter drafter.gguf' if extra else 'no drafter'}; not Citron:", err)
        self.assertEqual(self.notifications(), "")  # llama.cpp is the right engine here, not a fallback

    def shown_once(self, *words):
        lines = self.notifications().splitlines()
        self.assertEqual(len(lines), 1, lines)
        for word in words:
            self.assertIn(word, lines[0])

    def explain(self, path, do="", free=24 << 30):
        code = DRIVER.replace("router.main(sys.argv[4:], sys.argv[3])", "from launcher import cli; sys.exit(cli.main(sys.argv[4:], sys.argv[3]))")
        run = subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "lib"), os.path.join(self.home, "drm"), self.home, "explain", path],
                             env={**os.environ, "HOME": self.home, "FREE": str(free), "DO": do, "CARD": ""}, capture_output=True, text=True)
        self.assertEqual((run.returncode, run.stderr), (0, ""))
        return dict(line.split(":", 1) for line in run.stdout.splitlines())

    def test_a_file_the_engine_cannot_run_goes_to_llama_cpp_with_one_message(self):
        for change, do, why in (({}, "unfit", "its chat format is another one"), ({"kind": "Q4_0"}, "", "it cannot read tensors of type Q4_0")):
            stand_in.model(self.model, without=[table.NAME], split=(0, 2), **change)
            (core,), err, status = self.finish(self.start(do=do))
            self.assertEqual((list(core)[0], status), ("core", 0))
            self.assertIn(f"not Citron: {why}", err)
            self.shown_once("my model runs on slower llama.cpp", why)
            os.remove(self.shown)
            os.remove(os.path.join(self.home, COMMAND, "shown.json"))  # the same problem is not shown twice
            said = self.explain(self.model, do)
            self.assertIn("Core (llama.cpp)", said["Engine"])
            self.assertIn(why, said["Why"])

    def test_nothing_starts_if_llama_cpp_has_no_room_either(self):
        stand_in.model(self.model, without=[table.NAME], split=(0, 2), size=20 << 30)
        started, err, status = self.finish(self.start(do="unfit", free=21 << 30))
        self.assertEqual((started, status), ([], 1))
        self.assertIn("1.3 GiB of memory is missing for slower llama.cpp too", err)
        self.shown_once("my model did not start", "its chat format is another one")
        self.assertIn("does NOT START", self.explain(self.model, "unfit", 21 << 30)["Engine"])

    def test_a_drafter_that_does_not_go_with_the_file_is_left_out(self):
        process = self.start(do="drafter")
        self.wait_until_ready()
        process.terminate()
        (engine,), err, _ = self.finish(process)
        self.assertNotIn("--draft", engine["citron"])
        self.assertIn("no drafter: drafter.gguf does not go with this model", err)

    def opened(self, args, do=""):
        process = self.start(args, do)
        self.wait_until_ready()
        process.terminate()
        (engine,), err, _ = self.finish(process)
        return engine["citron"], err

    def listed(self):
        with mock.patch.dict(os.environ, {"HOME": self.home}), contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            cli.models()
        return out.getvalue()

    def test_the_first_shard_alone_finds_its_table(self):
        """ISTA keeps the table in ngram/, and Unsloth may download only the first shard."""
        os.remove(self.model.replace("00001-", "00002-"))
        snapshot = os.path.join(self.home, "models/models--ISTA--Q/snapshots/1")
        model = stand_in.model(os.path.join(snapshot, "q-00001-of-00002.gguf"), without=[table.NAME], split=(0, 2))
        args = [model if a == self.model else a for a in self.args]
        (started, err, status) = self.finish(self.start(args))
        self.assertEqual((started, status), ([], 1))
        self.shown_once("did not start: its lookup table is missing")
        self.settings(citron="~/citron", model_folders=["~/models", "~/more"])
        self.assertIn("q-00001-of-00002.gguf  (files missing)", self.listed())
        for wrong in ({"shape": [128, 1000]}, {"kind": "IQ3_S"}, {"size": 1 << 30}):  # another table, a type that is not read, half a download
            stand_in.lookup_table(os.path.join(self.home, "more/other.gguf"), **wrong)
            self.assertEqual(self.finish(self.start(args))[0], [], wrong)
        stand_in.lookup_table(os.path.join(self.home, "more/other.gguf"), "BF16")
        folder = os.path.join(self.home, "linked/models--ISTA--Q")
        picture = stand_in.write(os.path.join(snapshot, "mmproj-BF16.gguf"), {"general.architecture": "clip"}, {"w": ([4], "F32", 32)})
        for at in ("more/other.gguf", os.path.join(snapshot, "ngram/Q-ngram-Q8_0.gguf")):  # its own download goes first
            if not os.path.exists(os.path.join(self.home, at)):
                stand_in.lookup_table(at, **{"split.no": 1, "split.count": 2})
            command, err = self.opened(args)
            self.assertEqual(command[command.index("--model") + 1], os.path.join(folder, "q-00001-of-00002.gguf"))
            self.assertNotIn("--ngram", command)
            self.assertEqual([os.readlink(os.path.join(folder, f"q-0000{n}-of-00002.gguf")) for n in (1, 2)], [model, os.path.join(self.home, at)])
            self.assertIn(f"its lookup table is {os.path.join(self.home, at)}", err)
            self.assertIn("ngram" if "ngram" in at else "other.gguf", self.explain(model)["Lookup table"])
            self.assertNotIn("files missing", self.listed())
            self.assertNotIn("missing", self.explain(model)["Size"])
        self.assertEqual(os.readlink(os.path.join(folder, "mmproj-BF16.gguf")), picture)  # Unsloth looks for it next to the model
        self.assertEqual(sorted(os.listdir(snapshot)), ["mmproj-BF16.gguf", "ngram", "q-00001-of-00002.gguf"])  # nothing is written beside the model
        (core,), _, _ = self.finish(self.start(args, do="unfit"))
        self.assertEqual(core["core"][core["core"].index("--model") + 1], os.path.join(folder, "q-00001-of-00002.gguf"))  # llama.cpp gets both too
        table.remove(self.home)
        self.assertFalse(os.path.exists(os.path.join(self.home, "linked")))
        self.assertTrue(os.path.exists(model))

    def test_a_table_in_a_file_of_its_own(self):
        apart = stand_in.lookup_table(os.path.join(self.home, "engram/table.gguf"))
        command, _ = self.opened([*self.args, "--ple", apart])
        self.assertEqual(command[command.index("--ngram") + 1], apart)
        model = stand_in.model(os.path.join(self.home, "one.gguf"), without=[table.NAME])
        command, _ = self.opened([model if a == self.model else a for a in self.args])
        self.assertEqual(command[command.index("--ngram") + 1], apart)  # found in the same folder

    def test_a_table_inside_the_only_file_takes_no_memory(self):
        model = stand_in.model(os.path.join(self.home, "one.gguf"), name="Fine-tune of someone")
        command, _ = self.opened([model if a == self.model else a for a in self.args])
        self.assertNotIn("--ngram", command)
        self.assertEqual(self.explain(model, free=7 << 30)["Engine"].strip(), citron.NAME)

    def test_reasons_for_core(self):
        for change, reason in (({"free": 5 << 30}, "4 must stay free"), ({"LLAMA_ARG_N_GPU_LAYERS": "1"}, "LLAMA_ARG_N_GPU_LAYERS"),
                               ({"args": [*self.args, "--lora", "x"]}, "--lora")):
            (core,), err, _ = self.finish(self.start(**change))
            self.assertIn("core", core)
            self.assertIn(reason, err)
        with open(os.path.join(self.card, "device"), "w") as file:
            file.write("0x744c")
        self.assertIn("not tested on this GPU", self.finish(self.start())[1])
        self.settings(citron="~/nowhere")
        self.assertIn("missing or cannot be run", self.finish(self.start())[1])
        with open(os.path.join(self.home, SETTINGS), "w") as file:
            file.write("{")
        (core,), err, _ = self.finish(self.start())
        self.assertIn("core", core)
        self.assertIn("config.json", err)


if __name__ == "__main__":
    unittest.main()
