"""The rule for the one model that is larger than the GPU's memory. The model file here is sparse."""
import json
import os
import struct
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

import test_router
from test_loading import text
from test_router import PATCHED, ROOT

sys.path.insert(0, os.path.join(ROOT, "lib"))
import stand_in
from launcher import child, memory, nemochonk, needs, reclaim, router, structure
from launcher.name import COMMAND

SETTINGS = f".config/{COMMAND}/config.json"
MIB = 1 << 20
SIZE = 28141301344  # of the file that everything was measured with
ENGINE_SIZE, PER_TOKEN = 25354 << 20, 5280  # as measured with it
LAYERS = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14]  # not every layer has experts
STAYS = '#!/usr/bin/python3 -I\nimport time\nprint("up", flush=True)\ntime.sleep(60)\n'


class Nemochonk(unittest.TestCase):
    install, start = test_router.Router.install, test_router.Router.start

    def setUp(self):
        test_router.Router.setUp(self)
        self.path = self.model("NemoChonk.gguf")
        with open(os.path.join(self.core, "llama-server"), "w") as file:
            file.write(PATCHED.replace('"patched"', '"args"'))

    def model(self, file, architecture="nemochonk", size=SIZE, **changes):
        path = os.path.join(self.home, file)
        if architecture != "nemochonk":
            return stand_in.write(path, {"general.architecture": architecture}, {"w": ([4], "F32", 32)}, size)
        return stand_in.model(path, architecture, **{"kind": "IQ2_XXS", "size": size, **changes},
                              lengths=lambda tensor: 400 * MIB if tensor == nemochonk.EMBEDDING or "_exps" in tensor else 32)

    def settings(self, **values):
        os.makedirs(os.path.join(self.home, os.path.dirname(SETTINGS)), exist_ok=True)
        with open(os.path.join(self.home, SETTINGS), "w") as file:
            json.dump(values, file)

    def test_every_version_of_this_model(self):
        for change in ({}, {"size": SIZE - 5 * MIB, "kind": "IQ3_XXS"}, {"size": 40 << 30, "kind": "IQ4_XS"}, {"name": "Another-Finetune"}):
            files = [self.model("other-name.gguf", **change)]
            self.assertTrue(nemochonk.is_it(files), change)
            nemochonk.check_model(files)
        for path in (self.model("other.gguf", "nemotron"), self.model("deeper.gguf", block_count=41), self.model("mtp.gguf", without=[t for t in structure.tensors("nemochonk") if t.startswith("blk.")]), "/missing.gguf"):
            self.assertFalse(nemochonk.is_it([path]))
        self.assertFalse(nemochonk.is_it([]))

    def test_files_that_its_engine_cannot_read(self):
        for change, why in (({"kind": "Q4_K"}, "tensors of type Q4_K"), ({"kinds": {nemochonk.EMBEDDING: "Q8_0"}}, "only as BF16"),
                            ({"without": ["blk.3.ffn_up_exps.weight"]}, "lacks blk.3.ffn_up_exps.weight"), ({"shapes": {"output.weight": [3072, 9]}}, "has the shape")):
            files = [self.model("unfit.gguf", **change)]
            self.assertTrue(nemochonk.is_it(files))
            with self.assertRaisesRegex(nemochonk.Unfit, why):
                nemochonk.check_model(files)
        with self.assertRaisesRegex(nemochonk.Unfit, "split"):
            nemochonk.check_model([self.path, self.path])

    def test_the_layers_that_stay_on_the_cpu(self):
        gib = 1 << 30
        self.assertEqual(nemochonk.layers_on_cpu([self.path], 8192, 0, 24.6 * gib), (4, 8))  # block 7 is the fourth with experts
        self.assertEqual(nemochonk.layers_on_cpu([self.path], 8192, 0, 21 * gib), (8, 13))
        self.assertEqual(nemochonk.layers_on_cpu([self.path], 8192, 0, 27.6 * gib), (0, 0))
        self.assertEqual(nemochonk.layers_on_cpu([self.path], 8192, 3 * gib, 23 * gib), (10, 15))
        with self.assertRaises(nemochonk.No):
            nemochonk.layers_on_cpu([self.path], 8192, 0, 3 * gib)

    def test_open_apps_push_more_layers_to_the_cpu(self):
        counts = []
        for free in (28, 24):
            with mock.patch.object(nemochonk.citron, "available", lambda: free << 30), mock.patch.object(nemochonk, "gpu_limit", lambda: 1 << 40):
                counts.append(nemochonk.arrange(["-m", self.path], [self.path], 8192, [], None)[1])
        self.assertEqual(counts, [2, 7])

    @mock.patch.object(nemochonk, "gpu_limit", lambda: 1 << 40)
    @mock.patch.object(nemochonk.citron, "available", lambda: 28 << 30)
    def test_photos_and_drafter_take_no_memory_unless_switched_on(self):
        drafter = self.model("mtp-small.gguf", size=MIB)
        photo = self.model("mmproj.gguf", size=MIB)
        args = ["-m", self.path, "--mmproj", photo, "--spec-type", "draft-mtp", "--spec-draft-n-max=3", "--spec-default", "--jinja"]
        off, _, note = nemochonk.arrange(args, [self.path], 8192, [], None)
        self.assertEqual(off[:3], ["-m", self.path, "--jinja"])
        self.assertEqual(router.values(off, {"--spec-type"}), ["ngram-mod"])
        self.assertEqual(router.values(nemochonk.arrange(args, [self.path], 8192, [], None, ngram=False)[0], {"--spec-type"}), [])
        self.assertIn("photos are off", note)
        on, _, note = nemochonk.arrange(args, [self.path], 8192, [photo], drafter)
        self.assertEqual(on[:5], ["-m", self.path, "--mmproj", photo, "--jinja"])
        self.assertIn("--no-mmproj-offload", on)
        self.assertEqual(on[on.index("--model-draft") + 1], drafter)
        self.assertIn("photos are on", note)
        self.assertEqual(router.values(on, {"--spec-type"}), ["draft-mtp"])

    @mock.patch.object(nemochonk, "gpu_limit", lambda: 1 << 40)
    @mock.patch.object(nemochonk.citron, "available", lambda: 28 << 30)
    def test_memory_mapping_and_one_slot_have_the_last_word(self):
        got, _, _ = nemochonk.arrange(["-m", self.path, "--load-mode", "none", "--parallel", "4", "--fit", "on"], [self.path], 8192, [], None)
        for option, value in (("--load-mode", "mmap"), ("--parallel", "1"), ("--fit", "off"), ("--ctx-size", "8192"), ("--n-gpu-layers", "99"), ("--cache-ram", "1024")):
            self.assertEqual(router.values(got, {option})[-1], value)

    def test_unsloths_automatic_context_is_not_used(self):
        self.assertEqual(nemochonk.context(443648, chosen=False), 65536)
        self.assertEqual(nemochonk.context(32768, chosen=True), 32768)
        self.assertEqual(nemochonk.context(0, chosen=True), 65536)

    def test_a_failure_is_shown_and_nothing_else_is_started(self):
        process, out, err = self.start(["-m", self.path, "--port", "1", "--new-option"])
        self.assertLessEqual(len(out.splitlines()), 1)  # none if this computer has too little free memory right now
        self.assertEqual(process.returncode, 1)
        with open(self.shown) as file:
            self.assertIn("did not start", file.read())

    def test_the_switch(self):
        for switch, word, value in (("photos", "on", True), ("photos", "off", False), ("ngram", "off", False), ("ngram", "on", True),
                                    ("engine", "off", False), ("engine", "on", True)):
            subprocess.run([sys.executable, "-I", os.path.join(ROOT, "bin/cli"), switch, word], check=True, stdout=subprocess.DEVNULL,
                           env={**os.environ, "HOME": self.home})
            with open(os.path.join(self.home, SETTINGS)) as file:
                self.assertIs(json.load(file)["nemochonk_engine_on" if switch == "engine" else f"nemochonk_{switch}"], value)

    def engine(self, folder="engine", unfit=""):
        path = os.path.join(self.home, folder, "bin")
        os.makedirs(path)
        with open(os.path.join(path, "nemochonk"), "w") as file:
            file.write(f"""#!/usr/bin/python3 -I
import json, os, sys
size = os.path.getsize(sys.argv[sys.argv.index("--model") + 1])
context = int(sys.argv[sys.argv.index("--context-size") + 1])
{'sys.exit("nemochonk: ' + unfit + '")' if unfit else ''}
print(json.dumps({{"gpu_bytes": {ENGINE_SIZE - SIZE} + size + context * {PER_TOKEN}, "bytes_per_token": {PER_TOKEN}}}))
""")
        os.chmod(file.name, 0o755)
        return os.path.join(self.home, folder)

    def asked(self, *args, available=30, limit=27, photos=(), drafter=None, ngram=True, size=None, **settings):
        """The command for the engine, or why llama.cpp runs the model."""
        cards = [mock.Mock(kind=next(iter(nemochonk.citron.GPUS)))]
        with (mock.patch.object(nemochonk.config, "read", lambda: settings), mock.patch.object(nemochonk.gpu, "cards", lambda: cards),
              mock.patch.object(nemochonk.gpu, "used", lambda: 0), mock.patch.object(nemochonk, "gpu_limit", lambda: int(limit * 2**30)),
              mock.patch.object(nemochonk.citron, "available", lambda: round(available * 2**30))):
            try:
                return nemochonk.engine_command(["-m", self.path, "--port", "7", *args], [self.path], 65536 if size is None else size, photos, drafter, ngram)[:3]
            except nemochonk.No as no:
                return str(no)

    def test_the_engine_made_for_it_starts_only_when_it_can_do_the_job(self):
        there = {"nemochonk_engine": self.engine()}
        command, port, _ = self.asked("--alias", "Nemo", "--jinja", "-c", "0", **there)
        self.assertEqual(port, 7)
        for option, value in (("--model", self.path), ("--context-size", "65536"), ("--model-id", "Nemo"), ("--listen", "127.0.0.1:7")):
            self.assertEqual(command[command.index(option) + 1], value)
        self.assertIn("--draft", command)
        self.assertNotIn("--draft", self.asked(ngram=False, **there)[0])
        for no, why in ((self.asked(), "not installed"), (self.asked(**there, nemochonk_engine_on=False), "switched off"),
                        (self.asked(nemochonk_engine="/missing"), "missing"), (self.asked(available=25, **there), "GiB of memory is missing"),
                        (self.asked(limit=25, **there), "GiB of graphics memory is missing"), (self.asked(photos=["x"], **there), "photos"),
                        (self.asked(drafter="x", **there), "drafter"), (self.asked("--new-option", **there), "--new-option")):
            self.assertIn(why, no)

    def test_an_updated_file_needs_as_much_more_as_it_is_larger(self):
        there = {"nemochonk_engine": self.engine()}
        needed = (ENGINE_SIZE + nemochonk.ENGINE_ITSELF + memory.SAFE.start + 65536 * PER_TOKEN) / 2**30
        self.assertIn("65536", self.asked(available=needed, **there)[0])
        self.path = self.model("updated.gguf", size=SIZE + 64 * MIB)
        self.assertIn("49152", self.asked(available=needed, **there)[0])
        self.assertIn("65536", self.asked(available=needed + 0.0625, **there)[0])

    def test_the_engine_gets_the_largest_context_that_fits(self):
        there = {"nemochonk_engine": self.engine()}
        fixed = ENGINE_SIZE + nemochonk.ENGINE_ITSELF + memory.SAFE.start
        for room, context in ((65536, "65536"), (65535, "49152"), (40000, "32768"), (32767, None)):
            got = self.asked(available=(fixed + room * PER_TOKEN) / 2**30, **there)
            if context:
                self.assertEqual(got[0][got[0].index("--context-size") + 1], context)
                self.assertIn(f"context {context}" + ("" if room == 65536 else " because 65536 does not fit"), got[2])
            else:
                self.assertIn("missing", got)

    def test_the_engine_takes_what_unsloth_really_sends(self):
        real = ("--parallel 4 --flash-attn on --no-context-shift -c 65536 --video-fps 1 --video-timestamp-interval 2000 --video-ffmpeg-dir /usr/bin "
                "--alias Nemo --fit on --metrics --slot-save-path /slots --kv-unified --fit-ctx 65536 --fit-target 1504 --jinja --verbosity 4 "
                "--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64 --mmproj /photo.gguf "
                "--api-key-file /key --ctx-checkpoints 7 --device Vulkan0 --no-mmproj-auto --load-mode mmap").split()
        there = {"nemochonk_engine": self.engine()}
        command, _, _ = self.asked(*real, "--chat-template-kwargs", '{"reasoning_effort": "high"}', **there)
        self.assertEqual(command[-5:], ["--api-key-file", "/key", "--reasoning", "high", "--draft"])
        self.assertIsInstance(self.asked("--spec-default", '--chat-template-kwargs={"preserve_thinking": true}', **there), tuple)
        for unknown in ('{"reasoning_effort": "medium"}', '{"other": 1}', "[]", "{"):
            self.assertIn("chat template", self.asked("--chat-template-kwargs", unknown, **there))

    def planned(self, available=30, limit=27, ram=31, more=(), **settings):
        with (mock.patch.object(router.config, "read", lambda: settings), mock.patch.object(nemochonk.citron, "check_gpu", lambda: None),
              mock.patch.object(nemochonk.gpu, "used", lambda: 0), mock.patch.object(nemochonk, "gpu_limit", lambda: int(limit * 2**30)),
              mock.patch.object(needs, "ram", lambda: ram << 30), mock.patch.object(nemochonk.citron, "available", lambda: round(available * 2**30))):
            return router.plan(["-m", self.path, "--port", "7", *more], [self.path])

    def test_what_a_launch_does(self):
        good, bad = self.engine(), self.engine("unfit", "its template differs")
        self.assertEqual(self.planned(nemochonk_engine=good).engine, nemochonk.ENGINE)
        short = self.planned(available=25, nemochonk_engine=good)  # the owner wants a message then, and not llama.cpp
        self.assertEqual(short.engine, None)
        self.assertIn("GiB of memory is missing", short.why)
        off = self.planned(available=25, nemochonk_engine=good, nemochonk_engine_on=False)
        self.assertEqual((off.engine, off.instead), (router.CORE, False))
        self.assertEqual((self.planned().engine, self.planned().instead), (router.CORE, False))  # not installed
        unfit = self.planned(nemochonk_engine=bad)
        self.assertEqual((unfit.engine, unfit.instead), (router.CORE, True))
        self.assertIn("not the NemoChonk engine: its template differs; ", unfit.why)
        full = self.planned(available=27, nemochonk_engine=bad)
        self.assertEqual(full.engine, None)
        self.assertRegex(full.why, "its template differs. .* missing for slower llama.cpp too")
        self.path = self.model("NemoChonk.gguf", size=40 << 30, kind="IQ4_XS")
        for folder in (good, bad):
            large = self.planned(nemochonk_engine=folder)
            self.assertEqual(large.engine, None)
            self.assertIn("too large for this computer", large.why)

    def test_a_failing_engine_starts_nothing_else(self):
        tried, chosen = [], router.Plan(nemochonk.ENGINE, "note", ["engine"], 7)
        with (mock.patch.object(router, "say"), mock.patch.object(router.child, "run", lambda command, *_, **__: tried.append(command) or "exit code 1")):
            self.assertIn("failed before it was ready (exit code 1)", router.run_special([], [self.path], chosen))
        self.assertEqual(tried, [["engine"]])

    def test_too_little_memory_stops_the_model(self):
        path = os.path.join(self.home, "engine")
        with open(path, "w") as file:
            file.write(STAYS)
        os.chmod(path, 0o755)
        code = ("import sys; sys.path.insert(0, sys.argv[1]); from launcher import child; "
                "print(child.run([sys.argv[2]], 1, {}, lambda: None, 1 << 60))")
        begin = time.monotonic()
        done = subprocess.run([sys.executable, "-I", "-c", code, os.path.join(ROOT, "lib"), path], capture_output=True, text=True, timeout=30,
                              env={**os.environ, "PATH": os.path.join(self.home, "tools")})
        self.assertLess(time.monotonic() - begin, 10)
        self.assertIn("not enough memory", done.stdout)
        self.assertIn("the model was stopped", done.stderr)

    def test_low_memory_warns_once_before_the_model_is_stopped(self):
        engine, shown = mock.Mock(pid=1), []
        free = iter([1.6, 1.4, 1.3, 1.7, 1.4, 2.1, 1.2, 0.7])  # the second warning needs clearly more memory in between
        engine.poll.side_effect = lambda: 0 if engine.kill.called else None
        engine.wait.return_value = -9
        with (mock.patch.object(child.subprocess, "Popen", lambda *_, **__: engine), mock.patch.object(child, "healthy", lambda *_: False),
              mock.patch.object(child.citron, "available", lambda: next(free) * 2**30), mock.patch.object(child.time, "sleep"),
              mock.patch.object(child.notify, "news", shown.append), mock.patch.object(child.notify, "problem", lambda kind, *_: shown.append(kind)), mock.patch.object(child.notify, "fixed"),
              mock.patch.object(child.gpu, "used", lambda: 0), mock.patch.object(child.sys, "stderr")):
            self.assertEqual(child.run([], 1, {}, None, memory.SAFE.least, warn=memory.SAFE.core_warn), "not enough memory")
        self.assertEqual(shown, ["Memory is low, 1.4 GiB is left. Close some apps", "Memory is low, 1.2 GiB is left. Close some apps"])

    def watched(self, free, relieve=None, stuck=False, thread=None, mode=memory.SAFE):
        """(how the engine ended, what the owner was told) when this much memory is available, a tenth of a second apart."""
        engine, shown, clock, left = mock.Mock(pid=1), [], iter(range(10**6)), list(free)
        engine.poll.side_effect = lambda: 0 if engine.kill.called or engine.terminate.called and not stuck or not left else None
        engine.wait.side_effect = lambda: -9 if engine.kill.called else 0
        thread = thread or (lambda target, args, daemon: mock.Mock(start=lambda: target(*args)))
        with (mock.patch.object(child.subprocess, "Popen", lambda *_, **__: engine), mock.patch.object(child, "healthy", lambda *_: False),
              mock.patch.object(child.citron, "available", lambda: (left.pop(0) if len(left) > 1 else left.pop() if left else 9) * 2**30),
              mock.patch.object(child.time, "sleep"), mock.patch.object(child.time, "monotonic", lambda: next(clock) * mode.every),
              mock.patch.object(child.threading, "Thread", thread), mock.patch.object(child, "wait_until_free"),
              mock.patch.object(child.notify, "news", shown.append), mock.patch.object(child.notify, "problem", lambda kind, *_: shown.append(kind)), mock.patch.object(child.notify, "fixed"), mock.patch.object(child.sys, "stderr")):
            return child.run([], 1, {}, None, mode.least, warn=mode.warn, relieve=relieve, every=mode.every, patience=mode.patience), shown, [how for how in ("terminate", "kill") if getattr(engine, how).called]

    def test_a_short_dip_does_not_stop_the_model(self):
        self.assertEqual(self.watched([1.5, .95, .95, 1.5, 1.5])[0], "exit code 0")
        how, _, asked = self.watched([1.5] + [.95] * 60)
        self.assertEqual((how, asked), ("not enough memory", ["terminate"]))
        self.assertEqual(self.watched([1.5] + [.95] * 60, stuck=True)[2], ["terminate", "kill"])
        how, _, asked = self.watched([1.5, .7, 1.5, 1.5])
        self.assertEqual((how, asked), ("not enough memory", ["kill"]))

    def test_the_smaller_margin_is_watched_more_closely(self):
        full, mib = memory.FULL, 1 / 1024
        self.assertEqual(self.watched([400 * mib] * 500, mode=full)[0], "exit code 0")  # more than 384 MiB: it goes on
        how, _, asked = self.watched([1] + [350 * mib] * 100, mode=full)
        self.assertEqual((how, asked), ("not enough memory", ["terminate"]))
        # Another program takes 2 GiB a second. The engine is killed while there is still memory left.
        free = [1 - 2 * step * full.every for step in range(100)]
        self.assertEqual(self.watched([left for left in free if left > 0], mode=full)[2][-1], "kill")
        at = next(left for left in free if left < 0.75 * 384 * mib)
        self.assertGreater(at, 200 * mib)

    def test_full_memory(self):
        full = {"memory": "full", "nemochonk_engine": self.engine()}
        fixed = (ENGINE_SIZE + nemochonk.ENGINE_ITSELF) / 2**30
        def got(spare, size=131072, limit=27, **settings):
            return self.asked(available=fixed + (spare + 0.01) / 1024, size=size, limit=limit, **{**full, **settings})
        def size(answer):
            return int(answer[0][answer[0].index("--context-size") + 1])
        self.assertEqual(size(got(512 + 660)), 131072)
        self.assertEqual(size(got(512 + 400)), 78848)  # Auto: the largest that fits
        self.assertEqual(size(got(512 + 165)), 32768)
        self.assertIn("GiB of memory is missing", got(512 + 160))
        self.assertIn("GiB of memory is missing", got(512 + 400, memory="safe"))
        self.assertEqual(size(got(512 + 400, 50000)), 50000)  # exactly what the owner chose
        self.assertEqual(size(got(512 + 50, 8000)), 8000)
        self.assertEqual(size(got(4096, 200000)), 200000)
        blocked = got(4096, limit=25.25)  # 25856 MiB, of which 256 are kept and 25354 are the model
        self.assertEqual(size(blocked), 48128)
        self.assertIn("the graphics memory limit of 25.2 GiB allows only 48128 tokens, and the free memory 131072. That needs a limit of 25.7 GiB", blocked[2])
        self.assertNotIn("graphics memory limit", got(512 + 400)[2])

    def test_the_context_of_a_launch(self):
        there = {"nemochonk_engine": self.engine()}
        for more, settings, wanted in (([], {}, 65536), ([], {"memory": "full"}, 131072), (["-c", "443648"], {"memory": "full"}, 131072),
                                       (["-c", "90000", "--fit-ctx", "90000"], {"memory": "full"}, 90000), (["-c", "90000"], {}, 65536)):
            command = self.planned(limit=28, more=more, **there, **settings).command
            self.assertEqual(command[command.index("--context-size") + 1], str(wanted), (more, settings))

    def test_idle_apps_are_moved_before_the_owner_is_told(self):
        moved = []
        _, shown, _ = self.watched([1.5, 1.05, 1.5, 1.5], lambda: moved.append(1))
        self.assertEqual((moved, shown), ([1], []))
        _, shown, _ = self.watched([1.5, 1.05, 1.05, 1.5], lambda: moved.append(1))
        self.assertEqual(len(shown), 1)

    def test_room_is_made_again_while_memory_stays_low(self):
        moved = []
        how, _, _ = self.watched([1.5] + [1.05] * 400 + [1.5], lambda: moved.append(1))
        self.assertEqual(how, "exit code 0")
        self.assertGreater(len(moved), 1)
        self.assertLess(len(moved), 9)

    def test_the_model_gets_more_time_while_room_is_made(self):
        done, moved = threading.Event(), []
        dip = [1.5] + [1.05] * 3 + [.95] * 30 + [1.5] * 3  # 3 seconds
        self.assertEqual(self.watched(dip)[2], ["terminate"])
        try:
            how, _, asked = self.watched(dip, lambda: moved.append(1) or done.wait(30), thread=threading.Thread)
            self.assertEqual((how, asked, moved), ("exit code 0", [], [1]))
            self.assertEqual(self.watched([1.5] + [1.05] * 3 + [.95] * 90, lambda: done.wait(30), thread=threading.Thread)[2], ["terminate"])
        finally:
            done.set()

    def test_it_sees_which_part_of_the_file_is_in_use(self):
        path = os.path.join(self.home, "big")
        with open(path, "wb") as file:
            file.truncate(3 * nemochonk.PART)
        code = ("import mmap, sys; f = open(sys.argv[1], 'rb'); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); "
                "[m[i] for i in range(int(sys.argv[2]), int(sys.argv[2]) + (4 << 20), 4096)]; print('read', flush=True); sys.stdin.read()")
        with subprocess.Popen([sys.executable, "-I", "-c", code, path, str(2 * nemochonk.PART)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as reader:
            reader.stdout.readline()
            counts = nemochonk.mapped(reader.pid, path)
            self.assertGreaterEqual(nemochonk.major_faults(reader.pid), 0)
            reader.stdin.close()
        self.assertEqual((counts[0], counts[1]), (0, 0))
        self.assertGreaterEqual(counts[2], 1024)

    def helped(self, faults):
        """Where help_loading() reads, for these counts of page loads in the seconds before the server is ready."""
        ready, reads, seen = mock.Mock(), [], iter(faults)
        ready.wait.side_effect = [False] * (len(faults) - 1) + [True]
        pages = iter([{0: 10, 3: 5}, {0: 10, 3: 900}] * len(faults))
        with (mock.patch.object(nemochonk, "major_faults", lambda pid: next(seen)), mock.patch.object(nemochonk, "mapped", lambda *_: next(pages)),
              mock.patch.object(nemochonk, "read", lambda file, start, end: reads.append((start, end))), mock.patch("time.sleep")):
            nemochonk.help_loading(self.path, 1, 1, ready)
        return reads

    def test_it_only_helps_a_slow_start(self):
        layers = self.helped([0, 100, 300])
        self.assertEqual([end - start for start, end in layers], [400 * MIB] * 3)  # the embedding table and one layer's two parts
        here = 3 * nemochonk.PART
        self.assertEqual(self.helped([0, 100, 40000, 40100]), [(here, here + nemochonk.AHEAD), *layers])

    def test_a_server_that_has_ended_is_no_problem(self):
        nemochonk.help_loading(self.path, 1, 1 << 30, threading.Event())

    def test_apps_with_a_model_or_the_desktop_are_left_alone(self):
        self.assertTrue({"llama-server", "citron", "gnome-shell"} <= reclaim.KEEP_OUT)
        self.assertNotIn("session.slice", reclaim.APPS)


if __name__ == "__main__":
    unittest.main()
