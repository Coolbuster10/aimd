"""Which events the owner is told about. Every event is made up: nothing is loaded and nothing appears on the screen."""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lib"))
from launcher import child, cli, config, memory, nemochonk, notify, router, status

GIB = 1 << 30
MODEL = ["-m", "/x/y.gguf", "--alias", "Nemo", "--port", "1", "-c", "65536"]


class Notify(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home)
        self.sent, self.free = [], 20 * GIB
        for patch in (mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": self.home}), mock.patch.object(config, "PATH", self.home + "/config.json"),
                      mock.patch.object(notify.subprocess, "run", self.send), mock.patch.object(child.citron, "available", lambda: self.free),
                      mock.patch.object(child.time, "sleep"), mock.patch.object(child, "wait_until_free"),
                      mock.patch.object(sys, "stderr", io.StringIO())):
            patch.start()
            self.addCleanup(patch.stop)

    def send(self, command, **_):
        self.sent.append(command)
        return mock.Mock(stdout=b"7\n")

    def lines(self):
        """What was shown since the last call."""
        shown, self.sent = [command[command.index("--") + 1:] for command in self.sent], []
        self.assertTrue(all(len(texts) == 1 for texts in shown))
        return [texts[0] for texts in shown]

    def run_child(self, ends="unloaded", ready=True):
        """An engine that gets ready and then ends in this way."""
        engine, handlers = mock.Mock(pid=1), {}
        state = {"polls": 0}

        def poll():
            state["polls"] += 1
            if engine.kill.called or engine.terminate.called:
                return -9
            if state["polls"] > 3 and ends == "unloaded":
                handlers[child.STOP[0]]()
            if state["polls"] > 3 and ends == "memory":
                self.free = GIB // 2
            return 3 if ends == "crash" and state["polls"] > 3 else None
        engine.poll.side_effect = poll
        engine.wait.side_effect = lambda: 3 if ends == "crash" else -9
        with (mock.patch.object(child.subprocess, "Popen", lambda *_, **__: engine), mock.patch.object(child, "healthy", lambda *_: ready),
              mock.patch.object(child.signal, "signal", lambda number, handler: handlers.__setitem__(number, handler)),
              contextlib.suppress(SystemExit)):
            child.run([], 1, {}, router.on_its_engine("Nemo", "its engine"), memory.SAFE.least, model="Nemo")
        self.free = 20 * GIB
        return self.lines()

    def test_normal_loading_and_unloading_is_silent(self):
        self.assertEqual(self.run_child(), [])

    def test_everything_is_shown_on_request_and_nothing_when_off(self):
        config.write(notify="all")
        self.assertEqual(self.run_child(), ["Nemo runs on its engine", "Nemo was unloaded"])
        config.write(notify="off")
        self.assertEqual(self.run_child("memory") + self.run_child("crash"), [])

    def test_running_out_of_memory_is_shown_once_until_it_went_well(self):
        self.assertEqual(self.run_child("memory"), ["Nemo was unloaded: memory ran out"])
        self.assertEqual(self.run_child("memory"), [])
        self.assertEqual(self.run_child(), [])
        self.assertEqual(self.run_child("memory"), ["Nemo was unloaded: memory ran out"])

    def test_a_crash_is_shown(self):
        self.assertEqual(self.run_child("crash"), ["Nemo stopped unexpectedly: exit code 3"])

    def test_the_slower_fallback_is_shown_once_until_the_engine_runs(self):
        for _ in range(2):
            router.slower("fallback", "Nemo", "0.93 GiB of memory is missing. Close some apps to use it")
        self.assertEqual(self.lines(), ["Nemo runs on slower llama.cpp: 0.93 GiB of memory is missing"])
        router.slower("fallback", "Another", "it is not installed")
        self.assertEqual(len(self.lines()), 1)
        self.run_child()
        router.slower("fallback", "Nemo", "0.5 GiB of memory is missing")
        self.assertEqual(len(self.lines()), 1)

    def nemochonk(self, engine, more=(), **settings):
        """What NemoChonk runs on, up to the notification: the commands that were started. engine: why it does not run on its own"""
        started = []
        config.write(**settings)
        with (mock.patch.object(nemochonk, "engine_command", side_effect=engine), mock.patch.object(router.reclaim, "idle_apps", lambda: 0),
              mock.patch.object(nemochonk, "is_it", lambda _: True), mock.patch.object(nemochonk, "too_large_for_core", lambda *_: None),
              mock.patch.object(router.citron, "is_it", lambda _: False), mock.patch.object(router.turn, "take", lambda: None),
              mock.patch.object(nemochonk, "arrange", lambda args, *_: (args, 2, "2 layers on the CPU")), mock.patch.object(router.core, "server", lambda: "x"),
              mock.patch.object(router.core, "environment", dict),
              mock.patch.object(child, "run", lambda command, port, env, ready, *_, **__: (started.append(command), ready(), sys.exit(0))), self.assertRaises(SystemExit) as end):
            router.start([*MODEL, *more], ["/x/y.gguf"], "/x")
        self.message = str(end.exception.code)
        return len(started), self.lines()

    def test_nemochonk_runs_on_llama_cpp_only_if_the_owner_chose_it_or_its_engine_cannot(self):
        no = "0.9 GiB of memory is missing. Close some apps, then load the model again"
        self.assertEqual(self.nemochonk(nemochonk.No("it is not installed")), (1, []))
        config.write(nemochonk_engine="/engine")
        self.assertEqual(self.nemochonk(nemochonk.No("it is switched off"), nemochonk_engine_on=False), (1, []))
        self.assertEqual(self.nemochonk(nemochonk.No("it cannot see photos"), ["--mmproj", "/x/photos.gguf"], nemochonk_engine_on=True, nemochonk_photos=True), (1, []))
        config.write(nemochonk_photos=False)
        self.assertEqual(self.nemochonk(nemochonk.No(no)), (0, ["Nemo did not start: 0.9 GiB of memory is missing"]))
        self.assertIn(f"Nemo did not start: {no}", self.message)  # Unsloth shows this line
        self.assertEqual(self.nemochonk(nemochonk.Unfit("its template differs")), (1, ["Nemo runs on slower llama.cpp: its template differs"]))

    def test_one_silent_line_that_replaces_the_last_and_is_not_kept(self):
        notify.problem("start", "Nemo", "Nemo did not start: " + "word " * 60)
        notify.problem("start", "Other", "Other did not start")
        first, second = self.sent
        self.assertLessEqual(len(first[-1]), notify.LONGEST)
        for command in (first, second):
            self.assertIn("--transient", command)
            self.assertIn("boolean:suppress-sound:true", command)
        self.assertNotIn("--replace-id", first)
        self.assertEqual(second[second.index("--replace-id") + 1], "7")

    def test_no_way_to_notify_is_no_problem(self):
        with mock.patch.object(notify.subprocess, "run", side_effect=FileNotFoundError):
            notify.problem("start", "Nemo", "Nemo did not start")

    def told(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(list(args), ROOT), 0)
        return out.getvalue()

    def test_the_switch(self):
        self.assertEqual(notify.level(), "problems")
        for level in notify.LEVELS:
            self.told("notify", level)
            self.assertEqual(notify.level(), level)
        self.assertEqual(cli.main(["notify", "loud"], ROOT), 2)

    def test_status(self):
        self.assertEqual(self.told("status"), "Model:        none is loaded\nFits now:     not known. For a file: aimd explain FILE\nMemory mode:  safe\nFree memory:  20.0 GiB\n")
        router.say(MODEL, ["/x/y.gguf"], "NemoChonk engine", "context 49152", 49152)
        with mock.patch.object(child, "healthy", lambda port: True):
            self.assertEqual(self.told("status").splitlines(), ["Model:        Nemo (ready)", "Engine:       NemoChonk engine", "Context:      49,152 tokens",
                                                                "Details:      context 49152", "Fits now:     not known. For a file: aimd explain FILE", "Memory mode:  safe", "Free memory:  20.0 GiB"])
        router.say([*MODEL, "--embedding"], ["/x/helper.gguf"], "llama.cpp", "a helper of Unsloth's")
        self.assertIn("Nemo", self.told("status"))
        notify.remember("running", {**notify.remembered("running"), "started": 1})  # that process is gone, another has its number
        self.assertIn("none is loaded", self.told("status"))


if __name__ == "__main__":
    unittest.main()
