"""Updates of models: small stand-in files and a server on this computer. Nothing here reaches the internet."""
import contextlib
import errno
import hashlib
import http.server
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stand_in
from launcher import config, notify, table, turn, update

SHAPE = [128, 512]
REPOSITORY = "ISTA-DASLab/Some-GGUF"


class Server(http.server.BaseHTTPRequestHandler):
    """As much of Hugging Face as is needed. files: {name: bytes}"""
    files, asked, cut, wrong, ranges = {}, [], None, False, True

    def do_GET(self):
        path = self.path.partition("?")[0]
        type(self).asked.append((path, self.headers.get("Range")))
        if path == "/api/models":
            return self.send(json.dumps([{"id": "ISTA-DASLab/Other", "sha": "v0", "siblings": [{"rfilename": "other.gguf"}]},
                                         {"id": REPOSITORY, "sha": "v1", "siblings": [{"rfilename": name} for name in self.files]}]).encode())
        if path == f"/api/models/{REPOSITORY}/tree/v1":
            return self.send(json.dumps([{"path": "README.md", "size": 1}] + [
                {"path": name, "lfs": {"oid": hashlib.sha256(data).hexdigest(), "size": len(data)}} for name, data in self.files.items()]).encode())
        data = self.files.get(path.removeprefix(f"/{REPOSITORY}/resolve/v1/"))
        if data is None:
            return self.send(b"", 404)
        if self.wrong:
            data = data[:-1] + bytes([data[-1] ^ 1])
        status = 200
        if self.headers.get("Range") and self.ranges:
            start, _, end = self.headers["Range"].removeprefix("bytes=").partition("-")
            data, status = data[int(start):int(end) + 1 if end else None], 206
        return self.send(data, status)

    def send(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.cut is not None and status == 206 or self.cut is not None and len(data) > 5000 and "api" not in self.path:
            data = data[:self.cut]
        with contextlib.suppress(OSError):
            self.wfile.write(data)

    def log_message(self, *_):
        pass


class Update(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home)
        self.folder = os.path.join(self.home, "models", "a model")
        os.makedirs(self.folder)
        Server.files, Server.asked, Server.cut, Server.wrong, Server.ranges = {}, [], None, False, True
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.shown, self.loaded = [], []
        for thing, name, value in ((os.environ, None, {"HOME": self.home, "XDG_RUNTIME_DIR": self.home}), (update, "SITE", f"http://127.0.0.1:{server.server_port}"), (update, "RETRY", 0),
                                   (update, "SPARE", 0), (table, "SHAPE", SHAPE), (update, "engine", lambda path: ("Citron", None)), (turn, "others", lambda: self.loaded),
                                   (notify, "show", self.shown.append), (config, "HUB", os.path.join(self.home, "models"))):
            patch = mock.patch.dict(thing, value) if name is None else mock.patch.object(thing, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def model(self, name, content, where=None):
        """A small model file with these weights. Returns its path here, or its bytes for the server."""
        path = os.path.join(where or self.folder, name)
        stand_in.write(path, {"general.architecture": "x", "general.name": "n" * 50}, {"w": ([4096], "F32", 16384)})
        with open(path, "r+b") as file:
            file.seek(-16384, 2)
            file.write(content * 16384)
        return path

    def remote(self, name, content):
        with open(self.model("made.gguf", content, os.path.join(self.home, "aside")), "rb") as file:
            Server.files[name] = file.read()

    def table(self, path, content, **values):
        stand_in.lookup_table(path, shape=SHAPE, **values)
        with open(path, "r+b") as file:
            file.seek(-136 * SHAPE[1], 2)
            file.write(content * 136 * SHAPE[1])
        with open(path, "rb") as file:
            return file.read()

    def one(self):
        """A model with a new version. Returns its path after the owner said yes."""
        path = self.model("m.gguf", b"1")
        self.remote("m.gguf", b"2")
        (offer,) = update.newer()
        update.accept(*offer[:2])
        return path

    def weights(self, path):
        with open(path, "rb") as file:
            return file.read()[-1:]

    def names(self):
        return sorted(os.listdir(self.folder))

    def phases(self):
        with update.remembered() as state:
            return [entry["phase"] for entry in state["updates"].values()]

    def test_what_is_new(self):
        self.model("m.gguf", b"1")
        self.model("mmproj-m.gguf", b"1")
        self.model("unknown.gguf", b"1")
        self.remote("m.gguf", b"1")
        self.remote("mmproj-m.gguf", b"1")
        said = []
        self.assertEqual(update.newer(said.append), [])
        self.assertEqual(said, [f"m.gguf: up to date ({REPOSITORY})"])
        self.assertFalse([path for path, _ in Server.asked if "resolve" in path])
        with mock.patch.object(update, "digest", side_effect=AssertionError("it was read twice")):
            update.newer()  # the hashes are remembered
        self.remote("m.gguf", b"2")
        ((path, files, text),) = update.newer()
        self.assertEqual((path, [file.path for file in files]), (f"{self.folder}/m.gguf",) * 1 + ([f"{self.folder}/m.gguf"],))
        self.assertEqual(text, "m.gguf: a new version, 0.0 GiB. It keeps its fast engine, Citron")
        self.assertEqual(self.names(), ["m.gguf", "mmproj-m.gguf", "unknown.gguf"])  # nothing was downloaded

    def test_it_says_when_the_fast_engine_is_lost(self):
        self.model("m.gguf", b"1")
        self.remote("m.gguf", b"2")
        with mock.patch.object(update, "engine", lambda path: ("Citron", None) if self.folder in path else (update.SLOW, "it reads no Q4_K")):
            self.assertIn("It would run on llama.cpp: it reads no Q4_K", update.newer()[0][2])

    def test_links_and_the_cache_are_left_alone(self):
        cache = os.path.join(self.home, "models", "models--a--b", "snapshots", "1")
        self.model("m.gguf", b"1", cache)
        os.symlink(os.path.join(cache, "m.gguf"), os.path.join(self.folder, "m.gguf"))
        self.remote("m.gguf", b"2")
        self.assertEqual(update.newer(), [])

    def test_an_update_from_the_click_to_the_first_answer(self):
        path = self.one()
        with mock.patch.object(update, "ask", side_effect=AssertionError):
            self.assertEqual(update.finish(path), True)
        self.assertEqual((self.weights(path), self.weights(path + update.OLD), self.names()), (b"2", b"1", ["m.gguf", "m.gguf" + update.OLD]))
        self.assertEqual(update.before_launch([path]), path)
        update.worked(path)
        self.assertEqual((self.names(), self.phases()), (["m.gguf"], []))
        with mock.patch.object(update, "digest", side_effect=AssertionError("the new file was read again")):
            self.assertEqual(update.newer(), [])

    def test_an_interrupted_download_goes_on(self):
        path = self.one()
        Server.cut, Server.asked = 5000, []
        new = path + update.NEW
        with open(new, "wb") as file:
            file.write(Server.files["m.gguf"][:3000])
        self.assertTrue(update.finish(path))  # the connection breaks again and again, after 5000 bytes each
        self.assertEqual([part for _, part in Server.asked], ["bytes=3000-", "bytes=8000-", "bytes=13000-"][:len(Server.asked)])
        self.assertGreater(len(Server.asked), 2)
        self.assertEqual(self.weights(path), b"2")

    def test_a_download_without_a_connection_is_kept_for_later(self):
        path = self.one()
        Server.cut = 0
        with open(path + update.NEW, "wb") as file:
            file.write(Server.files["m.gguf"][:3000])
        with self.assertRaises(update.Interrupted):
            update.finish(path)
        self.assertEqual((os.path.getsize(path + update.NEW), self.phases(), self.weights(path)), (3000, ["download"], b"1"))
        self.assertTrue(update.carry_on(path))
        Server.cut = None
        self.assertEqual(update.by_timer() if update.remembered else None, 0)
        self.assertEqual(self.weights(path), b"2")

    def test_a_server_without_ranges_starts_again(self):
        path = self.one()
        Server.ranges = False
        with open(path + update.NEW, "wb") as file:
            file.write(b"x" * 3000)
        self.assertTrue(update.finish(path))
        self.assertEqual(self.weights(path), b"2")

    def test_a_wrong_checksum(self):
        path = self.one()
        Server.wrong = True
        with self.assertRaisesRegex(update.Problem, "checksum of the downloaded m.gguf is wrong"):
            update.finish(path)
        self.assertEqual((self.names(), self.weights(path), self.phases()), (["m.gguf"], b"1", []))

    def test_a_full_drive(self):
        path = self.one()
        with mock.patch.object(update.shutil, "disk_usage", lambda _: types.SimpleNamespace(free=100)), self.assertRaisesRegex(update.Problem, "GiB free"):
            update.finish(path)
        self.assertEqual((self.names(), self.phases()), (["m.gguf"], []))
        update.accept(*update.newer()[0][:2])
        with mock.patch.object(update.os, "fsync", side_effect=OSError(errno.ENOSPC, "full")), self.assertRaisesRegex(update.Problem, "the drive is full"):
            update.finish(path)
        self.assertEqual((self.names(), self.weights(path), self.phases()), (["m.gguf"], b"1", []))

    def test_never_while_a_model_is_loaded(self):
        path = self.one()
        self.loaded = ["another"]
        self.assertFalse(update.finish(path))
        self.assertEqual((self.weights(path), self.phases()), (b"1", ["ready"]))
        self.assertTrue(update.carry_on(path))  # it tries again later
        self.loaded = []
        with turn.nothing_loaded() as free, turn.nothing_loaded() as second:
            self.assertEqual((free, second), (True, False))
        self.assertEqual(update.before_launch([path]), path)  # loading it puts the new version in place first
        self.assertEqual((self.weights(path), self.phases()), (b"2", ["trial"]))

    def test_a_swap_that_was_interrupted_anywhere(self):
        for broken in range(3):
            with self.subTest(broken):
                path = self.one()
                self.loaded = ["another"]
                update.finish(path)
                self.loaded, left = [], [broken]

                def rename(*names, real=os.rename, left=left):
                    if not left[0]:
                        raise KeyboardInterrupt
                    left[0] -= 1
                    real(*names)
                with mock.patch.object(update.os, "rename", rename), contextlib.suppress(KeyboardInterrupt):
                    update.swap(path)
                self.assertEqual(update.before_launch([path]), path)
                self.assertEqual((self.weights(path), self.weights(path + update.OLD)), (b"2", b"1"))
                update.worked(path)

    def test_a_version_that_does_not_work_is_put_back_and_not_offered_again(self):
        path = self.one()
        update.finish(path)
        update.failed(path, "exit code 3")
        self.assertEqual((self.names(), self.weights(path), self.phases()), (["m.gguf"], b"1", []))
        self.assertIn("the old one is back", self.shown[-1])
        self.assertEqual(update.newer(), [])
        self.remote("m.gguf", b"3")
        self.assertEqual(len(update.newer()), 1)

    def test_the_first_answer_decides(self):
        answers = {"good": b'{"choices": [{"message": {"content": "Hello"}}]}', "empty": b'{"choices": [{"message": {"content": ""}}]}'}
        for kind, body in answers.items():
            path = self.one()
            update.finish(path)
            with mock.patch.object(update.urllib.request, "urlopen", lambda *_, body=body, **__: io.BytesIO(body)):
                update.judge(path, 1, "")
            self.assertEqual(self.phases(), [] if kind == "good" else ["bad"])
            self.assertEqual(self.weights(path), b"2")
        self.assertIsNone(update.before_launch([path]))
        self.assertEqual((self.weights(path), self.names()), (b"1", ["m.gguf"]))

    def test_it_comes_back_after_three_starts_without_an_answer(self):
        path = self.one()
        update.finish(path)
        with mock.patch.object(update, "judge"):
            for _ in range(update.TRIES):
                self.assertEqual(update.before_launch([path]), path)
                update.try_out(path, 1, "")
        self.assertIsNone(update.before_launch([path]))
        self.assertEqual(self.weights(path), b"1")

    def test_the_lookup_table_only_if_the_table_changed(self):
        path = self.model("q-00001-of-00002.gguf", b"1")
        self.remote("q-00001-of-00002.gguf", b"1")
        second = os.path.join(self.folder, "q-00002-of-00002.gguf")
        self.table(second, b"t")
        aside = os.path.join(self.home, "aside", "t.gguf")
        os.makedirs(os.path.dirname(aside), exist_ok=True)
        Server.files["ngram/q-ngram.gguf"] = self.table(aside, b"t", general__name="another header")
        self.assertEqual(update.newer(), [])
        with mock.patch.object(update, "digest", side_effect=AssertionError("it was read twice")):
            self.assertEqual(update.newer(), [])
        Server.files["ngram/q-ngram.gguf"] = self.table(aside, b"u", general__name="another header")
        other = os.path.join(self.home, "models", "fine-tune")
        os.mkdir(other)
        os.symlink(second, os.path.join(other, "f-00002-of-00002.gguf"))
        ((of, files, text),) = update.newer()
        self.assertEqual((of, [file.path for file in files]), (path, [second]))
        self.assertIn("a new lookup table", text)
        self.assertIn("fine-tune uses the same file", text)
        update.accept(of, files)
        self.assertTrue(update.finish(path))
        self.assertEqual((self.weights(second), self.weights(second + update.OLD), self.weights(path)), (b"u", b"t", b"1"))

    def test_the_weekly_look(self):
        path = self.model("m.gguf", b"1")
        self.remote("m.gguf", b"2")
        clicks, texts = [False, True], []
        with mock.patch.object(update, "ask", lambda text: texts.append(text) or clicks.pop(0)):
            self.loaded = ["a model"]
            self.assertEqual(update.by_timer(), update.AGAIN)
            self.loaded = []
            self.assertEqual((update.by_timer(), self.names(), len(texts)), (0, ["m.gguf"], 1))  # Later
            self.assertEqual((update.by_timer(), len(texts)), (0, 1))  # the week is not over
            with update.remembered() as state:
                state["checked"] = 0
            self.assertEqual((update.by_timer(), self.weights(path)), (0, b"2"))
        self.assertIn("m.gguf is updated", self.shown[-1])

    def test_offline_or_without_the_drive_it_is_quiet(self):
        self.model("m.gguf", b"1")
        with mock.patch.object(update, "SITE", "http://127.0.0.1:9"), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(update.by_timer(), 0)
        self.assertEqual((out.getvalue(), self.shown), ("", []))
        with mock.patch.object(config, "HUB", "/not/there"), mock.patch.object(update, "listing", side_effect=AssertionError):
            self.assertEqual(update.by_timer(), 0)

    def test_in_the_terminal(self):
        path = self.model("m.gguf", b"1")
        self.remote("m.gguf", b"2")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual((update.by_hand(lambda _: "no"), self.weights(path)), (0, b"1"))
            self.assertEqual((update.by_hand(lambda _: "yes"), self.weights(path)), (0, b"2"))
        self.assertIn("m.gguf: a new version", out.getvalue())

    def test_the_buttons(self):
        tool = os.path.join(self.home, "notify-send")
        with mock.patch.dict(os.environ, {"PATH": self.home + ":" + os.environ["PATH"]}):
            for answer, meant in (("7\\nupdate", True), ("7\\nlater", False), ("7", False)):
                with open(tool, "w") as file:
                    file.write(f"#!/bin/sh\nprintf '%s\\n' \"$@\" > '{self.home}/said'\nprintf '{answer}\\n'\n")
                os.chmod(tool, 0o755)
                self.assertEqual(update.ask("text"), meant)
        with open(os.path.join(self.home, "said")) as file:
            self.assertIn("--action=update=Update\n--action=later=Later\n", file.read())

    def test_the_units(self):
        asked = []
        folder = "/opt/a b/100% é"
        with mock.patch.object(update, "systemctl", lambda *args: asked.append(args) or (0, "active" if args[0] == "is-active" else "success")):
            self.assertTrue(update.health(folder).startswith("off."))
            update.turn_on(folder)
            self.assertIn("on, not looked yet", update.health(folder))
            self.assertIn('ExecStart="/opt/a b/100%% é/bin/', update.units(folder)[".service"])
            self.assertFalse(update.turn_off("/another/installation"))
            if shutil.which("systemd-analyze"):
                for kind in update.units(folder):
                    said = subprocess.run(["systemd-analyze", "--user", "verify", "--man=no", update.unit(kind)], capture_output=True, text=True).stderr
                    self.assertEqual([line for line in said.splitlines() if update.UNIT in line and "not executable" not in line], [])
            self.assertTrue(update.turn_off(folder))
        self.assertEqual(os.listdir(os.path.expanduser(update.UNITS)), [])
        self.assertIn(("enable", "--now", f"{update.UNIT}.timer"), asked)


if __name__ == "__main__":
    unittest.main()
