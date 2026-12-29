"""Two models are never loaded at once. The models are stand-ins that only wait."""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# A router that takes its turn, says so, and runs an engine that needs a second to end.
ROUTER = """
import sys
sys.path.insert(0, sys.argv[1])
from launcher import child, turn
turn.PROC, turn.PATIENCE = sys.argv[2], float(sys.argv[3])
child.healthy = lambda port: True
try:
    turn.take()
except turn.Busy as busy:
    sys.exit(f"busy: {busy}")
print("start", flush=True)
engine = "import signal, sys, time\\nsignal.signal(15, lambda *_: (time.sleep(1), print('end', flush=True), sys.exit()))\\ntime.sleep(60)"
child.run([sys.executable, "-c", engine], 1, None, lambda: None)
"""


class Turn(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home)
        self.proc = os.path.join(self.home, "proc")  # which programs run
        os.mkdir(self.proc)

    def router(self, patience=10):
        process = subprocess.Popen([sys.executable, "-c", ROUTER, os.path.join(ROOT, "lib"), self.proc, str(patience)],
                                   env={**os.environ, "HOME": self.home, "XDG_RUNTIME_DIR": self.home}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(process.communicate)
        self.addCleanup(process.kill)
        return process

    def runs(self, pid, *args):
        os.mkdir(os.path.join(self.proc, str(pid)))
        with open(os.path.join(self.proc, str(pid), "cmdline"), "w") as file:
            file.write("\0".join(args) + "\0")

    def test_the_second_starts_when_the_first_has_ended(self):
        first = self.router()
        self.assertEqual(first.stdout.readline(), "start\n")
        second = self.router()
        self.assertIn("waiting until another model has released its memory", second.stderr.readline())
        time.sleep(0.5)
        first.terminate()
        self.assertEqual(second.stdout.readline(), "start\n")
        self.assertEqual(first.poll(), 0)  # its engine needed a second to end
        self.assertEqual(first.stdout.read(), "end\n")

    def test_of_many_only_one_starts(self):
        routers = [self.router(patience=1) for _ in range(5)]
        time.sleep(3)
        self.assertEqual(sum(router.poll() is None for router in routers), 1)

    def test_an_engine_whose_router_is_gone_still_counts(self):
        with open(os.path.join(self.home, "hold.py"), "w") as file:
            file.write("import os, subprocess, sys\nsys.path.insert(0, sys.argv[1])\nfrom launcher import turn\nturn.PROC = sys.argv[2]\nturn.take()\n"
                       "print(subprocess.Popen(['sleep', '60'], pass_fds=turn.held, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid)\n")
        left = int(subprocess.run([sys.executable, file.name, os.path.join(ROOT, "lib"), self.proc], env={**os.environ, "HOME": self.home, "XDG_RUNTIME_DIR": self.home},
                                  capture_output=True, text=True, check=True).stdout)
        router = self.router()
        self.assertIn("waiting", router.stderr.readline())
        os.kill(left, signal.SIGKILL)
        self.assertEqual(router.stdout.readline(), "start\n")

    def test_a_model_that_the_router_did_not_start_counts_too(self):
        self.runs(10, "ruby", "/x/bin/nemochonk", "--model", "/x/Nemo.gguf")
        router = self.router(patience=1)
        self.assertIn("busy: Nemo.gguf is still loaded. Unload it", router.communicate(timeout=10)[1])
        self.assertEqual(router.returncode, 1)

    def test_helpers_routers_and_other_programs_do_not_count(self):
        self.runs(10, "/x/llama-server", "-m", "/x/small.gguf", "--embedding")
        self.runs(11, "/usr/bin/python3", "/x/bin/llama-server", "-m", "/x/y.gguf")
        self.runs(12, "nano", "-m", "/x/y.gguf")
        self.runs(13, "/x/llama-server", "--version")
        self.assertEqual(self.router(patience=1).stdout.readline(), "start\n")


if __name__ == "__main__":
    unittest.main()
