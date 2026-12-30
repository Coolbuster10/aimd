"""One chat model at a time. Two would take all the memory, so the second waits until the first has given all of its memory back.

The router locks a file for as long as the model runs. The engine inherits the lock, so it lasts until that has ended too, also
if the router is killed. Models that were not started by the router hold no lock and are found among the owner's processes.
"""
import contextlib
import fcntl
import os
import sys
import time

from . import gpu, notify
from .name import COMMAND

PROC = "/proc"
SERVERS = {"llama-server", "citron", "nemochonk"}
MODEL_OPTIONS = {"-m", "--model"}
NO_CHAT = {"--embedding", "--embeddings", "--reranking", "--rerank"}  # Unsloth's own helpers. They are small and run beside a model
CHECK = "--check"  # an engine that only looks at a file
PATIENCE = 30  # seconds. A model is gone within 10, so one that is still there is in use
SETTLED = 0.2  # seconds without a change
CHANGE = 16 << 20
LITTLE = 2 << 30  # the desktop and open apps alone

held = []  # the lock, for the engine to inherit


class Busy(Exception):
    """Another model is loaded."""


def served(pid):
    """The model file that this process serves, or None. A router that waits for its turn is not a server yet."""
    try:
        with open(f"{PROC}/{pid}/cmdline", encoding="utf-8", errors="replace") as file:
            args = file.read().split("\0")
    except OSError:
        return None
    program = [os.path.basename(arg) for arg in args[:2]]
    if program[0].startswith("python") or not SERVERS.intersection(program) or NO_CHAT.intersection(args) or CHECK in args:
        return None
    for number, arg in enumerate(args[:-1]):
        option, equals, value = arg.partition("=")
        if option in MODEL_OPTIONS:
            return os.path.basename(value if equals else args[number + 1])
    return None


def others():
    """The models that other processes serve."""
    return [model for pid in os.listdir(PROC) if pid.isdigit() and int(pid) != os.getpid() and (model := served(pid))]


def locked(file):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def open_lock():
    """The lock file, or None if there cannot be one. Models that are loaded are then found among the processes alone."""
    try:
        return os.open(lock(), os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as error:
        print(f"{COMMAND}: no lock file, so two models that start at the same moment would not see each other: {error}", file=sys.stderr, flush=True)
        return None


def lock():
    path = os.path.join(os.path.dirname(notify.place("model")), "model.lock")
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    return path


def take():
    """Returns when no other model is loaded and its memory is free. Busy if one stays."""
    file = open_lock()
    end, mine, told = time.monotonic() + PATIENCE, file is None, False
    while not (mine := mine or locked(file)) or others():
        if not told:
            told = True
            print(f"{COMMAND}: waiting until {who()} has released its memory", file=sys.stderr, flush=True)
        if time.monotonic() > end:
            model = who()
            if file is not None:
                os.close(file)
            raise Busy(f"{model} is still loaded. Unload it, then load this model again")
        time.sleep(0.1)
    if file is not None:
        os.set_inheritable(file, True)  # Unsloth's own server takes the place of the router
        held.append(file)
    # The kernel frees graphics memory shortly after the program has ended.
    used = gpu.used()
    while used > LITTLE and time.monotonic() < end:
        time.sleep(SETTLED)
        before, used = used, gpu.used()
        if before - used < CHANGE:
            break


def give_back():
    """For another start in the same process, after its engine has ended."""
    while held:
        os.close(held.pop())


@contextlib.contextmanager
def nothing_loaded():
    """Yields whether no chat model is loaded. If so, none can start meanwhile."""
    path = lock()
    with open(path, "w", encoding="ascii") as file:
        yield locked(file) and not others()


def who():
    return (others() or [notify.remembered("running").get("model") or "another model"])[0]
